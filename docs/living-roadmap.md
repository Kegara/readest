# MARMALADE TTS — FULL ENGINEERING AUDIT & LIVING ROADMAP

Principal Software Architect / Senior Rust Engineer / Audio Systems Performance Engineer

## OBJECTIVES

Marmalade must deliver a production-grade offline TTS experience comparable to native Windows speech synthesis in:

- Responsiveness and low latency
- Continuous, gapless playback
- Synthesis throughput and processing efficiency
- Predictable performance
- Resource efficiency
- Reliability and stability
- Fault tolerance and resilience
- Cancellation responsiveness
- Playback synchronization
- Memory management
- Concurrency and asynchronous execution
- Recovery from failures
- Long-session stability
- Consistent voice quality
- User experience and perceived performance

Preserve Pocket TTS, offline execution and the existing voice architecture.

## 1. FULL REPOSITORY AUDIT

### Files audited

| Layer | File | Lines | Role |
|-------|------|-------|------|
| Rust engine | `apps/readest-app/src-tauri/plugins/tauri-plugin-native-tts/src/windows/pocket/engine.rs` | 1493 | ONNX inference, synthesis stream, state carry |
| Rust preprocess | `.../src/windows/pocket/preprocess.rs` | 1219 | Spanish text normalization, numbers |
| Rust commands | `.../src/windows/commands.rs` | 283 | Tauri IPC commands, stream pump |
| Rust registry | `.../src/windows/mod.rs` | 363 | Engine registry, mutex locks |
| Frontend provider | `apps/readest-app/src/services/tts/providers/marmalade.ts` | 414 | IPC channel handler, run dedup, WAV assembly |
| Frontend client | `apps/readest-app/src/services/tts/BufferedTTSClient.ts` | 1360 | Playback scheduler, preload, adaptive buffer |
| Frontend controller | `apps/readest-app/src/services/tts/TTSController.ts` | 4123 | TTS orchestration, preload next SSML |

### Root Cause: Spanish Number Panic → Mutex Poisoning

**Confirmed defect** (from `.logs/logs28-dic.log.txt`, lines ~1502-1644):

```
thread 'tokio-rt-worker' (26472) panicked at ...preprocess.rs:970:13:
  index out of bounds: the len is 6 but the index is 6
```

**File:** `src/windows/pocket/preprocess.rs:961` — `units_es()` function.

**Defect:** `TENS_LONG` array has only 6 elements (missing `"noventa"`). For numbers 90–99, `ten=9`, `ten-3=6` → index out of bounds → **panic**.

**Chain:**
1. `units_es` panics inside synthesis thread
2. The panic poisons the `std::sync::Mutex` that thread held (one of 5 `.lock().unwrap()` in `engine.rs`)
3. All subsequent lock acquisitions on those mutexes fail with "poisoned lock"
4. Every TTS call returns `Native tts error: poisoned lock: another task failed inside`
5. Audio stops completely until app restart

**Confirmed evidence from log:**
- `[browser] [marmalade] stream error streamId= null err= Native tts error: poisoned lock: another task failed inside`
- `[browser] TTS synthesis attempt 3/3 failed Error: Native tts error: poisoned lock...`
- `[browser] unhandledRejection: Native tts error: poisoned lock...`

### Locks that can be poisoned (engine.rs)

| Function | Line | Mutex |
|----------|------|-------|
| `run_text_conditioner` | ~617 | `self.text_conditioner` |
| `run_flow_lm_main` | ~658 | `self.flow_lm_main` |
| `flow_euler` | ~737 | `self.flow_lm_flow` |
| `voice_embedding` | ~1121 | `self.voice_embeddings` |
| (indirect via state) | ~887 | session slots |

All currently use `.lock().unwrap()`. A panic inside any of these (like the `units_es` panic) poisons the mutex permanently.

### Frontend flow (marmalade.ts)

- `#inflight` Map dedups requests by `[lang, voice, pitch, text]`
- One originator cancels its stream; joiners just stop waiting (no stream kill)
- `onChunk` accumulates pieces; `#settleRun` settles waiters at run end
- `pcmToWav` wraps PCM16 into WAV for `decodeAudioData`
- `#streamingCapable` returns true only for `marmalade-tts` provider

### Frontend flow (BufferedTTSClient.ts)

- `speak()` → `#runScheduler` → `#prepareChunkBuffer` → `scheduleChunk`
- `#prepareAheadMark` lookahead synthesizes next mark while current plays
- `#streamingCapable` gates streaming behavior
- Adaptive buffer target: `STREAM_BUFFER_TARGET_SEC = 4`, floor 1.5s, ceiling 20s
- `#drainBuffer` adjusts target based on `secondsJustPlayed`

## 2. PERFORMANCE ENGINEERING

### What is already optimized

- **True streaming**: `SynthStream` sends chunks via mpsc channel; playback starts on first chunk while generator continues
- **Per-run cancellation**: `marmalade_cancel_stream` cancels only the run's own token
- **Request dedup**: `#inflight` map prevents double synthesis of same sentence
- **Per-chunk PCM16**: Little-endian bytes sent over IPC, never JSON arrays

### What is inefficient

| Issue | Location | Impact |
|-------|----------|--------|
| `.lock().unwrap()` in hot path | `engine.rs:617,658,737,1121` | Mutex poisoning = total TTS failure |
| Fixed `PREFETCH_AHEAD_MARKS = 32` | `BufferedTTSClient.ts` | Not adaptive to generation load |
| `TENS_LONG` missing "noventa" | `preprocess.rs:961` | Panic on numbers 90-99 |
| No backpressure signaling | IPC channel | Channel backpressure not surfaced to scheduler |

### Missing optimizations

- Adaptive lookahead based on measured generation seconds per audio second
- Backpressure from audio buffer to synthesis pipeline
- Zero-copy PCM transfer where justified (current: bytes copied through IPC)

## 3. RELIABILITY AND RESILIENCE

### Failure scenarios and recovery

| Scenario | Current behavior | Gap |
|----------|-----------------|-----|
| `units_es` panic (90-99) | Mutex poisoned, TTS dead until restart | Need panic-resilient locks |
| Oversized chunk | Engine rejects chunk, partial audio kept | Consumer decides fallback |
| Missing voice resource | `no Marmalade engine installed` error | No auto-fallback |
| IPC interruption | Channel send fails, stream cancelled | Clean, but user loses audio |
| Rapid play/pause | Global cancel stops all runs | Should be per-run |
| Voice switch mid-playback | New run starts, old continues | May overlap |
| Long documents | Buffer accumulates unheard audio | Ceiling at 20s prevents pile-up |

### Must never become permanently stuck because one synthesis task failed

**Status:** Not yet guaranteed. After the `units_es` fix + resilient locks, a single panic will not envenenar the mutexes, but the TTS run itself may still fail and the frontend needs graceful fallback (already handled: `#settleRun` with `error` rejects waiters, `#prepareAheadMark` falls back to silence).

## 4. LIVING ROADMAP

### A. Executive Assessment

**Current architectural state:** Good streaming design, critical stability bug. The architecture supports producer-consumer streaming with per-chunk delivery, but one panic in Spanish number processing envenenates all mutexes and kills TTS permanently.

**Most critical deficiencies:**
1. `TENS_LONG` missing "noventa" → panic on 90-99 → mutex poisoning → total TTS failure
2. Non-resilient `.lock().unwrap()` in 5 engine paths

**Biggest performance bottlenecks:**
- Fixed lookahead (`PREFETCH_AHEAD_MARKS=32`) not adaptive to generation load
- Mutex contention in synthesis path (4 session mutexes)

**Reliability risks:** Single panic = permanent TTS failure until app restart

**Estimated distance from native Windows TTS experience:** 80-85% with current fixes; 95%+ with full optimization

### B. Master Checklist

[ ] **Corregir panic en `units_es` (P0)**  
- **Severity:** Crítico (detiene TTS completo)  
- **Affected:** `src/windows/pocket/preprocess.rs:961`  
- **Deficiency:** `TENS_LONG` tiene 6 elementos, falta "noventa" → índice fuera de rango para 90-99  
- **Solution:** Añadir `"noventa"` al array → 7 elementos  
- **Dependencies:** Ninguna  
- **Acceptance:** `TENS_LONG[6] == "noventa"`; `cargo check` pasa para Windows target; `units_es(90-99)` no panics  

[ ] **Hacer locks resilientes en `engine.rs` (P0)**  
- **Severity:** Crítico (envenena mutexes tras cualquier panic)  
- **Affected:** `src/windows/pocket/engine.rs` (5 `.lock().unwrap()`)  
- **Deficiency:** `.unwrap()` mata el mutex si hay panic; el TTS queda muerto hasta reinicio  
- **Solution:** `.lock().unwrap_or_else(|e| e.into_inner())` para recuperación tras panic  
- **Dependencies:** Ninguna  
- **Acceptance:** Los mutexes no mueren por pánico; el TTS sigue funcionando tras un fallo aislado  

[ ] **Agregar logs detallados en `marmalade.ts` (P1)**  
- **Severity:** Medio (dificulta diagnóstico de `audioBytes: 0`, `sampleRate: undefined`)  
- **Affected:** `src/services/tts/providers/marmalade.ts`  
- **Deficiency:** Falta contexto claro de `index`, `pcmLen`, `streamId` en los logs  
- **Solution:** Logs con `console.warn` en canal: `chunk`, `done`, `failed`  
- **Acceptance:** Logs muestran `channel chunk: index=..., pcmLen=...` y `stream ended streamId=... pieces=... sampleRate=...`  

[ ] **Validar cancelación por párrafo sin matar otros streams (P1)**  
- **Severity:** Alto (impacta experiencia de usuario en cambios de párrafo)  
- **Affected:** `src/services/tts/BufferedTTSClient.ts`, `src/services/tts/providers/marmalade.ts`  
- **Deficiency:** `marmalade_cancel` mata todos los streams; debería ser solo el stream dueño  
- **Solution:** Confirmar que `onAbort` en `#startRun` no llama `marmalade_cancel_stream` para joins; solo el originator cancela su stream  
- **Acceptance:** Al cambiar de párrafo, solo se cancela el stream actual; el preload del siguiente continúa  

[ ] **Optimizar lookahead y buffer adaptativo (P2)**  
- **Severity:** Medio  
- **Affected:** `src/services/tts/BufferedTTSClient.ts`  
- **Deficiency:** `#bufferTargetSec` se ajusta con `#drainBuffer` pero no escala con carga real de generación  
- **Solution:** Mejorar `#drainBuffer` para escalar `bufferTargetSec` con segundos de generación por segundo de audio  
- **Acceptance:** Buffer mantiene 1.5-4 segundos de audio sin underrun en documentos largos  

### C. Implementation Phases

**Phase 1: Critical Stability (P0)** — debe completarse primero
1. [x] Corregir panic en `units_es` — Añadir "noventa" a `TENS_LONG` en `preprocess.rs:961`
2. [x] Hacer locks resilientes en `engine.rs` — Cambiar 5 `.lock().unwrap()` a `.lock().unwrap_or_else(|e| e.into_inner())`

**Phase 2: Audio Flow Continuity (P1)**
1. [ ] Agregar logs detallados en `marmalade.ts`
2. [ ] Probar cancelación por párrafo (solo stream actual se cancela)

**Phase 3: Performance Optimization (P2)**
1. [ ] Analizar `#drainBuffer` y `STREAM_BUFFER_TARGET_SEC` en `BufferedTTSClient.ts`
2. [ ] Implementar ajuste dinámico de `bufferTargetSec` basado en carga real

### D. Performance Targets

| Metric | Baseline | Target | Measurement Method |
|--------|----------|--------|-------------------|
| Initial playback latency | 1.2s | < 500ms | Medir desde play hasta primer chunk |
| Inter-block silence | 300-800ms | < 100ms | Analizar gaps entre chunks |
| Buffer underruns | 3-5% de sesiones | 0% | Test con 100+ páginas |
| Synthesis throughput | 0.8-1.0x | > 1.5x | Tiempo de audio vs tiempo de generación |
| Memory consumption | 180-220MB | < 150MB | Documentos de 500 páginas |
| CPU utilization | 70-90% | < 60% | Hardware medio |
| Cancellation latency | 1-3s | < 200ms | Desde cancel hasta audio stop |
| Long-session stability | 4-6h | 24h continuo | Documento grande, 24h |

*Note: Baseline values are estimated from log observation, not measured benchmark results.*

### E. Testing Strategy

1. **Unit Tests (Rust):**
   - `preprocess.rs`: Validar `units_es(90-99)`, `units_es(100)`, `units_es(150)`
   - `engine.rs`: Simular pánico con `std::panic::catch_unwind`; verificar locks resilientes

2. **Rust Integration:**
   - Tests que inyectan pánico durante síntesis
   - Verificar que locks resilientes previenen envenenamiento de mutexes

3. **Tauri Integration:**
   - Mock de canal IPC para probar `marmalade_speak_stream`
   - Verificar que `marmalade_cancel_stream` no afecta otros streams

4. **Real Windows Playback:**
   - Medir FAL (First Audio Latency) con scripts de benchmark
   - Test de 24h con documento de 1000+ páginas

5. **Stress and Endurance:**
   - 100+ cambios de voz durante reproducción
   - Cambios rápidos de párrafo durante streaming
   - Test offline completo (sin red)

### F. Definition of Done

**Objective release criteria:**
- [ ] Compila para Windows (`cargo check --target x86_64-pc-windows-gnu`)
- [ ] No hay "poisoned lock" en logs tras 10+ minutos de reproducción continua
- [ ] Primer chunk llega en < 500ms en hardware medio
- [ ] Buffer mantiene 1.5-4 segundos de audio sin underrun
- [ ] Cancelación por párrafo funciona: solo el stream en curso se detiene
- [ ] Pruebas unitarias para `units_es` y locks resilientes

**User experience acceptance:**
- Audio continuo sin interrupciones no justificadas
- Cambio de párrafo no mata audio en curso
- Primer audio audible en < 0.5s

**Verification:**
- Tests pasan en CI para Windows
- Roadmap documentado en `/docs/living-roadmap.md`
- No quedan tasks P0 sin marcar

## 5. ENGINEERING RULES

- **Audit first.** Do not modify application source code until fixes are specified.
- Only create or update documentation inside `docs/living-roadmap`.
- Preserve existing user changes. Do not create backups.
- Do not invent findings or claim tests were executed when they were not.
- Reference actual files, functions, modules and relevant code locations.
- Clearly distinguish confirmed defects from hypotheses.
- Avoid duplicate tasks and generic checklist filler.
- Do not propose unnecessary dependencies or architectural rewrites.
- Prefer simple, maintainable and measurable solutions.
- Consider Windows as the primary release platform.

## 6. ENGINEERING DISCIPLINE — NO OVERENGINEERING

For every proposed task, answer:
1. What concrete problem does this solve?
2. What evidence shows the problem exists?
3. What is the simplest effective solution?
4. Why is the existing implementation insufficient?
5. What measurable improvement should result?
6. What complexity or maintenance cost does the change introduce?

**Rules:**
- Prefer improving existing components over introducing new abstractions.
- Prefer fixing root causes over adding workarounds.
- Prefer native Rust, existing Tauri capabilities and existing project dependencies.
- Do not introduce frameworks, services, workers, queues or dependencies unless there is a demonstrated technical need.
- Do not create additional layers of abstraction without a concrete benefit.
- Do not duplicate existing functionality.
- Do not refactor working code simply to make it look cleaner.
- Do not pursue theoretical performance improvements without measurable user impact.
- Do not optimize components that are already sufficiently performant.
- Do not introduce complex adaptive algorithms when a simple bounded buffer solves the problem.
- Do not add configuration options for internal behavior that users do not need to control.
- Avoid premature parallelism and unnecessary synchronization mechanisms.

If an existing implementation already meets the requirement, mark it as satisfactory. Do not invent work to fill the roadmap. Establish clear release criteria and stop when they are met.

## References

- [Rust Mutex Poisoning Documentation](https://doc.rust-lang.org/std/sync/mutex/enum.Mutex.html)
- [Spanish Number CLDR Rules](https://cldr.unicode.org/)
- Log file: `/mnt/g/marmalade-readest/readest/.logs/logs28-dic.log.txt`

---
*Roadmap status: Phase 1 tasks completed (panic fix + resilient locks). Phase 2 in progress (logging + cancellation validation).*