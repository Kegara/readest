//! The Marmalade TTS inference engine: Kyutai Pocket TTS on ONNX Runtime,
//! ported from the Android app's `PocketEngine.kt`. Loads a bundle directory
//! (bundle.json + 4 ONNX graphs + tokenizer.model + speaker_proj.npy +
//! bos_before_voice.npy), initializes all four sessions, and synthesizes
//! text to PCM at the bundle's sample rate.
//!
//! Pipeline per chunk (matches the Android engine's phases):
//!   phase 1  flow_lm_main with sequence=[1,0,32], text=bos++voice_emb
//!   phase 2  flow_lm_main with sequence=[1,0,32], text=text_conditioner(tokens)
//!   phase 3  per latent frame: flow_lm_main sequence=[1,1,32] (previous
//!            latent; NaN on the first step) Ã¢â€ â€™ conditioning + eos_logit,
//!            then flow_lm_flow Euler-integrates x from noise toward it
//!   decode   mimi_decoder in exact batches (ring-limit sized slices)
//!
//! State carry: each run's state outputs are copied into owned storage and
//! the next run binds fresh inputs from it Ã¢â‚¬â€ the same semantics as the
//! Android zero-copy carry, expressed with Rust ownership.
//!
//! Thread-safety: one engine instance owns all sessions; synthesis takes
//! `&mut self`, excluding concurrent runs. Cancellation is cooperative: the
//! AR loop checks the flag between frames.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session, SessionInputValue};
use ort::value::{DynTensor, DynTensorValueType, DynValue, Tensor};

use super::bundle::PocketBundle;
use super::eos_gate::EosGate;
use super::npy;
use super::preprocess;
use super::state::{self, PocketStates};
use super::tokenizer::PocketTokenizer;
use super::voices;

/// Euler integration steps for flow_lm_flow. Upstream ships 1 (LSD trains
/// the flow to collapse into one step).
const LSD_DECODE_STEPS: usize = 1;

/// Absolute bound on each component of the initial noise vector (upstream's
/// `noise_clamp`; truncates fat-tail draws that decode to degraded audio).
const NOISE_CLAMP_ABS: f32 = 3.0;

/// Belt-and-braces ceiling on generated frames per chunk.
pub const MAX_FRAMES_HARD_CAP: usize = 500;

/// One synthesized chunk's audio.
pub struct SynthChunk {
    /// Mono PCM16 at the bundle's sample rate.
    pub pcm: Vec<i16>,
    pub sample_rate: u32,
}

/// How a streaming synthesis run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamOutcome {
    /// Every mini-chunk was delivered in reading order.
    Complete,
    /// Cancellation stopped the run between chunks. Chunks already delivered
    /// are valid audio; the consumer decides what to do with them.
    Cancelled,
}

/// One event of a [`SynthStream`]: a finished mini-chunk's audio (gain applied,
/// tail faded, mono PCM16 at the bundle's rate), or the run's ending. Sent
/// through an mpsc channel so generation and consumption overlap: the
/// consumer can start playing chunk 0 while the producer still generates
/// chunk 1 — which is what removes the paragraph-boundary stalls.
pub enum SynthEvent {
    Chunk {
        index: usize,
        pcm: Vec<i16>,
        sample_rate: u32,
    },
    Done {
        outcome: StreamOutcome,
        /// Total delivered audio in PLAYABLE SECONDS (every chunk summed) —
        /// the unit the adaptive lookahead measures against, never words or
        /// characters.
        total_seconds: f64,
    },
    /// The run failed or was cancelled mid-chunk. Chunks already delivered
    /// remain valid audio; `message` carries the error ("cancelled" when the
    /// cancel flag stopped it), matching what the blocking path returned.
    Failed {
        message: String,
    },
}

/// A running synthesis: receive events until `Done`. Dropping the stream
/// detaches the worker — it finishes its queue and exits on its own — so
/// cancellation goes through the run's own token ([`SynthStream::cancel`]),
/// never a shared engine flag: a stale abort from a withdrawn preload must
/// not kill the audio being played now.
pub struct SynthStream {
    rx: Receiver<SynthEvent>,
    /// This run's cancellation token, checked between AR frames and at every
    /// chunk boundary. Each stream gets a fresh one, so cancelling an old or
    /// superseded run cannot touch a newer one.
    cancelled: Arc<AtomicBool>,
}

impl SynthStream {
    /// The next event, blocking until it arrives. `None` only if the worker
    /// died without reporting — unreachable from this API: every exit path
    /// sends `Done`.
    pub fn recv(&self) -> Option<SynthEvent> {
        self.rx.recv().ok()
    }

    /// Like [`recv`](Self::recv), but waits at most `timeout`: a consumer that
    /// also tracks an audible-stall budget needs to observe the waiting itself
    /// instead of blocking inside the stream.
    pub fn recv_timeout(
        &self,
        timeout: std::time::Duration,
    ) -> Result<SynthEvent, mpsc::RecvTimeoutError> {
        self.rx.recv_timeout(timeout)
    }

    /// Cancel THIS run only. Delivered chunks stay valid; the run ends with
    /// `StreamOutcome::Cancelled` at the next checkpoint.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// This run's cancellation token, for registries that track live runs so
    /// a superseded one can be stopped without touching this stream's owner.
    pub fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }
}

/// Live state of an in-flight autoregressive synthesis for one chunk.
struct ArSession {
    /// The chunk's carried flow_lm states (primed by phases 1+2).
    flow_states: PocketStates,
    previous_latent: Vec<f32>,
    frame_idx: usize,
    max_frames: usize,
    gate: EosGate,
    done: bool,
}

/// What a phase-3 `flow_lm_main` call returns.
struct ArCapture {
    conditioning: Vec<f32>,
    eos_logit: f32,
}

/// The inference half of the engine, cloned out of it for one run.
///
/// The bundle facts, tokenizer and voice embedding are owned (Arc/Vec); the
/// four sessions are reached through their shared mutexes, which ORT's own
/// Run-safety requires: a session is never driven by two runs at once. That
/// keeps the exclusivity `&mut self` used to give — expressed across threads
/// now — so cancel, voice listing and engine swap proceed while a run plays,
/// and a preload can warm the NEXT paragraph while the current one sounds.
struct Worker {
    bundle: Arc<PocketBundle>,
    tokenizer: Arc<PocketTokenizer>,
    text_conditioner: Arc<Mutex<Session>>,
    mimi_decoder: Arc<Mutex<Session>>,
    flow_lm_main: Arc<Mutex<Session>>,
    flow_lm_flow: Arc<Mutex<Session>>,
    bos_before_voice: Vec<f32>,
    voice_embedding: Vec<f32>,
    voice_key: String,
    /// Per-run xorshift state, seeded from the engine's advancing counter so
    /// consecutive requests never repeat identical noise draws.
    rng: u32,
    dynamic_flow_cache: bool,
    engine_name: String,
    /// THIS run's cancellation token (fresh per stream): stopping one run —
    /// a superseded paragraph, a withdrawn preload — never touches another.
    cancelled: Arc<AtomicBool>,
    /// The engine-wide stop flag (engine swap, shutdown), checked alongside
    /// the run token so a global cancel still reaches every live run.
    stopped: Arc<AtomicBool>,
}

impl Worker {
    /// This run should stop: its own token was set, or the engine is being
    /// swapped out under it.
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed) || self.stopped.load(Ordering::Relaxed)
    }

    /// Deterministic gaussian noise (xorshift32 + Box-Muller). Not crypto;
    /// fine for sampling noise. Owned by the run: the engine's shared counter
    /// only seeds it.
    fn next_gaussian(&mut self) -> f32 {
        let mut x = (self.rng.wrapping_add(0x6D2B79F5)) | 1;
        self.rng = x;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        let u1 = ((x >> 8) as f32 / 16777216.0).max(1e-9);
        let u2 = ((x >> 8) ^ 0x5F3759DF) as f32 / 16777216.0;
        let radius = (-2.0 * u1.ln()).sqrt();
        radius * (2.0 * std::f32::consts::PI * u2).cos()
    }

    /// Run every mini-chunk in order, sending each finished chunk through
    /// `tx` as soon as it completes (that is the whole point: the consumer
    /// plays chunk 0 while this loop still generates chunk 1). Ends with a
    /// single `Done` carrying the outcome and the total delivered audio in
    /// playable seconds. Cancellation is checked between AR frames and at
    /// every chunk boundary; a cancelled run reports what already arrived.
    fn run_chunks(
        mut self,
        tx: Sender<SynthEvent>,
        chunks: Vec<String>,
        sample_rate: u32,
    ) {
        let mut index = 0usize;
        let mut total_seconds = 0.0f64;
        for chunk in &chunks {
            // Checked at every chunk boundary, exactly where the old blocking
            // loop checked it: a cancel between chunks ends the run without
            // starting the next one. Mid-chunk cancels surface through
            // synthesize_chunk's own error (its AR loop checks the same
            // token). Only THIS run's token and the engine-wide stop flag
            // count — another run's cancel never reaches here.
            if self.is_cancelled() {
                let _ = tx.send(SynthEvent::Done {
                    outcome: StreamOutcome::Cancelled,
                    total_seconds,
                });
                return;
            }
            match self.synthesize_chunk(chunk) {
                Ok(pcm) => {
                    // Ensure at least one sample so the frontend receives a chunk
                    // and doesn't conclude the stream is over (which would cancel it).
                    let pcm = if pcm.is_empty() {
                        log::warn!("synthesize_chunk: empty PCM, sending 1-sample silence");
                        vec![0i16]
                    } else {
                        pcm
                    };
                    total_seconds += pcm.len() as f64 / sample_rate as f64;
                    log::info!("synthesize_chunk sending index={} pcm_len={} sample_rate={}", index, pcm.len(), sample_rate);
                if tx
                        .send(SynthEvent::Chunk {
                            index,
                            pcm,
                            sample_rate,
                        })
                        .is_err()
                    {
                        // Consumer gone: stop producing, nothing left to read.
                        return;
                    }
                    index += 1;
                }
                Ok(_) => {}
                Err(e) => {
                    // Cancellation mid-chunk or a failed run: whatever already
                    // arrived stays valid audio; the error text tells the
                    // consumer which happened.
                    let _ = tx.send(SynthEvent::Failed { message: e });
                    return;
                }
            }
        }
        let _ = tx.send(SynthEvent::Done {
            outcome: StreamOutcome::Complete,
            total_seconds,
        });
    }

    /// One mini-chunk end to end: tokenize, condition, AR-generate latents,
    /// decode with mimi incrementally, apply gain and fade.
    ///
    /// Streaming pipeline: instead of generating all AR frames then decoding
    /// once, we decode in blocks as soon as enough frames accumulate. This
    /// reduces time-to-first-audio within a chunk without introducing
    /// multi-threaded ONNX runs (which are unsafe with shared state).
    /// The block size matches the mimi exact-batch limit so each decode call
    /// is already optimal; leftover frames at EOS get one final partial batch.
    fn synthesize_chunk(&mut self, chunk: &str) -> Result<Vec<i16>, String> {
        let prepared = preprocess::prepare_chunk(chunk, &self.bundle);
        let tokens = self.tokenizer.encode(&prepared);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let max_tokens = self.bundle.max_token_per_chunk as usize;
        if tokens.len() > max_tokens {
            // preprocess::prepare_chunk puede agregar texto (espacios,
            // puntación terminal), empujando el chunk sobre los 50 tokens
            // después del preprocesamiento. Dividir en sub-chunks más
            // pequeños y sintetizar cada uno por separado en lugar de
            // rechazar el chunk entero — así no se pierde audio de la
            // oración.
            let sub_chunks = chunk_text_with(
                &self.tokenizer,
                self.bundle.max_token_per_chunk as usize,
                &prepared,
            );
            log::info!(
                "synthesize_chunk: oversize chunk divided into {} sub-chunks",
                sub_chunks.len()
            );
            let mut pcm = Vec::new();
            for (i, sub_chunk) in sub_chunks.iter().enumerate() {
                match self.synthesize_chunk_inner(sub_chunk) {
                    Ok(mut sub_pcm) => {
                        log::info!(
                            "synthesize_chunk: sub-chunk {}/{} -> {} PCM samples",
                            i + 1,
                            sub_chunks.len(),
                            sub_pcm.len()
                        );
                        pcm.append(&mut sub_pcm);
                    }
                    Err(e) => {
                        log::warn!(
                            "synthesize_chunk: sub-chunk {}/{} failed: {}",
                            i + 1,
                            sub_chunks.len(),
                            e
                        );
                        return Err(e);
                    }
                }
            }
            if pcm.is_empty() {
                log::warn!(
                    "synthesize_chunk: oversize chunk produced no audio ({} sub-chunks)",
                    sub_chunks.len()
                );
            }
            return Ok(pcm);
        }
        self.synthesize_chunk_inner(chunk)
    }

    /// Síntesis de un sub-chunk individual: la lógica original (sesión AR,
    /// decodificado mimi, gain y fade). Se usa directamente para chunks
    /// dentro del límite y por `synthesize_chunk` para cada sub-chunk de
    /// un chunk que preparó a más de `max_token_per_chunk` tokens.
    fn synthesize_chunk_inner(&mut self, chunk: &str) -> Result<Vec<i16>, String> {
        let prepared = preprocess::prepare_chunk(chunk, &self.bundle);
        let tokens = self.tokenizer.encode(&prepared);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        let mut ar = self.start_ar_session(&tokens, chunk)?;
        let noise_std = voices::temperature(&self.voice_key).sqrt();
        let dim = self.bundle.latent_dim as usize;
        let spf = self.bundle.samples_per_frame as usize;

        // Decode block size: use the mimi exact-batch capacity so each decode
        // call processes the maximum safe number of frames per run.
        let capacity = state::mimi_ring_capacity(
            &self.bundle.mimi_state_manifest,
            self.bundle.mimi_ring_axis,
        )?;
        let decode_block = state::max_exact_batch(capacity).max(1);

        // Pre-allocate PCM buffer sized to the hard cap (same as before).
        let max_pcm_samples = MAX_FRAMES_HARD_CAP * spf;
        let mut pcm_buf = vec![0.0f32; max_pcm_samples];
        let mut pcm_written = 0usize;
        let mut frame_count = 0usize;

        // Accumulator for frames not yet decoded.
        let mut latent_accum: Vec<f32> = Vec::with_capacity(decode_block * dim);

        loop {
            // Cooperative cancellation, checked between AR frames exactly as
            // the pre-streaming engine did: a cancel stops the run promptly
            // instead of finishing the chunk. Only this run's token and the
            // engine-wide stop flag count.
            if self.is_cancelled() {
                return Err("cancelled".into());
            }
            match self.step_ar(&mut ar, noise_std)? {
                Some(latent) => {
                    latent_accum.extend_from_slice(&latent);
                    frame_count += 1;

                    // Decode when we have a full block ready.
                    if frame_count >= decode_block {
                        let n_frames = frame_count;
                        self.decode_into(
                            &latent_accum,
                            n_frames,
                            &mut pcm_buf,
                            &mut pcm_written,
                        )?;
                        latent_accum.clear();
                        frame_count = 0;
                    }

                    if latent_accum.len() / dim >= MAX_FRAMES_HARD_CAP {
                        break;
                    }
                }
                None => break,
            }
        }

        // Final partial batch (EOS tail or remainder).
        if !latent_accum.is_empty() {
            let n_frames = latent_accum.len() / dim;
            self.decode_into(&latent_accum, n_frames, &mut pcm_buf, &mut pcm_written)?;
        }

        // Voice gain (#228 equivalent), then the chunk-end fade (#223).
        let gain = voices::gain_db(&self.engine_name, &self.voice_key);
        let pcm = &mut pcm_buf[..pcm_written];
        if gain != 0.0 {
            let linear = 10f32.powf(gain / 20.0);
            for s in pcm.iter_mut() {
                *s *= linear;
            }
        }
        fade_out_tail(pcm, (self.bundle.sample_rate as usize) * 40 / 1000);
        Ok(pcm_f32_to_pcm16(pcm))
    }

    /// Decode accumulated latent frames into `pcm_buf` starting at
    /// `pcm_written`, using the mimi decoder's exact-batch path. Advances
    /// `pcm_written` by the decoded sample count.
    fn decode_into(
        &mut self,
        latents: &[f32],
        num_frames: usize,
        pcm_buf: &mut Vec<f32>,
        pcm_written: &mut usize,
    ) -> Result<(), String> {
        if latents.is_empty() || num_frames == 0 {
            return Ok(());
        }
        let dim = self.bundle.latent_dim as usize;
        let capacity = state::mimi_ring_capacity(
            &self.bundle.mimi_state_manifest,
            self.bundle.mimi_ring_axis,
        )?;
        let batch = state::max_exact_batch(capacity);
        let mut mimi_states = state::init_states(&self.bundle.mimi_state_manifest);

        let mut start = 0usize;
        while start < num_frames {
            let end = (start + batch).min(num_frames);
            let n = end - start;
            let part: Vec<f32> = latents[start * dim..end * dim].to_vec();
            let latent_tensor = Tensor::from_array(([1usize, n, dim], part)).map_err(err)?;

            // Borrowed zero-copy state inputs. The session guard must outlive
            // the outputs: ort's SessionOutputs borrow the session itself
            // (its values are Arc'd into it), and ORT's Run is NOT thread
            // safe, so the lock stays held for the whole extract-and-carry.
            let mut session = self.mimi_decoder.lock().unwrap_or_else(|e| e.into_inner());
            let mut inputs: Vec<(String, SessionInputValue<'_>)> =
                Vec::with_capacity(1 + mimi_states.len());
            inputs.push(("latent".into(), latent_tensor.into()));
            state::bind_state_inputs_borrowed(
                &self.bundle.mimi_state_manifest,
                &mut mimi_states,
                &mut inputs,
            )?;
            let outputs = session.run(inputs).map_err(err)?;

            let value = outputs
                .get("audio_frame")
                .ok_or("mimi_decoder did not return 'audio_frame'")?;
            let tensor = value
                .view()
                .downcast::<DynTensorValueType>()
                .map_err(|e| format!("audio_frame: {e}"))?;
            let (_, data) = tensor.try_extract_tensor::<f32>().map_err(|e| format!("{e}"))?;

            let dest_start = *pcm_written;
            let dest_end = dest_start + data.len();
            if dest_end > pcm_buf.len() {
                return Err(format!(
                    "PCM buffer overflow: need {dest_end}, have {}",
                    pcm_buf.len()
                ));
            }
            pcm_buf[dest_start..dest_end].copy_from_slice(data);
            *pcm_written = dest_end;

            state::update_states_from_result(
                &self.bundle.mimi_state_manifest,
                &outputs,
                &mut mimi_states,
            )?;
            drop(outputs);
            drop(session);
            start = end;
        }
        Ok(())
    }

    /// Phase 1 (voice conditioning) + phase 2 (text conditioning), leaving
    /// the flow_lm state primed for the AR loop.
    fn start_ar_session(
        &mut self,
        tokens: &[u32],
        original_text: &str,
    ) -> Result<ArSession, String> {
        let prompt_rows =
            self.voice_embedding.len() / self.bundle.conditioning_dim as usize
                + if self.bundle.insert_bos_before_voice { 1 } else { 0 };

        // Size this chunk's KV caches to what it can actually use instead of
        // the manifest's full declared rows: every AR step binds and copies
        // all state slots, so the declared cache size is per-frame memory
        // traffic (bench: 1000→448 rows cut the AR frame from ~39 ms to
        // ~23 ms with bit-identical latents). Port of Android's
        // PocketCacheShapes.flowLenFor; only applied when the load-time
        // probe confirmed the graph accepts a resized cache axis.
        let estimate = estimate_max_frames(&self.bundle, tokens.len());
        let declared_rows =
            state::flow_rows(&self.bundle.flow_lm_state_manifest).unwrap_or(MAX_FRAMES_HARD_CAP);
        let cache_rows = if self.dynamic_flow_cache {
            // roundUp64(prompt + tokens + frame cap), never past the export's
            // declared position-table length.
            let need = prompt_rows + tokens.len() + estimate.min(MAX_FRAMES_HARD_CAP);
            (need.div_ceil(64) * 64).min(declared_rows)
        } else {
            declared_rows
        };
        let manifest = if cache_rows < declared_rows {
            state::flow_lm_manifest_at(&self.bundle, cache_rows)
        } else {
            self.bundle.flow_lm_state_manifest.clone()
        };
        let mut flow_states = state::init_states(&manifest);

        // PHASE 1: text_embeddings = bos_before_voice ++ voice_embedding.
        let total_frames = prompt_rows;
        let mut concat =
            Vec::with_capacity(total_frames * self.bundle.conditioning_dim as usize);
        if self.bundle.insert_bos_before_voice {
            concat.extend_from_slice(&self.bos_before_voice);
        }
        concat.extend_from_slice(&self.voice_embedding);
        self.run_flow_lm_main(
            &mut flow_states,
            &[],
            [1, 0, self.bundle.latent_dim as usize],
            &concat,
            [1, total_frames, self.bundle.conditioning_dim as usize],
            false,
        )?;

        // PHASE 2: text embeddings from the conditioner.
        let embeddings = self.run_text_conditioner(tokens)?;
        self.run_flow_lm_main(
            &mut flow_states,
            &[],
            [1, 0, self.bundle.latent_dim as usize],
            &embeddings,
            [1, tokens.len(), self.bundle.conditioning_dim as usize],
            false,
        )?;

        // Each AR frame writes one cache row; stop before the (possibly
        // resized) cache overflows instead of letting the graph throw.
        let max_frames =
            state::frame_budget(estimate, cache_rows, prompt_rows, tokens.len()).min(MAX_FRAMES_HARD_CAP);

        Ok(ArSession {
            flow_states,
            previous_latent: vec![f32::NAN; self.bundle.latent_dim as usize],
            frame_idx: 0,
            max_frames,
            gate: EosGate::new(
                frames_after_eos(&self.bundle, original_text),
                super::eos_gate::CONFIRM_LOGIT,
                self.bundle.eos_threshold,
                self.bundle.min_frames_before_eos as usize,
            ),
            done: false,
        })
    }

    /// Advance the AR session by one frame. Returns the new latent, or
    /// `None` when the session is done (max frames or EOS gate ended it).
    fn step_ar(&mut self, ar: &mut ArSession, noise_std: f32) -> Result<Option<Vec<f32>>, String> {
        if ar.done || ar.frame_idx >= ar.max_frames {
            return Ok(None);
        }
        let capture = self.run_flow_lm_main_capture(
            &mut ar.flow_states,
            &ar.previous_latent.clone(),
            [1, 1, self.bundle.latent_dim as usize],
            &[],
            [1, 0, self.bundle.conditioning_dim as usize],
        )?;
        let next = self.flow_euler(&capture.conditioning, noise_std)?;
        let should_stop = ar.gate.on_frame(ar.frame_idx, capture.eos_logit);
        ar.previous_latent = next.clone();
        ar.frame_idx += 1;
        ar.done = should_stop;
        Ok(Some(next))
    }

    /// `text_conditioner(tokens)` → flat embeddings `[T, conditioningDim]`.
    fn run_text_conditioner(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let token_ids: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
        let input = Tensor::from_array(([1usize, tokens.len()], token_ids)).map_err(err)?;
        // The guard outlives the outputs (they borrow the session) and ORT's
        // Run is not thread safe, so the lock is held for the whole call.
        let mut session = self.text_conditioner.lock().unwrap_or_else(|e| e.into_inner());
        let outputs = session
            .run(ort::inputs!["token_ids" => input])
            .map_err(err)?;
        let value = outputs
            .get("embeddings")
            .ok_or("text_conditioner did not return 'embeddings'")?;
        let tensor = value
            .view()
            .downcast::<DynTensorValueType>()
            .map_err(|e| format!("embeddings: {e}"))?;
        let (_, data) = tensor.try_extract_tensor::<f32>().map_err(|e| format!("{e}"))?;
        Ok(data.to_vec())
    }

    /// Run flow_lm_main once with the given sequence/text embeddings,
    /// carrying states through. When `capture` is true, reads the
    /// `conditioning` and `eos_logit` outputs (phase 3 needs them).
    ///
    /// State inputs are borrowed zero-copy over the slots' own storage (no
    /// per-step clone); the owned sequence/text tensors are built first so
    /// their borrows do not overlap the state borrows.
    fn run_flow_lm_main(
        &mut self,
        states: &mut PocketStates,
        sequence: &[f32],
        sequence_shape: [usize; 3],
        text_embeds: &[f32],
        text_shape: [usize; 3],
        capture: bool,
    ) -> Result<Option<ArCapture>, String> {
        // Owned non-state inputs first (they clone their small slices into
        // OrtValues; these are tiny relative to the KV caches).
        let seq_tensor = Tensor::from_array((sequence_shape, sequence.to_vec()))
            .map_err(err)?;
        let text_tensor = Tensor::from_array((text_shape, text_embeds.to_vec()))
            .map_err(err)?;

        // Borrowed state inputs over the slots' storage. The session guard
        // outlives the outputs (they borrow the session) and ORT's Run is not
        // thread safe, so the lock is held from bind through state carry.
        let mut session = self.flow_lm_main.lock().unwrap_or_else(|e| e.into_inner());
        let mut inputs: Vec<(String, SessionInputValue<'_>)> =
            Vec::with_capacity(2 + states.len());
        inputs.push(("sequence".into(), seq_tensor.into()));
        inputs.push(("text_embeddings".into(), text_tensor.into()));
        state::bind_state_inputs_borrowed(
            &self.bundle.flow_lm_state_manifest,
            states,
            &mut inputs,
        )?;
        let outputs = session.run(inputs).map_err(err)?;

        let captured = if capture {
            let cond_value = outputs
                .get("conditioning")
                .ok_or("flow_lm_main did not return 'conditioning'")?;
            let cond_tensor = cond_value
                .view()
                .downcast::<DynTensorValueType>()
                .map_err(|e| format!("conditioning: {e}"))?;
            let (_, cond) = cond_tensor.try_extract_tensor::<f32>().map_err(|e| format!("{e}"))?;
            let eos_value = outputs
                .get("eos_logit")
                .ok_or("flow_lm_main did not return 'eos_logit'")?;
            let eos_tensor = eos_value
                .view()
                .downcast::<DynTensorValueType>()
                .map_err(|e| format!("eos_logit: {e}"))?;
            let (_, eos) = eos_tensor.try_extract_tensor::<f32>().map_err(|e| format!("{e}"))?;
            Some(ArCapture {
                conditioning: cond.to_vec(),
                eos_logit: eos.first().copied().unwrap_or(f32::NEG_INFINITY),
            })
        } else {
            None
        };
        state::update_states_from_result(&self.bundle.flow_lm_state_manifest, &outputs, states)?;
        Ok(captured)
    }

    /// Same as `run_flow_lm_main` but always captures (phase 3).
    fn run_flow_lm_main_capture(
        &mut self,
        states: &mut PocketStates,
        sequence: &[f32],
        sequence_shape: [usize; 3],
        text_embeds: &[f32],
        text_shape: [usize; 3],
    ) -> Result<ArCapture, String> {
        self.run_flow_lm_main(states, sequence, sequence_shape, text_embeds, text_shape, true)?
            .ok_or_else(|| "capture requested but none returned".to_string())
    }

    /// Euler-integrated flow matching: walks x from random noise toward the
    /// conditioning target across LSD_DECODE_STEPS flow-net calls.
    fn flow_euler(&mut self, conditioning: &[f32], noise_std: f32) -> Result<Vec<f32>, String> {
        let latent_dim = self.bundle.latent_dim as usize;
        let mut current: Vec<f32> = Vec::with_capacity(latent_dim);
        for _ in 0..latent_dim {
            let mut x = self.next_gaussian() * noise_std;
            // Rejection sample (trunc_normal_ semantics).
            while x > NOISE_CLAMP_ABS || x < -NOISE_CLAMP_ABS {
                x = self.next_gaussian() * noise_std;
            }
            current.push(x);
        }
        let steps = LSD_DECODE_STEPS;
        let dt = 1.0 / steps as f32;
        let c_tensor =
            Tensor::from_array(([1usize, conditioning.len()], conditioning.to_vec())).map_err(err)?;
        for j in 0..steps {
            let s = j as f32 / steps as f32;
            let t = (j + 1) as f32 / steps as f32;
            let s_tensor = Tensor::from_array(([1usize, 1usize], vec![s])).map_err(err)?;
            let t_tensor = Tensor::from_array(([1usize, 1usize], vec![t])).map_err(err)?;
            let x_tensor =
                Tensor::from_array(([1usize, latent_dim], current.clone())).map_err(err)?;
            // The guard outlives the outputs (they borrow the session); ORT's
            // Run is not thread safe, so the lock is held for the whole call.
            let mut session = self.flow_lm_flow.lock().unwrap_or_else(|e| e.into_inner());
            let outputs = session
                .run(ort::inputs![
                    "c" => c_tensor.view(),
                    "s" => s_tensor,
                    "t" => t_tensor,
                    "x" => x_tensor,
                ])
                .map_err(err)?;
            let value = outputs
                .get("flow_dir")
                .ok_or("flow_lm_flow did not return 'flow_dir'")?;
            let tensor = value
                .view()
                .downcast::<DynTensorValueType>()
                .map_err(|e| format!("flow_dir: {e}"))?;
            let (_, data) = tensor.try_extract_tensor::<f32>().map_err(|e| format!("{e}"))?;
            for k in 0..latent_dim {
                current[k] += data[k] * dt;
            }
        }
        Ok(current)
    }
}

pub struct PocketEngine {
    /// The ONNX Runtime environment. Held so the sessions' lifetime is tied
    /// to the engine; ort never reads it back after session creation.
    #[allow(dead_code)]
    env: Environment,
    bundle: Arc<PocketBundle>,
    tokenizer: Arc<PocketTokenizer>,
    // Sessions behind shared locks: streaming synthesis drives them from a
    // worker thread while the registry stays usable (cancel, voice listing).
    // ort's Session is Send+Sync — its graph handle lives in an Arc and ORT
    // serializes concurrent Run calls on one session internally — but this
    // engine never relies on that: exactly one run exists at a time (the
    // synth slot holds one stream, and `synthesize` joins the previous one),
    // so every lock below is held exclusively by its producer for the whole
    // chunk and no two runs ever touch a session together.
    text_conditioner: Arc<Mutex<Session>>,
    mimi_decoder: Arc<Mutex<Session>>,
    flow_lm_main: Arc<Mutex<Session>>,
    flow_lm_flow: Arc<Mutex<Session>>,
    bos_before_voice: Vec<f32>,
    speaker_projection: Vec<f32>,
    /// Shared latents file (every voice's `[frames, 32]` latent concatenated).
    latents_path: PathBuf,
    /// Latent cache: voice key Ã¢â€ â€™ embedding (latent Ãƒâ€” projection).
    voice_embeddings: Mutex<HashMap<String, Vec<f32>>>,
    /// Engine id used for gain lookup ("pocket-tts-es" etc.).
    engine_name: String,
    /// Set while a synthesis runs; the AR loop checks it between frames.
    cancelled: Arc<AtomicBool>,
    rng_state: AtomicU32,
    /// flow_lm_main's KV caches may be bound shorter than the manifest's
    /// declared rows (dyncache graphs). Probed once at load.
    dynamic_flow_cache: bool,
}

impl PocketEngine {
    /// Load an engine from a bundle directory. `latents_path` is the shared
    /// `latents.bin` carrying every voice's latent. `onnxruntime_path` is the
    /// ONNX Runtime dynamic library to load (Windows: the bundled
    /// `onnxruntime.dll`).
    pub fn load(
        engine_dir: &Path,
        engine_name: &str,
        latents_path: PathBuf,
        onnxruntime_path: &Path,
    ) -> Result<Self, String> {
        let bundle_path = engine_dir.join("bundle.json");
        let bundle = PocketBundle::load(&bundle_path)?;

        // Refuse a download that holds a voice encoder: these precomputed
        // voices are the only ones (no cloning capability).
        if bundle.onnx_files.names_encoder || has_encoder_file(engine_dir) {
            return Err(format!(
                "{} holds a voice encoder; it must not",
                engine_dir.display()
            ));
        }

        let tokenizer_path = engine_dir.join("tokenizer.model");
        let tokenizer = PocketTokenizer::load(&tokenizer_path)?;

        let bos_path = engine_dir.join("bos_before_voice.npy");
        let bos = npy::read_float32(&bos_path).map_err(|e| format!("bos_before_voice.npy: {e}"))?;
        if bos.data.len() != bundle.conditioning_dim as usize {
            return Err(format!(
                "bos_before_voice.npy has {} floats; expected {}",
                bos.data.len(),
                bundle.conditioning_dim
            ));
        }

        let proj_path = engine_dir.join("speaker_proj.npy");
        let projection =
            npy::read_float32(&proj_path).map_err(|e| format!("speaker_proj.npy: {e}"))?;
        if projection.shape.len() != 2
            || projection.shape[0] != voices::LATENT_DIM
            || projection.shape[1] != bundle.conditioning_dim as usize
        {
            return Err(format!(
                "speaker_proj.npy shape {:?}, expected [32, {}]",
                projection.shape, bundle.conditioning_dim
            ));
        }

        // ONNX Runtime environment from the bundled dylib.
        let env = ort::init_from(onnxruntime_path)
            .map_err(|e| format!("ONNX Runtime at {}: {e}", onnxruntime_path.display()))?
            .build()
            .map_err(|e| format!("ONNX Runtime environment: {e}"))?;

        // Sessions: CPU execution provider only. Threads: physical cores (or
        // the parallelism cap when detection is unavailable), never logical
        // processors — batch-1 graphs gain nothing from SMT siblings and
        // oversubscription costs sync time (bench: 12 threads == 6 within
        // noise, both beat 3–4). Same thread count for all four sessions:
        // the old asymmetric half-split measured slower on desktop CPUs
        // (the big.LITTLE reasoning behind it does not transfer). Intra-op
        // spinning is disabled: with ~25 short runs per second its wake-up
        // waits burned whole cores between frames (bench: AR frame 98 ms →
        // 40 ms; parity with the Android engine's session plan).
        let threads = physical_cores().unwrap_or_else(|| {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
        });
        let text_conditioner =
            make_session(&env, engine_dir, &bundle.onnx_files.text_conditioner, threads)?;
        let mimi_decoder =
            make_session(&env, engine_dir, &bundle.onnx_files.mimi_decoder, threads)?;
        let flow_lm_main =
            make_session(&env, engine_dir, &bundle.onnx_files.flow_lm_main, threads)?;
        let flow_lm_flow =
            make_session(&env, engine_dir, &bundle.onnx_files.flow_lm_flow, threads)?;

        // Probe whether flow_lm_main's KV cache axis is dynamic (the
        // `*_dyncache` exports resize it; the shipped legacy graphs reject
        // any other length). One tiny run per graph with a shortened cache
        // tells us: success => per-chunk cache sizing is safe, failure =>
        // always use the declared rows. Probed on throwaway states so a
        // failing graph never poisons a real synthesis.
        let mut probe = flow_lm_main;
        let dynamic_flow_cache = Self::probe_dynamic_flow_cache(&mut probe, &bundle);

        Ok(Self {
            env,
            bundle: Arc::new(bundle),
            tokenizer: Arc::new(tokenizer),
            text_conditioner: Arc::new(Mutex::new(text_conditioner)),
            mimi_decoder: Arc::new(Mutex::new(mimi_decoder)),
            flow_lm_main: Arc::new(Mutex::new(probe)),
            flow_lm_flow: Arc::new(Mutex::new(flow_lm_flow)),
            bos_before_voice: bos.data,
            speaker_projection: projection.data,
            latents_path,
            voice_embeddings: Mutex::new(HashMap::new()),
            engine_name: engine_name.to_string(),
            cancelled: Arc::new(AtomicBool::new(false)),
            rng_state: AtomicU32::new(0x2545_F491),
            dynamic_flow_cache,
        })
    }

    /// The bundle's language tag.
    pub fn language(&self) -> &str {
        &self.bundle.language
    }

    pub fn sample_rate(&self) -> u32 {
        self.bundle.sample_rate as u32
    }

    /// Voices this engine can speak: its language's offered set whose latent
    /// is present in the latents file.
    pub fn available_voices(&self, language_code: &str) -> Vec<voices::VoiceInfo> {
        voices::voices_for(language_code)
            .into_iter()
            .filter(|v| voices::latent_location(v.key).is_some())
            .collect()
    }

    /// Whether flow_lm_main's KV caches may be bound at a shorter length than
    /// the manifest declares. Set once at load by probing the graph with a
    /// resized cache axis; when false every run uses the declared size.
    pub fn dynamic_flow_cache(&self) -> bool {
        self.dynamic_flow_cache
    }

    /// Probe: does flow_lm_main accept a KV cache axis shorter than the
    /// manifest declares (the `*_dyncache` exports do; legacy static graphs
    /// reject any other length)? One minimal phase-3-shaped run on throwaway
    /// states answers it; any graph error means static and the engine keeps
    /// the declared size everywhere. Costs one tiny inference at load.
    fn probe_dynamic_flow_cache(session: &mut Session, bundle: &PocketBundle) -> bool {
        // Nothing to resize when the manifest declares <=64 rows or no cache.
        if !matches!(state::flow_rows(&bundle.flow_lm_state_manifest), Ok(rows) if rows > 64) {
            return false;
        }
        let shortened = state::flow_lm_manifest_at(bundle, 64);
        let states = state::init_states(&shortened);
        let dim = bundle.conditioning_dim as usize;
        let latent = bundle.latent_dim as usize;
        let mut inputs: Vec<(String, DynTensor)> = Vec::with_capacity(2 + shortened.len());
        inputs.push((
            "sequence".into(),
            Tensor::from_array(([1usize, 1usize, latent], vec![f32::NAN; latent]))
                .map(|t| t.upcast())
                .unwrap(),
        ));
        inputs.push((
            "text_embeddings".into(),
            Tensor::from_array(([1usize, 0usize, dim], Vec::<f32>::new()))
                .map(|t| t.upcast())
                .unwrap(),
        ));
        if state::bind_state_inputs(&shortened, &states, &mut inputs).is_err() {
            return false;
        }
        session.run(inputs).is_ok()
    }

    /// The default voice for a language (its featured voice when present).
    pub fn default_voice(&self, language_code: &str) -> Option<String> {
        self.available_voices(language_code)
            .first()
            .map(|v| v.key.to_string())
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// The engine-wide stop flag, for racing a global cancel against running
    /// synths from another thread. Individual runs carry their own tokens
    /// ([`SynthStream::cancel`]); this one only stops EVERYTHING (engine swap,
    /// shutdown).
    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancelled)
    }

    /// Synthesize `text` with `voice_key` (a voice key like "zerocool").
    /// Returns one chunk per sentence-sized mini-chunk, in order. Blocks
    /// until done or cancelled; `progress` receives cumulative PCM bytes.
    pub fn synthesize(
        &self,
        text: &str,
        voice_key: &str,
        progress: &(dyn Fn(usize) + Send + Sync),
    ) -> Result<Vec<SynthChunk>, String> {
        // Drain the streaming producer on this thread: identical output to
        // the pre-streaming path (same chunks, same order, same cancellation
        // semantics), so existing callers keep their behavior untouched.
        let mut produced = 0usize;
        let mut out = Vec::new();
        let stream = self.synthesize_stream(text, voice_key)?;
        while let Some(event) = stream.recv() {
            match event {
                SynthEvent::Chunk { pcm, sample_rate, .. } => {
                    produced += pcm.len() * 2;
                    progress(produced);
                    out.push(SynthChunk { pcm, sample_rate });
                }
                SynthEvent::Done { outcome, .. } => {
                    // A cancel between chunks ends the run here, exactly where
                    // the old blocking loop's per-chunk check ended it: the
                    // caller sees Err("cancelled"), never a completed result.
                    if outcome == StreamOutcome::Cancelled {
                        return Err("cancelled".into());
                    }
                }
                SynthEvent::Failed { message } => return Err(message),
            }
        }
        Ok(out)
    }

    /// The same synthesis as [`synthesize`](Self::synthesize), but each
    /// ready mini-chunk is sent through a channel the moment it completes
    /// instead of after the whole text: the producer runs ahead of the
    /// consumer, so playback can start on the first chunk while generation
    /// continues — no paragraph boundary waits on a full-text round trip.
    ///
    /// Chunking and preprocessing happen here on the calling thread (cheap);
    /// the inference itself moves to a worker that owns everything it touches.
    /// Sessions are reached through their mutexes, so two runs never drive one
    /// session at once even when a preload overlaps playback. Cancellation is
    /// per-run: each stream carries a fresh token ([`SynthStream::cancel`]),
    /// checked between AR frames and at every chunk boundary, so stopping a
    /// superseded paragraph or a withdrawn preload cannot touch the audio
    /// being played now. A cancelled run reports what already arrived via
    /// `StreamOutcome::Cancelled`.
    pub fn synthesize_stream(
        &self,
        text: &str,
        voice_key: &str,
    ) -> Result<SynthStream, String> {
        // A new run clears the engine-wide stop flag: it was set by a cancel
        // or an engine swap, and the thing that set it is done with it. Per-
        // run tokens are never shared, so clearing here cannot resurrect a
        // cancelled paragraph — only future runs start fresh.
        self.cancelled.store(false, Ordering::Relaxed);
        let token = Arc::new(AtomicBool::new(false));
        let prepared = preprocess::prepare_chunk(text, &self.bundle);
        if prepared.trim().is_empty() {
            // Nothing to say: an empty stream that still reports Done, so the
            // consumer terminates exactly like a normal run.
            let (tx, rx) = mpsc::channel();
            let _ = tx.send(SynthEvent::Done {
                outcome: StreamOutcome::Complete,
                total_seconds: 0.0,
            });
            return Ok(SynthStream {
                rx,
                cancelled: token,
            });
        }
        let chunks = self.chunk_text(&prepared);
        let voice_embedding = self.voice_embedding(voice_key)?;
        // Per-run RNG seed from the engine's advancing state: consecutive
        // requests never repeat identical noise draws. The worker owns the
        // bundle facts, tokenizer and voice embedding it needs; it reaches the
        // four sessions through clones of the engine's mutexes' Arc handles,
        // so nothing borrows the registry and a cancel or engine swap can
        // proceed while it runs.
        let seed = self.rng_state.fetch_add(0x9E37_79B9, Ordering::Relaxed);
        let work = Arc::new(Worker {
            bundle: Arc::clone(&self.bundle),
            tokenizer: Arc::clone(&self.tokenizer),
            text_conditioner: Arc::clone(&self.text_conditioner),
            mimi_decoder: Arc::clone(&self.mimi_decoder),
            flow_lm_main: Arc::clone(&self.flow_lm_main),
            flow_lm_flow: Arc::clone(&self.flow_lm_flow),
            bos_before_voice: self.bos_before_voice.clone(),
            voice_embedding,
            voice_key: voice_key.to_string(),
            rng: seed,
            dynamic_flow_cache: self.dynamic_flow_cache,
            engine_name: self.engine_name.clone(),
            cancelled: Arc::clone(&token),
            stopped: Arc::clone(&self.cancelled),
        });
        let sample_rate = self.sample_rate();
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("marmalade-synth".into())
            .stack_size(16 * 1024 * 1024)
            .spawn(move || {
                // Arc::try_unwrap succeeds whenever this run is the only
                // holder (the registry drops its handle when the stream ends);
                // a failed unwrap means another holder outlived us, and the
                // worker simply runs on the last clone instead.
                let worker = match Arc::try_unwrap(work) {
                    Ok(worker) => worker,
                    Err(shared) => Worker {
                        bundle: Arc::clone(&shared.bundle),
                        tokenizer: Arc::clone(&shared.tokenizer),
                        text_conditioner: Arc::clone(&shared.text_conditioner),
                        mimi_decoder: Arc::clone(&shared.mimi_decoder),
                        flow_lm_main: Arc::clone(&shared.flow_lm_main),
                        flow_lm_flow: Arc::clone(&shared.flow_lm_flow),
                        bos_before_voice: shared.bos_before_voice.clone(),
                        voice_embedding: shared.voice_embedding.clone(),
                        voice_key: shared.voice_key.clone(),
                        rng: shared.rng,
                        dynamic_flow_cache: shared.dynamic_flow_cache,
                        engine_name: shared.engine_name.clone(),
                        cancelled: Arc::clone(&shared.cancelled),
                        stopped: Arc::clone(&shared.stopped),
                    },
                };
                worker.run_chunks(tx, chunks, sample_rate);
            })
            .map_err(|e| format!("synth thread: {e}"))?;
        Ok(SynthStream {
            rx,
            cancelled: token,
        })
    }


    /// A voice's embedding: its shared latent × the speaker projection.
    fn voice_embedding(&self, voice_key: &str) -> Result<Vec<f32>, String> {
        if let Some(hit) = self
            .voice_embeddings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(voice_key)
        {
            return Ok(hit.clone());
        }
        let loc = voices::latent_location(voice_key)
            .ok_or_else(|| format!("no shared latent for voice '{voice_key}'"))?;
        use std::io::{Read, Seek, SeekFrom};
        let mut reader = std::io::BufReader::new(
            std::fs::File::open(&self.latents_path)
                .map_err(|e| format!("{}: {e}", self.latents_path.display()))?,
        );
        reader.seek(SeekFrom::Start(loc.offset)).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; loc.frames * voices::LATENT_DIM * 4];
        reader.read_exact(&mut buf).map_err(|e| e.to_string())?;
        let mut latent = vec![0.0f32; loc.frames * voices::LATENT_DIM];
        for (i, chunk) in buf.chunks(4).enumerate() {
            latent[i] = f32::from_le_bytes(chunk.try_into().unwrap());
        }
        let out_dim = self.bundle.conditioning_dim as usize;
        let embedding = project(&latent, &self.speaker_projection, out_dim)?;
        self.voice_embeddings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(voice_key.to_string(), embedding.clone());
        Ok(embedding)
    }

    /// Split prepared text into sentence-sized chunks (the Android app's
    /// outer-chunk discipline: sentence-only splits, oversized sentences
    /// sub-split by comma then words).
    fn chunk_text(&self, prepared: &str) -> Vec<String> {
        let sentences = split_sentences(prepared);
        let mut chunks: Vec<String> = Vec::new();
        let mut current = String::new();
        for sentence in sentences {
            if sentence.trim().is_empty() {
                continue;
            }
            let candidate = if current.is_empty() {
                sentence.clone()
            } else {
                format!("{current} {sentence}")
            };
            let token_count = self.tokenizer.encode(&candidate).len();
            if token_count <= self.bundle.max_token_per_chunk as usize {
                current = candidate;
            } else {
                if !current.is_empty() {
                    chunks.push(std::mem::take(&mut current));
                }
                chunks.extend(self.subsplit(&sentence));
            }
        }
        if !current.is_empty() {
            chunks.push(current);
        }
        chunks
    }

    fn subsplit(&self, sentence: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut current = String::new();
        for part in sentence.split([',', ';', ':']) {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let candidate = if current.is_empty() {
                part.to_string()
            } else {
                format!("{current}, {part}")
            };
            if self.tokenizer.encode(&candidate).len() <= self.bundle.max_token_per_chunk as usize
            {
                current = candidate;
            } else {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
                out.extend(self.split_long_word(part));
            }
        }
        if !current.is_empty() {
            out.push(current);
        }
        out
    }

    fn split_long_word(&self, word: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut current = String::new();
        for ch in word.chars() {
            let candidate = format!("{current}{ch}");
            if self.tokenizer.encode(&candidate).len() <= self.bundle.max_token_per_chunk as usize
            {
                current = candidate;
            } else {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
                current = ch.to_string();
            }
        }
        if !current.is_empty() {
            out.push(current);
        }
        out
    }
}

fn err(e: ort::Error) -> String {
    format!("{e}")
}

fn has_encoder_file(engine_dir: &Path) -> bool {
    std::fs::read_dir(engine_dir)
        .map(|entries| {
            entries.filter_map(|e| e.ok()).any(|e| {
                e.path()
                    .extension()
                    .is_some_and(|ext| ext == "onnx")
                    && e.file_name().to_string_lossy().contains("encoder")
            })
        })
        .unwrap_or(false)
}

fn make_session(env: &Environment, engine_dir: &Path, file: &str, threads: usize) -> Result<Session, String> {
    let path = engine_dir.join(file);
    Session::builder(env)
        .map_err(|e| format!("{e}"))?
        .with_intra_threads(threads)
        .map_err(|e| format!("{e}"))?
        // ORT's default is spin-wait ON; for the many short autoregressive
        // runs of this engine it burns cores between frames without adding
        // throughput. The Android engine disables it too (PocketEngine.kt).
        .with_intra_op_spinning(false)
        .map_err(|e| format!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| format!("{e}"))?
        .commit_from_file(&path)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Physical core count via GetLogicalProcessorInformationEx (walks records,
/// counting PROCESSOR_CORE relationship entries so SMT siblings collapse to
/// one core). `None` when the API is unavailable or reports nothing sane;
/// callers fall back to available_parallelism.
fn physical_cores() -> Option<usize> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(rel: u32, buf: *mut u8, len: *mut u32) -> i32;
    }
    const REL_ALL: u32 = 0;
    const REL_PROCESSOR_CORE: u32 = 5;
    // Each record: Relationship(u32) + Reserved/Size(u32) + payload. Walk by
    // the Size field that follows the relationship tag.
    let mut buf = vec![0u8; 64 * 1024];
    let mut len = buf.len() as u32;
    if unsafe { GetLogicalProcessorInformationEx(REL_ALL, buf.as_mut_ptr(), &mut len) } == 0 {
        if len == 0 {
            return None;
        }
        buf = vec![0u8; len as usize];
        if unsafe { GetLogicalProcessorInformationEx(REL_ALL, buf.as_mut_ptr(), &mut len) } == 0 {
            return None;
        }
    }
    let mut cores = 0usize;
    let mut off = 0usize;
    while off + 8 <= len as usize {
        let relationship = u32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
        let size = u32::from_le_bytes(buf[off + 4..off + 8].try_into().ok()?) as usize;
        if size < 8 {
            return None; // malformed record list
        }
        if relationship == REL_PROCESSOR_CORE {
            cores += 1;
        }
        off += size;
    }
    if cores == 0 {
        None
    } else {
        Some(cores)
    }
}

/// `[frames, out]`: the latent (`[frames, 32]`) times the projection
/// (`[32, out]`), both row-major.
fn project(z: &[f32], w: &[f32], out: usize) -> Result<Vec<f32>, String> {
    if !z.len().is_multiple_of(voices::LATENT_DIM) || w.len() != voices::LATENT_DIM * out {
        return Err(format!(
            "latent {} / projection {} don't fit {} Ãƒâ€” {out}",
            z.len(),
            w.len(),
            voices::LATENT_DIM
        ));
    }
    let frames = z.len() / voices::LATENT_DIM;
    let mut e = vec![0.0f32; frames * out];
    for f in 0..frames {
        for k in 0..voices::LATENT_DIM {
            let a = z[f * voices::LATENT_DIM + k];
            for j in 0..out {
                e[f * out + j] += a * w[k * out + j];
            }
        }
    }
    Ok(e)
}

/// Estimate a generous safety cap on generated frames: speech Ã¢â€°Ë† 1 frame per
/// 3-character token, padded by 2 seconds.
fn estimate_max_frames(bundle: &PocketBundle, num_tokens: usize) -> usize {
    let seconds = num_tokens as f64 / 3.0 + 2.0;
    let frames = (seconds * bundle.frame_rate).ceil() as usize;
    frames.clamp(1, MAX_FRAMES_HARD_CAP)
}

/// Frames after the EOS crossing: the bundle's recommendation, else 3 for a
/// Ã¢â€°Â¤4-word input else 1, plus 2 for safety (Python ground truth).
fn frames_after_eos(bundle: &PocketBundle, original_text: &str) -> usize {
    if let Some(recommended) = bundle.model_recommended_frames_after_eos {
        return (recommended + 2) as usize;
    }
    let word_count = original_text.split_whitespace().count();
    let base = if word_count <= 4 { 3 } else { 1 };
    base + 2
}

/// Raised-cosine fade-out over the last `n` samples, in place (#223).
fn fade_out_tail(pcm: &mut [f32], n: usize) {
    let len = n.min(pcm.len());
    if len == 0 {
        return;
    }
    let start = pcm.len() - len;
    for i in 0..len {
        let factor = 0.5 + 0.5 * (std::f32::consts::PI * (i + 1) as f32 / len as f32).cos();
        pcm[start + i] *= factor;
    }
}

/// Limited samples Ã¢â€ â€™ PCM16, truncating; NaN becomes 0.
fn pcm_f32_to_pcm16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| {
            let clamped = s.clamp(-1.0, 1.0);
            (clamped * 32767.0) as i16
        })
        .collect()
}

/// Sentence boundary: `.`, `!`, or `?` followed by whitespace (plus the CJK
/// enders, harmless for Spanish).
fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        current.push(chars[i]);
        if matches!(chars[i], '.' | '!' | '?' | '\u{3002}' | '\u{FF01}' | '\u{FF1F}') {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                current.push(chars[j]);
                j += 1;
            }
            out.push(current.trim().to_string());
            current.clear();
            i = j;
            continue;
        }
        i += 1;
    }
    if !current.trim().is_empty() {
        out.push(current.trim().to_string());
    }
    out
}

#[allow(dead_code)]
fn unused(_: Arc<Mutex<PocketStates>>, _: DynValue) {}


/// Split prepared text into sentence-sized sub-chunks no larger than
/// `max_token_per_chunk` tokens (Android's sentence/comma/word discipline).
/// Free function so both `PocketEngine` and `Worker` can reuse the same
/// splitting when a prepared chunk exceeds the token cap.
fn chunk_text_with(tokenizer: &PocketTokenizer, max_tokens: usize, prepared: &str) -> Vec<String> {
    log::debug!("chunk_text_with: splitting prepared text of {} bytes", prepared.len());
    let sentences = split_sentences(prepared);
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    for sentence in sentences {
        if sentence.trim().is_empty() {
            continue;
        }
        let candidate = if current.is_empty() {
            sentence.clone()
        } else {
            format!("{current} {sentence}")
        };
        let token_count = tokenizer.encode(&candidate).len();
        if token_count <= max_tokens {
            current = candidate;
        } else {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            chunks.extend(subsplit_with(tokenizer, max_tokens, &sentence));
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    log::debug!("chunk_text_with: produced {} sub-chunks", chunks.len());
    chunks
}

fn subsplit_with(tokenizer: &PocketTokenizer, max_tokens: usize, sentence: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for part in sentence.split([',', ';', ':']) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let candidate = if current.is_empty() {
            part.to_string()
        } else {
            format!("{current}, {part}")
        };
        if tokenizer.encode(&candidate).len() <= max_tokens {
            current = candidate;
        } else {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            out.extend(split_long_word_with(tokenizer, max_tokens, part));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn split_long_word_with(tokenizer: &PocketTokenizer, max_tokens: usize, word: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in word.chars() {
        let candidate = format!("{current}{ch}");
        if tokenizer.encode(&candidate).len() <= max_tokens {
            current = candidate;
        } else {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            current = ch.to_string();
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}
