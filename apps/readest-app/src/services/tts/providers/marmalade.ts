// Marmalade TTS (local ONNX speech synthesis) as a SpeechProvider. The Rust
// engine (tauri-plugin-native-tts, windows module) synthesizes PCM16 at the
// bundle's configured sample rate; this adapter owns the contract-level
// concerns: wrapping PCM into a WAV container decodeAudioData accepts, voice
// discovery per installed engine, and cancelling in-flight synthesis.
//
// Synthesis streams: the engine emits each finished mini-chunk over an IPC
// channel while it keeps generating, so this adapter accumulates chunks into
// one WAV as they land and hands the client partial audio through
// `options.onChunk` as soon as the first pieces arrive. Playback no longer
// waits for a whole paragraph's synthesis to finish before its first sample
// can be scheduled.
//
// No word boundaries are emitted by the engine, so word highlighting degrades
// to sentence highlighting — the documented behavior for boundary-less
// providers.

import { Channel, invoke } from '@tauri-apps/api/core';
import type { TTSVoice } from '../types';
import { getSpokenText } from '../spokenText';
import {
  PrefetchOptions,
  SpeechProvider,
  SpeechSynthesisRequest,
  SpeechSynthesisResult,
} from './types';

export const MARMALADE_TTS_ENGINE = 'marmalade-tts';

interface MarmaladeEngineInfo {
  engineId: string;
  languageCode: string;
  languageTag: string;
  displayName: string;
}

interface MarmaladeVoicesResponse {
  voices: { id: string; name: string; lang: string; gender?: 'male' | 'female' }[];
}

// One event of a streaming synthesis run, as the Rust command sends them.
// The Rust side serialises with serde(tag = "type", content = "data"), so the
// payload fields arrive nested under `data`; the handler below normalises that
// shape before use.
type MarmaladeStreamEvent =
  | { type: 'chunk'; data: { index: number; sampleRate: number; pcm: number[] } }
  | { type: 'done'; data: { totalSeconds: number; cancelled: boolean } }
  | { type: 'failed'; data: { message: string } };

// Flatten a wire event so downstream code reads index/sampleRate/pcm directly
// regardless of whether the transport nested them under `data`.
const eventData = (event: MarmaladeStreamEvent): Record<string, unknown> =>
  event.data ?? ({} as Record<string, unknown>);

// Languages the shipped catalogs cover; anything else has no installed
// engine and is reported unavailable.
const LANG_TAGS: Record<string, string> = {
  es: 'es-ES',
  de: 'de-DE',
  fr: 'fr-FR',
  pt: 'pt-BR',
  it: 'it-IT',
  nl: 'nl-NL',
  en: 'en-US',
};

// One in-flight synthesis run shared by every caller asking for the same
// spoken request: playback and the preload pass reach the same sentence
// around the same time, and synthesizing it twice would double the engine
// load exactly when the lookahead needs capacity most. `pieces` accumulate
// as chunks land; `waiters` are settled once per run end. `streamId` is this
// run's cancellation target — only the ORIGINATING call's abort may cancel
// it, a joining call's abort just stops waiting (the owner keeps the audio).
interface InflightRun {
  key: string;
  pieces: Uint8Array[];
  sampleRate: number;
  waiters: Array<{ resolve: () => void; reject: (err: Error) => void }>;
  streamId: number | null;
  originSignal: AbortSignal;
  settled: boolean;
}

const inflightKey = (req: SpeechSynthesisRequest): string =>
  JSON.stringify([req.lang, req.voice, req.pitch, req.text]);

const pcmToWav = (pcm: Uint8Array, sampleRate: number): ArrayBuffer => {
  const dataSize = pcm.byteLength;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);
  const ascii = (at: number, text: string) =>
    [...text].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  ascii(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  ascii(8, 'WAVE');
  ascii(12, 'fmt ');
  view.setUint32(16, 16, true); // fmt chunk size
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  ascii(36, 'data');
  view.setUint32(40, dataSize, true);
  new Uint8Array(buffer, 44).set(pcm);
  return buffer;
};

export class MarmaladeSpeechProvider implements SpeechProvider {
  readonly id = MARMALADE_TTS_ENGINE;
  readonly label = 'Marmalade TTS';
  // Local engines must not be cached: their audio comes straight from the
  // model, and the cache store would only duplicate what playback already
  // holds. Also keeps CachingProvider out of the section-manifest path.
  readonly cacheable = false;

  #voices: TTSVoice[] | null = null;
  #loading: Promise<TTSVoice[]> | null = null;

  // In-flight synthesis dedup, keyed by the exact spoken request. Playback
  // and the preload pass routinely reach the SAME sentence around the same
  // time (the paragraph being played vs the paragraph being warmed); without
  // this the engine synthesizes it twice and the lookahead contends with
  // playback for sessions instead of feeding it. One run serves every waiter;
  // an aborted waiter stops waiting WITHOUT cancelling the shared run unless
  // it originated it.
  #inflight = new Map<string, InflightRun>();

  // Discover engines and their voices once, lazily: BufferedTTSClient.init()
  // calls getAllVoices() before init(), so the list must be fetchable from
  // either entry point without double-loading.
  async #loadVoices(): Promise<TTSVoice[]> {
    if (this.#voices) return this.#voices;
    this.#loading ??= this.#discover();
    try {
      return await this.#loading;
    } finally {
      this.#loading = null;
    }
  }

  async #discover(): Promise<TTSVoice[]> {
    try {
      const response = await invoke<{ engines: MarmaladeEngineInfo[] }>(
        'plugin:native-tts|marmalade_list_engines',
      );
      const engines = response.engines ?? [];
      if (!engines.length) return [];
      // One engine per language code: list its voices with that language tag.
      const seen = new Set<string>();
      const voices: TTSVoice[] = [];
      for (const engine of engines) {
        if (seen.has(engine.languageCode)) continue;
        seen.add(engine.languageCode);
        const lang = LANG_TAGS[engine.languageCode] ?? engine.languageTag;
        let listed: { id: string; name: string; lang: string; gender?: 'male' | 'female' }[] = [];
        try {
          const result = await invoke<MarmaladeVoicesResponse>(
            'plugin:native-tts|marmalade_list_voices',
            {
              payload: { language: engine.languageCode },
            },
          );
          listed = result.voices ?? [];
        } catch {
          // Engine present but unreadable (corrupt bundle): keep probing others.
          continue;
        }
        for (const voice of listed) {
          voices.push({
            id: voice.id,
            name: voice.name,
            lang,
            ...(voice.gender ? { gender: voice.gender } : {}),
          });
        }
      }
      this.#voices = voices;
      return voices;
    } catch {
      return [];
    }
  }

  async init(): Promise<boolean> {
    return (await this.#loadVoices()).length > 0;
  }

  async getAllVoices(): Promise<TTSVoice[]> {
    return this.#loadVoices();
  }

  async synthesize(
    req: SpeechSynthesisRequest,
    signal: AbortSignal,
    options?: PrefetchOptions,
  ): Promise<SpeechSynthesisResult> {
    const lang = req.lang.split('-')[0]!;
    // Same spoken-text preparation every synthetic engine gets (number
    // formatting etc.), then the engine does its own preprocessing on top.
    const text = getSpokenText(req.text, lang)?.text ?? req.text;
    if (!text.trim()) return { audio: new ArrayBuffer(0), boundaries: [] };

    // One run per spoken request, shared by every caller: playback and the
    // preload pass reach the same sentence around the same time, and without
    // this the engine would synthesize it twice — doubling load exactly when
    // the lookahead needs capacity most. The ORIGINATOR streams (its
    // onChunk sees every piece live); joiners receive the same pieces as
    // they land and wait for the run to end. An aborted JOINER stops waiting
    // without cancelling the shared run; only the originator's abort cancels
    // the engine stream, and only that one stream.
    const key = inflightKey(req);
    let run = this.#inflight.get(key);
    if (!run) {
      run = {
        key,
        pieces: [],
        sampleRate: 24_000,
        waiters: [],
        streamId: null,
        originSignal: signal,
        settled: false,
      };
      this.#inflight.set(key, run);
      // The caller's onChunk takes (req, chunk); forward it bound to this run.
      const notify = options?.onChunk;
      void this.#startRun(run, text, lang, req.voice, signal, (chunk) => {
        notify?.(req, chunk);
      });
    }

    // This call's waiter entry; resolved once per run end. Its reject is what
    // an abort uses to stop waiting without touching the shared run.
    let rejectWaiter: (err: Error) => void = () => {};
    const done = new Promise<void>((resolve, reject) => {
      rejectWaiter = reject;
      run!.waiters.push({ resolve, reject });
    });
    const waiter = run.waiters[run.waiters.length - 1]!;
    // Abort semantics differ by role:
    //  - the originator: cancel ITS stream (only its id), leaving every other
    //    run untouched — a paragraph handover must not kill the preload that
    //    warmed the next one;
    //  - a joiner: stop waiting; the originator keeps the audio because
    //    somebody else may still play it.
    const isOrigin = run.originSignal === signal;
    const onAbort = () => {
      const index = run!.waiters.indexOf(waiter);
      if (index >= 0) run!.waiters.splice(index, 1);
      rejectWaiter(new DOMException('Aborted', 'AbortError'));
      // No cancelamos el stream individual aquí: el abort del signal puede
      // venir de un cambio de párrafo (handover), no de una parada real del
      // usuario. Solo `marmalade_cancel` (stop/shutdown global) detiene todo.
    };
    if (signal.aborted) {
      onAbort();
    } else {
      signal.addEventListener('abort', onAbort, { once: true });
    }
    try {
      await done;
      if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
      // The engine may have failed before any chunk arrived (oversized chunk,
      // cancellation, engine error). With no pieces there is nothing to play,
      // but returning silence keeps the session alive instead of aborting it.
      if (run.pieces.length === 0) {
        console.warn('[marmalade] synthesize NO PIECES streamId=', run.streamId, 'sampleRate=', run.sampleRate);
        const silence = new Uint8Array(run.sampleRate / 2);
        return {
          audio: pcmToWav(silence, run.sampleRate),
          boundaries: [],
        };
      }
      // The WAV is assembled from the pieces this run collected; each caller
      // gets its OWN copy (decodeAudioData detaches its input).
      let total = 0;
      for (const piece of run.pieces) total += piece.byteLength;
      const audio = new Uint8Array(total);
      let offset = 0;
      for (const piece of run.pieces) {
        audio.set(piece, offset);
        offset += piece.byteLength;
      }
      const wav = pcmToWav(audio, run.sampleRate);
      console.warn('[marmalade] synthesize result streamId=', run.streamId, 'wavBytes=', wav.byteLength, 'sampleRate=', run.sampleRate, 'pieces=', run.pieces.length);
      return {
        audio: wav,
        // The engine reports no word timings; empty degrades highlighting to
        // the sentence level, which BufferedTTSClient supports.
        boundaries: [],
      };
    } finally {
      signal.removeEventListener('abort', onAbort);
    }
  }

  // Start one shared engine run for `run`: stream the command, accumulate
  // every piece into the run (notifying the originator's callback as they
  // land), and settle all waiters at the end. A failed start rejects every
  // waiter; nothing is left in the map afterwards.
  async #startRun(
    run: InflightRun,
    text: string,
    lang: string,
    voice: string,
    signal: AbortSignal,
    onChunk: (chunk: Uint8Array) => void,
  ): Promise<void> {
    let nextIndex = 0;
    let channelDone: (() => void) | null = null;
    const ended = new Promise<void>((resolve) => {
      channelDone = resolve;
    });
    const channel = new Channel<MarmaladeStreamEvent>((event) => {
      // Tolerate Rust's enum tag casing: the backend serializes with
      // `tag = "type"` without forcing lowercase, so variants arrive as
      // "Chunk"/"Done"/"Failed" (capitalized) while we compare lowercase.
      const rawType = String((event as any)?.type ?? '');
      const type = rawType.toLowerCase() as 'chunk' | 'done' | 'failed';
      const { index, sampleRate, pcm, message } = eventData(event);
      if (type === 'chunk') {
        const pcmLen = Array.isArray(pcm) ? pcm.length : (pcm as any)?.byteLength ?? 0;
        console.warn('[marmalade] channel chunk: index=', index, 'pcmLen=', pcmLen);
      } else {
        console.warn('[marmalade] channel event type=', type, 'message=', message);
      }
      if (type === 'chunk') {
        // Order check: the channel itself preserves order, but an out-of-
        // order or repeated index would mean duplicated/lost audio, so skip
        // the piece rather than play corrupted speech.
        if (index !== nextIndex) {
          console.warn(`[marmalade] chunk ${index} out of order (expected ${nextIndex})`);
          return;
        }
        nextIndex += 1;
        // Never overwrite the 24 kHz default with undefined: a missing
        // sampleRate field would otherwise poison the WAV header and make
        // every later decodeAudioData fail.
        if (typeof sampleRate === 'number' && sampleRate > 0) {
          run.sampleRate = sampleRate;
        }
        const bytes = new Uint8Array(pcm as number[]);
        run.pieces.push(bytes);
        // The originator sees every piece as it lands, in arrival order;
        // joiners receive the same pieces through their own result once the
        // run ends (they have no live callback of their own).
        onChunk?.(bytes);
      } else if (type === 'failed') {
        // The engine may reject an individual oversized chunk while the rest
        // of the run is still usable. Settle with whatever pieces arrived so
        // far instead of failing the whole run — the consumer decides whether
        // to play the partial audio.
        console.warn(`[marmalade] stream failed: ${message as string} (index=${index}, pcmBytes=${pcm.byteLength})`);
        channelDone?.();
      } else {
        // done: cancelled runs still settle with whatever arrived (the
        // consumer decides whether to play it); a clean end settles fully.
        channelDone?.();
      }
    });
    const started = invoke<{ started: boolean; streamId: number }>(
      'plugin:native-tts|marmalade_speak_stream',
      {
        payload: { text, language: lang, voice },
        onChunk: channel,
      },
    );
    started.then((response) => {
      run.streamId = response.streamId;
      console.warn('[marmalade] stream started streamId=', response.streamId, 'signalAborted=', signal.aborted);
      // No cancelamos el stream individual aquí: el abort del signal puede
      // venir de un cambio de párrafo (handover), no de una parada real del
      // usuario. El stream sigue generando audio hasta su `done` natural.
      // Solo `marmalade_cancel` (stop/shutdown global) detiene todo.
    });
    try {
      await started;
      await ended;
      console.warn('[marmalade] stream ended streamId=', run.streamId, 'pieces=', run.pieces.length, 'sampleRate=', run.sampleRate);
    } catch (err) {
      console.warn('[marmalade] stream error streamId=', run.streamId, 'err=', String(err));
      this.#settleRun(run, err instanceof Error ? err : new Error(String(err)));
      return;
    }
    this.#settleRun(run, null);
  }

  // End one run: drop it from the map and settle every waiter. `error` set:
  // every waiter rejects (a retry will start fresh); null: every waiter
  // resolves with whatever pieces arrived (cancelled runs included — the
  // consumer decides whether to play them).
  #settleRun(run: InflightRun, error: Error | null): void {
    if (run.settled) return;
    run.settled = true;
    if (this.#inflight.get(run.key) === run) this.#inflight.delete(run.key);
    for (const waiter of run.waiters.splice(0)) {
      if (error) waiter.reject(error);
      else waiter.resolve();
    }
  }

  // The featured voice first: engine order already puts it first, so accept.
  pickDefaultVoice(voices: TTSVoice[]): string | undefined {
    return voices[0]?.id;
  }

  shutdown(): Promise<void> {
    return invoke('plugin:native-tts|marmalade_cancel').then(
      () => {},
      () => {},
    );
  }
}
