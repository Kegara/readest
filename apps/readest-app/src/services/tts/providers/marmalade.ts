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

interface MarmaladeSpeakResponse {
  // Little-endian PCM16 samples.
  pcm: number[];
  sampleRate: number;
}

// One event of a streaming synthesis run, as the Rust command sends them.
type MarmaladeStreamEvent =
  | { type: 'chunk'; index: number; sampleRate: number; pcm: number[] }
  | { type: 'done'; totalSeconds: number; cancelled: boolean }
  | { type: 'failed'; message: string };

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
    // This call's own stream id, filled in once the streaming command starts
    // the run. The abort handler cancels ONLY this run: a paragraph handover
    // aborts the previous utterance's signal while the next paragraph's
    // lookahead/preload streams are already live — a global cancel there
    // would kill exactly the audio the boundary exists to keep warm.
    let streamId: number | null = null;
    const onAbort = () => {
      if (streamId !== null) {
        void invoke('plugin:native-tts|marmalade_cancel_stream', { streamId }).catch(() => {});
      } else {
        // Nothing started yet (or the blocking path): no per-run target
        // exists, so fall back to the global cancel.
        void invoke('plugin:native-tts|marmalade_cancel').catch(() => {});
      }
    };
    signal.addEventListener('abort', onAbort, { once: true });
    try {
      // Streaming path when the caller asked for partial audio: the engine
      // pushes each finished mini-chunk over a channel while it keeps
      // generating, and this adapter accumulates them into one WAV while
      // forwarding the pieces as they land. Without `onChunk` the blocking
      // command is used, exactly as before.
      if (options?.onChunk) {
        return await this.#synthesizeStreaming(text, lang, req.voice, options, signal, (id) => {
          streamId = id;
        });
      }
      const result = await invoke<MarmaladeSpeakResponse>('plugin:native-tts|marmalade_speak', {
        payload: { text, language: lang, voice: req.voice },
      });
      if (signal.aborted) throw new Error('aborted');
      const pcm = new Uint8Array(result.pcm);
      return {
        audio: pcmToWav(pcm, result.sampleRate),
        // The engine reports no word timings; empty degrades highlighting to
        // the sentence level, which BufferedTTSClient supports.
        boundaries: [],
      };
    } finally {
      signal.removeEventListener('abort', onAbort);
    }
  }

  // Consume the streaming command: collect chunks in arrival order, hand each
  // partial piece to `options.onChunk` as it lands, and resolve with the WAV
  // of everything received. Chunks carry their index so a duplicate or a gap
  // is detected instead of silently corrupting the audio; the run ends with
  // `done` (total seconds measured by the engine) or `failed`. `onStreamId`
  // receives the run's id as soon as the command resolves, so an abort can
  // cancel THIS stream and no other.
  async #synthesizeStreaming(
    text: string,
    lang: string,
    voice: string,
    options: PrefetchOptions,
    signal: AbortSignal,
    onStreamId: (id: number) => void,
  ): Promise<SpeechSynthesisResult> {
    const pieces: Uint8Array[] = [];
    let sampleRate = 24_000;
    let nextIndex = 0;
    let settle: { resolve: () => void; reject: (err: Error) => void } | null = null;
    const promise = new Promise<void>((resolve, reject) => {
      settle = { resolve, reject };
    });
    const channel = new Channel<MarmaladeStreamEvent>((event) => {
      if (event.type === 'chunk') {
        // Order check: the channel itself preserves order, but an out-of-
        // order or repeated index would mean duplicated/lost audio, so skip
        // the piece rather than play corrupted speech.
        if (event.index !== nextIndex) {
          console.warn(`[marmalade] chunk ${event.index} out of order (expected ${nextIndex})`);
          return;
        }
        nextIndex += 1;
        sampleRate = event.sampleRate;
        const bytes = new Uint8Array(event.pcm);
        pieces.push(bytes);
        options.onChunk?.({ lang, text, voice, pitch: 1 }, bytes);
      } else if (event.type === 'failed') {
        settle?.reject(new Error(event.message));
      } else {
        // done: cancelled runs still resolve with whatever arrived (the
        // consumer decides whether to play it); a clean end resolves fully.
        settle?.resolve();
      }
    });
    const started = invoke<{ started: boolean; streamId: number }>(
      'plugin:native-tts|marmalade_speak_stream',
      {
        payload: { text, language: lang, voice },
        onChunk: channel,
      },
    );
    started.then((response) => onStreamId(response.streamId)).catch(() => {});
    void started.catch((err) =>
      settle?.reject(err instanceof Error ? err : new Error(String(err))),
    );
    await promise;
    if (signal.aborted) throw new Error('aborted');
    let total = 0;
    for (const piece of pieces) total += piece.byteLength;
    const audio = new Uint8Array(total);
    let offset = 0;
    for (const piece of pieces) {
      audio.set(piece, offset);
      offset += piece.byteLength;
    }
    return { audio: pcmToWav(audio, sampleRate), boundaries: [] };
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
