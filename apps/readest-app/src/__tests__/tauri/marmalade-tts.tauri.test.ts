import { describe, it, expect } from 'vitest';
import { invoke } from './tauri-invoke';

/**
 * End-to-end Marmalade TTS checks inside the real Tauri WebView: engine
 * discovery, voice listing, actual Spanish synthesis over IPC, and the
 * frontend provider's WAV wrapping decoded by the platform's own WebAudio —
 * the exact path Readest's Read Aloud uses (see scripts/test-tauri.sh).
 */

interface MarmaladeEngineInfo {
  engineId: string;
  languageCode: string;
  languageTag: string;
  displayName: string;
}

interface MarmaladeVoicesResponse {
  voices: { id: string; name: string; lang: string; gender?: string }[];
}

describe('Marmalade TTS end to end', () => {
  it('discovers installed engines', async () => {
    const result = (await invoke('plugin:native-tts|marmalade_list_engines')) as {
      engines: MarmaladeEngineInfo[];
    };
    expect(Array.isArray(result.engines)).toBe(true);
    expect(result.engines.some((engine) => engine.languageCode === 'es')).toBe(true);
  });

  it('lists Spanish voices with the featured one first', async () => {
    const result = (await invoke('plugin:native-tts|marmalade_list_voices', {
      payload: { language: 'es' },
    })) as MarmaladeVoicesResponse;
    expect(result.voices.length).toBeGreaterThan(0);
    expect(result.voices[0]!.id).toBe('zerocool');
    expect(result.voices.every((voice) => voice.name.length > 0)).toBe(true);
  });

  it('synthesizes Spanish text into audible PCM', async () => {
    const provider = new (
      await import('@/services/tts/providers/marmalade')
    ).MarmaladeSpeechProvider();
    const result = await provider.synthesize(
      {
        lang: 'es',
        text: 'Hola, ¿cómo estás? Este es un prueba del motor de voz local.',
        voice: 'zerocool',
        pitch: 1,
      },
      new AbortController().signal,
    );
    // The provider wraps PCM into a RIFF/WAVE container.
    const header = new TextDecoder().decode(result.audio.slice(0, 4));
    expect(header).toBe('RIFF');
    // At least a second of audio at the bundle's configured rate.
    const dataSize = new DataView(result.audio).getUint32(40, true);
    expect(dataSize / 2).toBeGreaterThanOrEqual(24000);
    // Non-silent: RMS of the samples well above the zero floor.
    const pcm = new Int16Array(result.audio.slice(44));
    let sumSquares = 0;
    for (let i = 0; i < pcm.length; i++) {
      const v = pcm[i]! / 32768;
      sumSquares += v * v;
    }
    const rms = Math.sqrt(sumSquares / pcm.length);
    expect(rms).toBeGreaterThan(0.001);
  }, 180_000);

  it('delivers WAV the platform decodes and plays', async () => {
    const provider = new (
      await import('@/services/tts/providers/marmalade')
    ).MarmaladeSpeechProvider();
    const result = await provider.synthesize(
      { lang: 'es', text: 'Buenos días, esto suena bien.', voice: 'zerocool', pitch: 1 },
      new AbortController().signal,
    );
    // Same decode path BufferedTTSClient uses (WebAudioPlayer.decode).
    const ctx = new AudioContext();
    try {
      const buffer = await ctx.decodeAudioData(result.audio.slice(0));
      expect(buffer.numberOfChannels).toBe(1);
      expect(buffer.duration).toBeGreaterThan(0.5);
      const channel = buffer.getChannelData(0);
      let sumSquares = 0;
      for (let i = 0; i < channel.length; i++) {
        sumSquares += channel[i]! * channel[i]!;
      }
      const rms = Math.sqrt(sumSquares / channel.length);
      expect(rms).toBeGreaterThan(0.001);
    } finally {
      void ctx.close();
    }
  }, 180_000);

  it('cancels cleanly when nothing is running', async () => {
    await expect(invoke('plugin:native-tts|marmalade_cancel')).resolves.toBeUndefined();
  });

  it('streams audio chunk by chunk while synthesizing', async () => {
    // The streaming command delivers each ready mini-chunk over a channel
    // instead of one whole-text response. Two paragraphs read back to back:
    // every chunk must arrive in order, and the total must be audible.
    const { Channel } = await import('@tauri-apps/api/core');
    const synthesizeStreamed = async (
      text: string,
    ): Promise<{ totalSeconds: number; chunks: number }> => {
      const events: Array<
        | { type: 'chunk'; index: number; sampleRate: number; pcm: number[] }
        | { type: 'done'; totalSeconds: number; cancelled: boolean }
        | { type: 'failed'; message: string }
      > = [];
      const channel = new Channel<(typeof events)[number]>((event) => events.push(event));
      const started = (await invoke('plugin:native-tts|marmalade_speak_stream', {
        payload: { text, language: 'es', voice: 'zerocool' },
        onChunk: channel,
      })) as { started: boolean; streamId: number };
      expect(started.started).toBe(true);
      expect(started.streamId).toBeGreaterThan(0);
      // Wait for the run's ending; chunks arrive before it.
      const deadline = Date.now() + 170_000;
      while (!events.some((e) => e.type === 'done' || e.type === 'failed')) {
        if (Date.now() > deadline) throw new Error('stream timed out');
        await new Promise((resolve) => setTimeout(resolve, 50));
      }
      const last = events[events.length - 1]!;
      if (last.type === 'failed') throw new Error(last.message);
      let expectedIndex = 0;
      for (const event of events) {
        if (event.type !== 'chunk') continue;
        expect(event.index).toBe(expectedIndex++);
      }
      expect(last.type).toBe('done');
      const totalSeconds = last.type === 'done' ? last.totalSeconds : 0;
      return { totalSeconds, chunks: events.filter((e) => e.type === 'chunk').length };
    };

    const first = await synthesizeStreamed(
      'Hola, ¿cómo estás? Este es un prueba del motor de voz local.',
    );
    expect(first.chunks).toBeGreaterThanOrEqual(1);
    expect(first.totalSeconds).toBeGreaterThan(0.5);

    // A second paragraph while the engine is warm: same ordering contract.
    const second = await synthesizeStreamed('Buenos días, esto suena bien una y otra vez.');
    expect(second.chunks).toBeGreaterThanOrEqual(1);
    expect(second.totalSeconds).toBeGreaterThan(0.5);
  }, 360_000);

  it('cancels only the stream it names', async () => {
    // Start two concurrent runs, cancel the FIRST by its id, and verify the
    // second completes untouched: the per-stream cancel must not reach a
    // sibling stream (the handover race this fixes).
    const { Channel } = await import('@tauri-apps/api/core');
    type Event =
      | { type: 'chunk'; index: number; sampleRate: number; pcm: number[] }
      | { type: 'done'; totalSeconds: number; cancelled: boolean }
      | { type: 'failed'; message: string };
    const startRun = async (text: string): Promise<{ id: number; events: Event[] }> => {
      const events: Event[] = [];
      const channel = new Channel<Event>((event) => events.push(event));
      const response = (await invoke('plugin:native-tts|marmalade_speak_stream', {
        payload: { text, language: 'es', voice: 'zerocool' },
        onChunk: channel,
      })) as { started: boolean; streamId: number };
      return { id: response.streamId, events };
    };
    const waitForEnd = async (events: Event[]) => {
      const deadline = Date.now() + 170_000;
      while (!events.some((e) => e.type === 'done' || e.type === 'failed')) {
        if (Date.now() > deadline) throw new Error('run timed out');
        await new Promise((resolve) => setTimeout(resolve, 50));
      }
      return events[events.length - 1]!;
    };

    const doomed = await startRun(
      'Frase larga que se interrumpirá a mitad de la síntesis por completo.',
    );
    // Let it produce for a moment, then cancel exactly this run.
    await new Promise((resolve) => setTimeout(resolve, 3_000));
    const survivor = await startRun('Esta frase debe completarse aunque la otra se cancele.');
    await invoke('plugin:native-tts|marmalade_cancel_stream', { streamId: doomed.id });

    const doomedEnd = await waitForEnd(doomed.events);
    expect(doomedEnd.type).toBe('done');
    if (doomedEnd.type === 'done') expect(doomedEnd.cancelled).toBe(true);

    const survivorEnd = await waitForEnd(survivor.events);
    expect(survivorEnd.type).toBe('done');
    if (survivorEnd.type === 'done') {
      expect(survivorEnd.cancelled).toBe(false);
      expect(survivorEnd.totalSeconds).toBeGreaterThan(0.5);
    }
  }, 360_000);
});
