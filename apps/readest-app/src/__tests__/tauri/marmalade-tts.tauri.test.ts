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
});
