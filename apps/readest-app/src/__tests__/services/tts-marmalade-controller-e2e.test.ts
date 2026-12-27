// @vitest-environment happy-dom
import { beforeEach, describe, expect, test, vi } from 'vitest';
import { appendFileSync, writeFileSync } from 'node:fs';

import { FakeAudioContext } from './tts-fake-audio';

// The REAL controller + buffered client with the REAL Marmalade provider, the
// engine side faked to push mini-chunks over the IPC channel. This reproduces
// the field failure "las voces ya no se escuchan": the warm-up that used to be
// awaited before playback now runs BESIDE it (streaming engines), and if any
// step of that overlap loses the shared engine run, nothing is ever heard.

const LOG =
  'C:/Users/mrkeg/AppData/Local/Temp/ori/ses_42c6kddf/thr_sfzqex4b/scratchpad/controller-test.log';
writeFileSync(LOG, '');
const log = (line: string) => appendFileSync(LOG, line + '\n');

vi.mock('@tauri-apps/api/core', () => {
  // Mirrors @tauri-apps/api/core's Channel: the handler arrives in the
  // CONSTRUCTOR (what the provider passes), messages arrive through send().
  // The real one serializes by index; this fake delivers in call order, which
  // is what the engine's pump guarantees anyway.
  class FakeChannel<T> {
    #handler: ((message: T) => void) | null;
    constructor(handler?: (message: T) => void) {
      this.#handler = handler ?? null;
    }
    send(message: T) {
      this.#handler?.(message);
    }
  }
  const streams: {
    id: number;
    text: string;
    voice: string;
    language: string;
    channel: FakeChannel<unknown>;
    cancelled: boolean;
  }[] = [];
  return {
    Channel: FakeChannel,
    __streams: streams,
    invoke: vi.fn(async (command: string, args?: Record<string, unknown>) => {
      if (command === 'plugin:native-tts|marmalade_list_engines') {
        return {
          engines: [
            {
              engineId: 'pocket-tts-es',
              languageCode: 'es',
              languageTag: 'es-ES',
              displayName: 'Pocket ES',
            },
          ],
        };
      }
      if (command === 'plugin:native-tts|marmalade_list_voices') {
        return {
          voices: [
            { id: 'zerocool', name: 'Zerocool', lang: 'es', gender: 'male' },
            { id: 'chujus', name: 'Chujus', lang: 'es', gender: 'female' },
          ],
        };
      }
      if (command === 'plugin:native-tts|marmalade_speak_stream') {
        const payload = args!['payload'] as { text: string; language: string; voice: string };
        // The provider's channel object IS the transport: keep a reference so
        // events can be pushed into it exactly like the Rust pump does.
        const channel = args!['onChunk'] as FakeChannel<unknown>;
        const run = {
          id: streams.length + 1,
          text: payload.text,
          voice: payload.voice,
          language: payload.language,
          channel,
          cancelled: false,
        };
        streams.push(run);
        log(
          `[engine] stream ${run.id} started: voice=${run.voice} lang=${run.language} text="${run.text}"`,
        );
        return { started: true, streamId: run.id };
      }
      if (command === 'plugin:native-tts|marmalade_cancel_stream') {
        const run = streams.find((s) => s.id === args!['streamId']);
        if (run) {
          run.cancelled = true;
          log(`[engine] stream ${run.id} CANCELLED ("${run.text}")`);
        } else {
          log(`[engine] cancel_stream for unknown id ${args!['streamId']}`);
        }
        return {};
      }
      if (command === 'plugin:native-tts|marmalade_cancel') {
        log('[engine] GLOBAL cancel — every live run stops');
        for (const s of streams) s.cancelled = true;
        return {};
      }
      throw new Error(`unexpected command ${command}`);
    }),
  };
});

let parsedMarks: Array<{ name: string; text: string; language: string }> = [];
vi.mock('@/utils/ssml', () => ({
  parseSSMLMarks: vi.fn(() => ({ marks: parsedMarks })),
}));
vi.mock('@/utils/misc', () => ({
  getUserLocale: vi.fn((lang: string) => (lang === 'en' ? 'en-US' : lang)),
  getOSPlatform: vi.fn(() => 'windows'),
  stubTranslation: (key: string) => key,
}));
vi.mock('@/services/environment', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/services/environment')>()),
  isTauriAppPlatform: () => false,
}));
vi.spyOn(console, 'warn').mockImplementation(() => {});
vi.spyOn(console, 'log').mockImplementation(() => {});

const tick = () => new Promise((r) => setTimeout(r, 0));

// One engine run's PCM carries its sentence so decoded audio can be checked.
const encodeText = (text: string) => new TextEncoder().encode(text);

type StreamRun = {
  id: number;
  text: string;
  voice: string;
  language: string;
  channel: { send(message: unknown): void };
  cancelled: boolean;
};

const streamRuns = async (): Promise<StreamRun[]> => {
  const mod = (await import('@tauri-apps/api/core')) as unknown as {
    __streams: StreamRun[];
    invoke: { mock: { calls: [string, Record<string, unknown>][] } };
  };
  return mod.__streams;
};

// Deliver one run's chunks exactly as commands.rs pumps them: several
// mini-chunks a macrotask apart, then Done. Runs already delivered are left
// alone (the real engine serializes sessions anyway).
const delivered = new Set<number>();
const deliverRun = async (run: StreamRun) => {
  if (delivered.has(run.id)) return;
  delivered.add(run.id);
  const bytes = encodeText(run.text);
  const sampleRate = 24_000;
  const parts = 2;
  for (let i = 0; i < parts && !run.cancelled; i++) {
    const start = Math.floor((bytes.length * i) / parts);
    const end = Math.floor((bytes.length * (i + 1)) / parts);
    const pcm = new Uint8Array(end - start + ((end - start) % 2));
    pcm.set(bytes.subarray(start, end));
    run.channel.send({ type: 'chunk', index: i, sampleRate, pcm: Array.from(pcm) });
    await tick();
  }
  if (!run.cancelled) {
    run.channel.send({ type: 'done', totalSeconds: 1, cancelled: false });
  }
};

const MARKS_A = [
  { name: 'a0', text: 'Uno.', language: 'es' },
  { name: 'a1', text: 'Dos.', language: 'es' },
];

describe('controller drives the real provider through IPC mocks', () => {
  beforeEach(() => {
    vi.resetModules();
    localStorage.clear();
    FakeAudioContext.instances = [];
    delivered.clear();
    vi.stubGlobal('AudioContext', FakeAudioContext);
    vi.stubGlobal('requestAnimationFrame', () => 1);
    vi.stubGlobal('cancelAnimationFrame', () => {});
  });

  test('playback delivers audible audio for both paragraphs', async () => {
    const { TTSController } = await import('@/services/tts/TTSController');
    const { BufferedTTSClient } = await import('@/services/tts/BufferedTTSClient');
    const { MarmaladeSpeechProvider } = await import('@/services/tts/providers/marmalade');

    const provider = new MarmaladeSpeechProvider();
    const contents = { doc: null, index: 0, overlayer: { add: vi.fn(), remove: vi.fn() } };
    const view = {
      book: { sections: [{ createDocument: vi.fn(async () => null) }] },
      renderer: { getContents: () => [contents], primaryIndex: 0 },
      language: { isCJK: false, canonical: 'es' },
      getCFI: vi.fn((_i: number, r: Range) => r.toString()),
      resolveCFI: vi.fn(() => ({ anchor: () => null })),
      tts: null,
    } as never;
    const controller = new TTSController(null, view);
    const client = new BufferedTTSClient(provider, controller);
    await client.init();
    controller.ttsClient = client;
    controller.ttsLang = 'es';
    log(`client streaming-capable: ${client.isStreamingProvider()}`);

    // A document whose SSML parses to MARKS_A then forward() yields MARKS_B.
    let call = 0;
    parsedMarks = MARKS_A;
    const ssmlFor = vi.fn(async (_ssml: string) => {
      call += 1;
      log(`[ssml] request #${call}`);
      return call === 1 ? '<ssml><s id="a0">Uno.</s><s id="a1">Dos.</s></ssml>' : '';
    });
    controller.preprocessCallback = ssmlFor as unknown as (ssml: string) => Promise<string>;
    // Marks come from parseSSMLMarks mock, which returns current parsedMarks.

    const codes: string[] = [];
    const events: string[] = [];
    const speakPromise = (async () => {
      for await (const e of await client.speak('<ssml/>', new AbortController().signal)) {
        codes.push(e.code);
        events.push(
          `${e.code}${(e as { message?: string }).message ? `:${(e as { message?: string }).message}` : ''}`,
        );
      }
    })();

    const ctxOf = () => FakeAudioContext.instances.at(-1);
    for (let i = 0; i < 600; i++) {
      await tick();
      if (i % 50 === 0) {
        const ctx = ctxOf();
        log(
          `tick ${i} codes=${JSON.stringify(codes)} sources=${ctx?.sources.length ?? 0} ` +
            `runs=${(await streamRuns()).map((r) => `${r.id}:${r.text}${r.cancelled ? '(x)' : ''}`).join(',')}`,
        );
      }
      for (const run of await streamRuns()) await deliverRun(run);
      const ctx = ctxOf();
      if (ctx) {
        const pending = ctx.sources.filter((s) => !s.endedFired && !s.stopped);
        await ctx.advanceTo(Math.max(ctx.currentTime, ...pending.map((s) => s.endTime)) + 5);
      }
      if (codes.includes('end')) break;
    }
    await speakPromise.catch((e) => log(`speak threw: ${String(e)}`));
    log(`final codes=${JSON.stringify(codes)} events=${JSON.stringify(events)}`);
    expect(codes, `no audio at all: ${JSON.stringify(events)}`).toContain('end');
  }, 60_000);

  // The field failure "las voces ya no se escuchan": a paragraph handover
  // aborts the previous utterance's signal while a SHARED engine run (warm-up
  // + playback deduped onto one run) is in flight. The abort must not kill
  // the run the next session joined — or everything goes silent.
  test('a handover keeps the shared run audible for the next paragraph', async () => {
    const { BufferedTTSClient } = await import('@/services/tts/BufferedTTSClient');
    const { MarmaladeSpeechProvider } = await import('@/services/tts/providers/marmalade');

    const provider = new MarmaladeSpeechProvider();
    const controller = {
      dispatchSpeakMark: vi.fn(),
      prepareSpeakWords: vi.fn(),
      dispatchSpeakWord: vi.fn(),
    } as never;
    const client = new BufferedTTSClient(provider, controller);
    await client.init();

    // Session A: starts, gets its first mark underway, then is stopped for a
    // handover exactly while sentence two's run is live.
    parsedMarks = MARKS_A;
    const acA = new AbortController();
    const codesA: string[] = [];
    const doneA = (async () => {
      for await (const e of await client.speak('<ssml/>', acA.signal)) codesA.push(e.code);
    })();
    for (let i = 0; i < 120 && !codesA.includes('end'); i++) {
      await tick();
      for (const run of await streamRuns()) await deliverRun(run);
      const ctx = FakeAudioContext.instances.at(-1);
      if (ctx) {
        const pending = ctx.sources.filter((s) => !s.endedFired && !s.stopped);
        await ctx.advanceTo(Math.max(ctx.currentTime, ...pending.map((s) => s.endTime)) + 5);
      }
    }
    acA.abort();
    await client.stop(true).catch(() => {});
    await doneA.catch(() => {});
    log(`session A codes=${JSON.stringify(codesA)}`);

    // Session B (the handover): same sentences again. Every one of them must
    // still arrive as playable audio — the abort above cannot have poisoned
    // anything the new session asks for.
    const acB = new AbortController();
    const codesB: string[] = [];
    const doneB = (async () => {
      for await (const e of await client.speak('<ssml/>', acB.signal)) codesB.push(e.code);
    })();
    for (let i = 0; i < 400 && !codesB.includes('end'); i++) {
      await tick();
      for (const run of await streamRuns()) await deliverRun(run);
      const ctx = FakeAudioContext.instances.at(-1);
      if (ctx) {
        const pending = ctx.sources.filter((s) => !s.endedFired && !s.stopped);
        await ctx.advanceTo(Math.max(ctx.currentTime, ...pending.map((s) => s.endTime)) + 5);
      }
    }
    await doneB.catch((e) => log(`session B threw: ${String(e)}`));
    log(`session B codes=${JSON.stringify(codesB)}`);
    expect(codesB, 'handover left the next session silent').toContain('end');
    expect(codesB.filter((c) => c === 'boundary').length).toBeGreaterThanOrEqual(2);
  }, 60_000);

  // The other abort shape: TWO callers share ONE engine run (warm-up +
  // playback deduped onto it), and one of them is aborted mid-run — the
  // preload withdrawal, or a joiner stopping. The run must survive for the
  // caller still listening, and the aborted caller must not take the shared
  // audio down with it. This is the exact interaction the field failure
  // ("las voces ya no se escuchan") would come from if dedup's abort
  // semantics were wrong.
  test('an aborted sharer leaves the other caller its audio', async () => {
    const { MarmaladeSpeechProvider } = await import('@/services/tts/providers/marmalade');
    const provider = new MarmaladeSpeechProvider();

    const req = { lang: 'es', voice: 'chujus', pitch: 1, text: 'Uno.' };
    const acOrigin = new AbortController();
    const acJoiner = new AbortController();
    // Originator starts the run; joiner waits on the SAME request.
    const originPromise = provider.synthesize(req, acOrigin.signal, {
      onChunk: () => {},
    });
    await tick();
    const joinerPromise = provider.synthesize(req, acJoiner.signal);

    // Deliver the run's chunks while both are waiting.
    for (const run of await streamRuns()) await deliverRun(run);

    // Now abort ONLY the joiner: it stops waiting, the run lives on.
    acJoiner.abort();
    let joinerRejected = false;
    await joinerPromise.catch(() => {
      joinerRejected = true;
    });
    log(`joiner rejected after abort: ${joinerRejected}`);
    expect(joinerRejected, 'aborted joiner did not stop waiting').toBe(true);

    // The originator must still get every piece.
    for (const run of await streamRuns()) {
      if (!run.cancelled && !delivered.has(run.id)) await deliverRun(run);
    }
    const result = await originPromise;
    log(`origin got ${result.audio.byteLength} bytes`);
    expect(result.audio.byteLength).toBeGreaterThan(44);

    // And a THIRD caller for the same text synthesizes fresh: the finished
    // run left no stale entry behind. (#settleRun drops the map entry when
    // the run settles, so by the time the originator resolved there is
    // nothing to share — a new invoke proves it.)
    const runsBefore = (await streamRuns()).length;
    const acThird = new AbortController();
    const thirdPromise = provider.synthesize(req, acThird.signal);
    await tick();
    const runsNow = (await streamRuns()).length;
    log(`runs after third call=${runsNow}`);
    expect(runsNow, 'third caller did not start its own run').toBe(runsBefore + 1);
    for (const run of await streamRuns()) await deliverRun(run);
    const third = await thirdPromise;
    expect(third.audio.byteLength).toBeGreaterThan(44);
  }, 30_000);
});
