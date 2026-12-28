//! Windows-only Tauri commands for Marmalade TTS (local ONNX speech synthesis).
//! These expose the engine registry to the frontend via IPC.

use std::thread;

use tauri::command;

use super::models::*;
use super::{pocket, registry};
use crate::Result;

/// List installed Marmalade engines (language bundles on disk).
#[command]
pub(crate) async fn marmalade_list_engines() -> Result<MarmaladeEnginesResponse> {
    let mut reg = registry().lock().map_err(|e| crate::Error::NativeTTSError(e.to_string()))?;
    reg.refresh();
    Ok(MarmaladeEnginesResponse {
        engines: reg
            .list()
            .iter()
            .map(|e| MarmaladeEngineInfo {
                engine_id: e.engine_id.clone(),
                language_code: e.language_code.clone(),
                language_tag: e.language_tag.clone(),
                display_name: e.display_name.clone(),
            })
            .collect(),
    })
}

/// List voices available for a language (loads the engine if needed).
#[command]
pub(crate) async fn marmalade_list_voices(
    payload: MarmaladeVoicesRequest,
) -> Result<MarmaladeVoicesResponse> {
    let mut reg = registry().lock().map_err(|e| crate::Error::NativeTTSError(e.to_string()))?;
    reg.refresh();
    let voices = reg.voices_for(&payload.language);
    Ok(MarmaladeVoicesResponse {
        voices: voices
            .into_iter()
            .map(|(voice, _lang)| MarmaladeVoiceInfo {
                id: voice.key.to_string(),
                name: voice.display_name.to_string(),
                lang: payload.language.clone(),
                gender: voice.gender.map(str::to_string),
            })
            .collect(),
    })
}

/// Synthesize text with a Marmalade voice. Returns PCM16 samples at 24 kHz.
#[command]
pub(crate) async fn marmalade_speak(
    payload: MarmaladeSpeakRequest,
) -> Result<MarmaladeSpeakResponse> {
    // Resolve the engine under the registry mutex only; the synthesis itself
    // runs WITHOUT it, so a blocking preload never head-of-line-blocks the
    // discovery, voice listing or cancellation of the audio playing now.
    let (text, voice_key) = {
        let mut reg = registry().lock().map_err(|e| crate::Error::NativeTTSError(e.to_string()))?;
        reg.refresh();
        // Ensure the engine for the requested language is loaded.
        let language = payload.language.trim();
        if language.is_empty() {
            return Err(crate::Error::NativeTTSError("language is required".into()));
        }
        let voices = reg.voices_for(language);
        if voices.is_empty() {
            return Err(crate::Error::NativeTTSError(format!(
                "no Marmalade engine installed for language '{language}'"
            )));
        }
        // Use the requested voice or the first available.
        let voice_key = if payload.voice.is_empty() {
            voices[0].0.key.to_string()
        } else {
            payload.voice.clone()
        };
        (payload.text.clone(), voice_key)
    };
    // Synthesize. The progress callback is a no-op here; the frontend gets
    // the full result at once.
    let chunks = {
        let reg = registry().lock().map_err(|e| crate::Error::NativeTTSError(e.to_string()))?;
        reg.synthesize(&text, &voice_key, & |_| {})
            .map_err(crate::Error::NativeTTSError)?
    };
    // Concatenate all chunks into one PCM16 buffer. The sample rate comes
    // from the chunks themselves (the bundle's configured rate).
    let total_samples: usize = chunks.iter().map(|c| c.pcm.len()).sum();
    let mut pcm = Vec::with_capacity(total_samples * 2);
    let sample_rate = chunks.first().map(|c| c.sample_rate).unwrap_or(24_000);
    for chunk in chunks {
        for sample in chunk.pcm {
            pcm.extend_from_slice(&sample.to_le_bytes());
        }
    }
    Ok(MarmaladeSpeakResponse { pcm, sample_rate })
}

/// One streaming event delivered over the channel: either a finished
/// mini-chunk's PCM16 bytes (little-endian mono at `sampleRate`) or the end
/// of the run. `index` orders chunks within the request so the frontend can
/// verify order even if delivery ever reordered (it does not, but the check
/// is free and makes duplicates/losses loud instead of subtle).
#[derive(Clone, serde::Serialize)]
#[serde(rename_all = "camelCase", tag = "type", content = "data")]
pub enum StreamMessage {
    Chunk {
        index: usize,
        #[serde(rename = "sampleRate")]
        sample_rate: u32,
        /// Raw little-endian PCM16 bytes — never a JSON number array.
        pcm: Vec<u8>,
    },
    Done {
        /// Total audio delivered, in playable seconds.
        #[serde(rename = "totalSeconds")]
        total_seconds: f64,
        cancelled: bool,
    },
    Failed {
        message: String,
    },
}

/// Response for `marmalade_speak_stream`: the run has started; its chunks
/// and ending arrive over the channel. `streamId` identifies THIS run for
/// `marmalade_cancel_stream`, so an aborted paragraph cancels its own audio
/// and never another's.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarmaladeSpeakStreamResponse {
    pub started: bool,
    pub stream_id: u64,
}

/// Next streaming run id. Monotonic for the process lifetime, so an old id
/// can never name a new run.
static NEXT_STREAM_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Synthesize text with a Marmalade voice, streaming each ready mini-chunk
/// to the frontend through `on_chunk` the moment it completes instead of
/// returning only after the whole text. This is what lets the producer run
/// ahead of the consumer: playback starts on the first chunk while generation
/// continues, so no paragraph boundary waits on a full-text round trip.
///
/// The command resolves as soon as the stream is STARTED (the engine worker
/// takes it from there); every chunk and the final outcome travel over the
/// channel. Cancellation is per-run: `marmalade_cancel_stream` stops exactly
/// this stream at its next checkpoint, leaving other runs (a preload warming
/// the next paragraph) untouched.
#[command]
pub(crate) async fn marmalade_speak_stream(
    payload: MarmaladeSpeakRequest,
    on_chunk: tauri::ipc::Channel<StreamMessage>,
) -> Result<MarmaladeSpeakStreamResponse> {
    // Resolve the voice without holding the registry mutex during synthesis:
    // the lock is taken only for discovery/loading here, then released so a
    // cancel or a voice listing never queues behind a long run.
    let (text, voice_key) = {
        let mut reg = registry().lock().map_err(|e| crate::Error::NativeTTSError(e.to_string()))?;
        reg.refresh();
        let language = payload.language.trim();
        if language.is_empty() {
            return Err(crate::Error::NativeTTSError("language is required".into()));
        }
        let voices = reg.voices_for(language);
        if voices.is_empty() {
            return Err(crate::Error::NativeTTSError(format!(
                "no Marmalade engine installed for language '{language}'"
            )));
        }
        let voice_key = if payload.voice.is_empty() {
            voices[0].0.key.to_string()
        } else {
            payload.voice.clone()
        };
        (payload.text.clone(), voice_key)
    };

    // Start the producer. It owns everything it needs (bundle facts, token-
    // izer, voice embedding, per-run RNG) and reaches the sessions through
    // their mutexes, so a preload can overlap playback without two runs ever
    // driving one session. The registry mutex is taken only to resolve the
    // engine — never held during synthesis — and the run's own cancel token
    // is tracked under a fresh id so superseded runs stop individually.
    let stream_id = NEXT_STREAM_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let stream = {
        let reg = registry().lock().map_err(|e| crate::Error::NativeTTSError(e.to_string()))?;
        let stream = reg
            .synthesize_stream(&text, &voice_key)
            .map_err(crate::Error::NativeTTSError)?;
        super::register_stream(stream_id, stream.cancel_token());
        stream
    };

    // Pump the engine's events onto the IPC channel from this thread. The
    // engine worker keeps generating while the pump forwards; neither waits
    // for the other beyond the channel's own backpressure. When the frontend
    // goes away (closed window, aborted request) the send fails and THIS run
    // is cancelled by its own token — never another run's.
    thread::Builder::new()
        .name("marmalade-stream".into())
        .spawn(move || {
            loop {
                match stream.recv() {
                    Some(pocket::SynthEvent::Chunk { index, pcm, sample_rate }) => {
                        // Little-endian PCM16 bytes, the same wire shape the
                        // blocking response used — just chunked.
                        let mut bytes = Vec::with_capacity(pcm.len() * 2);
                        for sample in &pcm {
                            bytes.extend_from_slice(&sample.to_le_bytes());
                        }
                        if on_chunk
                            .send(StreamMessage::Chunk {
                                index,
                                sample_rate,
                                pcm: bytes,
                            })
                            .is_err()
                        {
                            stream.cancel();
                            break;
                        }
                    }
                    Some(pocket::SynthEvent::Done {
                        outcome,
                        total_seconds,
                    }) => {
                        let _ = on_chunk.send(StreamMessage::Done {
                            total_seconds,
                            cancelled: matches!(outcome, pocket::StreamOutcome::Cancelled),
                        });
                        break;
                    }
                    Some(pocket::SynthEvent::Failed { message }) => {
                        let _ = on_chunk.send(StreamMessage::Failed { message });
                        break;
                    }
                    None => break,
                }
            }
        })
        .map_err(|e| crate::Error::NativeTTSError(format!("stream pump: {e}")))?;

    Ok(MarmaladeSpeakStreamResponse {
        started: true,
        stream_id,
    })
}

/// Cancel ONE streaming run by its id: the paragraph or preload that owns it
/// stops at its next checkpoint (between AR frames / chunks), and every other
/// run keeps generating. This is what a paragraph handover must use — the old
/// global cancel killed the audio being played AND the preload warming the
/// next paragraph, which is exactly the boundary silence this pipeline exists
/// to remove. Unknown or already-finished ids are no-ops.
#[command]
pub(crate) async fn marmalade_cancel_stream(stream_id: u64) -> Result<()> {
    super::cancel_stream(stream_id)
}

/// Cancel any in-flight Marmalade synthesis: every live streaming run stops
/// at its next checkpoint (between AR frames / chunks), and the engine's
/// global stop flag is set so nothing started afterwards survives an engine
/// swap. No lock held by synthesis is taken, so cancelling stays immediate —
/// it never waits for a running run to finish. Reserved for stop/shutdown/
/// engine-swap; a single aborted request uses `marmalade_cancel_stream`.
#[command]
pub(crate) async fn marmalade_cancel() -> Result<()> {
    super::cancel_all_runs();
    let slot = super::cancel_slot();
    let guard = slot.lock().ok();
    if let Some(handle) = guard.as_ref().and_then(|slot| slot.as_ref()) {
        handle.store(true, std::sync::atomic::Ordering::Relaxed);
    } else {
        // No engine loaded yet (or already released): nothing can be running.
        let reg = registry().lock().map_err(|e| crate::Error::NativeTTSError(e.to_string()))?;
        reg.cancel();
    }
    Ok(())
}