//! Windows-only Tauri commands for Marmalade TTS (local ONNX speech synthesis).
//! These expose the engine registry to the frontend via IPC.

use tauri::command;

use super::models::*;
use super::registry;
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
    // Synthesize. The progress callback is a no-op here; the frontend gets
    // the full result at once.
    let chunks = reg
        .synthesize(&payload.text, &voice_key, & |_| {})
        .map_err(crate::Error::NativeTTSError)?;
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

/// Cancel any in-flight Marmalade synthesis. Takes only the published
/// cancellation flag, never the registry mutex: a running synthesis holds
/// that mutex for its whole duration, so cancelling must not wait on it.
#[command]
pub(crate) async fn marmalade_cancel() -> Result<()> {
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
