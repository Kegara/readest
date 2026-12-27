//! Windows-only Marmalade TTS request/response models for Tauri IPC.

use serde::{Deserialize, Serialize};

/// One installed Marmalade engine bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarmaladeEngineInfo {
    pub engine_id: String,
    pub language_code: String,
    pub language_tag: String,
    pub display_name: String,
}

/// Response for `marmalade_list_engines`.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarmaladeEnginesResponse {
    pub engines: Vec<MarmaladeEngineInfo>,
}

/// Request for `marmalade_list_voices`.
#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MarmaladeVoicesRequest {
    pub language: String,
}

/// One voice an engine offers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarmaladeVoiceInfo {
    pub id: String,
    pub name: String,
    pub lang: String,
    /// "male" / "female" when the catalog says; absent otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gender: Option<String>,
}

/// Response for `marmalade_list_voices`.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarmaladeVoicesResponse {
    pub voices: Vec<MarmaladeVoiceInfo>,
}

/// Request for `marmalade_speak`.
#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MarmaladeSpeakRequest {
    pub text: String,
    pub language: String,
    #[serde(default)]
    pub voice: String,
}

/// Response for `marmalade_speak`: PCM16 samples at the given rate.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarmaladeSpeakResponse {
    pub pcm: Vec<u8>,
    pub sample_rate: u32,
}
