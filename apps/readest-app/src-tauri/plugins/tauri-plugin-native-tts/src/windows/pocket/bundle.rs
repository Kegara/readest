//! `bundle.json` parsing for a Pocket TTS install. Port of the Android app's
//! `PocketBundle.kt`: the bundle carries static metadata (sample rate, frame
//! rate, latent dim, predefined voices) AND two state manifests describing
//! the shape/dtype/fill policy of every persistent state tensor for
//! `flow_lm_main` and `mimi_decoder`. State initialization is driven off
//! these manifests rather than hardcoded shapes.

use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateDtype {
    Float32,
    Int64,
    Bool,
}

/// Fill policy from `bundle.json`. Each kind maps to a different
/// initialization at engine reset time:
///  - `Nan`: float NaN (KV caches; the model masks reads to the valid prefix).
///  - `Zeros`: numeric zero (offset trackers, conv stream buffers).
///  - `Ones`: one (the bool "first" flags in streaming convolutions).
///  - `Empty`: a literally zero-element tensor (length sentinels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateFill {
    Nan,
    Zeros,
    Ones,
    Empty,
}

/// A single state tensor's shape/dtype/fill spec. Drives both the initial
/// value and the wire shape passed to ONNX Runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateSpec {
    pub index: i64,
    pub input_name: String,
    pub output_name: String,
    pub dtype: StateDtype,
    pub fill: StateFill,
    /// Static shape from the manifest. Dimensions of `0` are intentional —
    /// they denote empty/length-tracker tensors.
    pub shape: Vec<i64>,
    /// Module path from the manifest; "" if absent.
    pub path: String,
}

/// Filenames for the 4 ONNX graphs the engine loads. Naming is
/// variant-specific (`*_int8.onnx` vs clean fp32 names).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxFiles {
    pub text_conditioner: String,
    /// Whether the block names a voice encoder graph. No engine loads one.
    pub names_encoder: bool,
    pub mimi_decoder: String,
    pub flow_lm_main: String,
    pub flow_lm_flow: String,
}

#[derive(Debug, Clone)]
pub struct PocketBundle {
    /// PCM sample rate emitted by `mimi_decoder`. 24 kHz for english_2026-04.
    pub sample_rate: i64,
    /// Latent frame rate (Hz). 12.5 for english_2026-04.
    pub frame_rate: f64,
    /// Samples per latent frame (1920 = sampleRate / frameRate).
    pub samples_per_frame: i64,
    /// Latent dim (sequence channel). 32.
    pub latent_dim: i64,
    /// Transformer model dim: width of text embeddings, BOS row, voice
    /// embedding and speaker projection output. 1024 for the 100M models.
    pub conditioning_dim: i64,
    /// Maximum tokens per chunk before the chunker splits the input.
    pub max_token_per_chunk: i64,
    /// Prepend the learned `bos_before_voice` embedding along time axis.
    pub insert_bos_before_voice: bool,
    /// Replace `;` with `,` before tokenizing.
    pub remove_semicolons: bool,
    /// Per-character rewrites applied before tokenizing (`""` deletes).
    pub replace_characters: BTreeMap<char, String>,
    /// The checkpoint the bundle was exported from, for logs.
    pub language: String,
    /// Prepend 8 spaces to inputs with <5 words.
    pub pad_with_spaces_for_short_inputs: bool,
    /// Upstream `append_terminal_punctuation`.
    pub append_terminal_punctuation: bool,
    /// Upstream `capitalize_first_letter`.
    pub capitalize_first_letter: bool,
    /// Optional model recommendation for frames-to-generate after EOS.
    pub model_recommended_frames_after_eos: Option<i64>,
    pub onnx_files: OnnxFiles,
    pub quantization_variant: String,
    pub flow_lm_state_manifest: Vec<StateSpec>,
    pub mimi_state_manifest: Vec<StateSpec>,
    /// Width of `flow_lm_main`'s `conditioning` output.
    pub flow_conditioning_dim: i64,
    /// The `eos_logit` a frame must pass to start an end of speech.
    pub eos_threshold: f32,
    /// Frames at the start of a chunk whose `eos_logit` can't end it.
    pub min_frames_before_eos: i64,
    /// The time axis of `mimi_decoder`'s attention caches (its ring).
    pub mimi_ring_axis: i64,
}

impl PocketBundle {
    /// The 100M exports' decoder ring axis: their caches are `[2,1,heads,ring,64]`.
    pub const MIMI_RING_AXIS: i64 = 3;
    /// Raw `eos_logit` threshold of the 100M models' export wrapper.
    pub const DEFAULT_EOS_THRESHOLD: f32 = -4.0;

    /// Parse a bundle.json file from disk. Errors carry the bundle-relative
    /// path so the caller can flag a corrupt install.
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let json: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("bundle.json is not valid JSON: {e}"))?;
        Ok(Self {
            sample_rate: req_i64(&json, "sample_rate")?,
            frame_rate: req_f64(&json, "frame_rate")?,
            samples_per_frame: req_i64(&json, "samples_per_frame")?,
            latent_dim: req_i64(&json, "latent_dim")?,
            conditioning_dim: req_i64(&json, "conditioning_dim")?,
            max_token_per_chunk: req_i64(&json, "max_token_per_chunk")?,
            insert_bos_before_voice: opt_bool(&json, "insert_bos_before_voice", false),
            remove_semicolons: opt_bool(&json, "remove_semicolons", false),
            pad_with_spaces_for_short_inputs: opt_bool(&json, "pad_with_spaces_for_short_inputs", false),
            append_terminal_punctuation: opt_bool(&json, "append_terminal_punctuation", true),
            capitalize_first_letter: opt_bool(&json, "capitalize_first_letter", true),
            replace_characters: parse_replace_characters(json.get("replace_characters"))?,
            language: opt_str(&json, "language", "").to_string(),
            model_recommended_frames_after_eos: match json.get("model_recommended_frames_after_eos") {
                Some(v) if !v.is_null() => Some(
                    v.as_i64()
                        .ok_or_else(|| "model_recommended_frames_after_eos is not an integer".to_string())?,
                ),
                _ => None,
            },
            onnx_files: parse_onnx_files(json.get("onnx_files"))?,
            quantization_variant: opt_str(&json, "quantization_variant", "int8").to_string(),
            flow_lm_state_manifest: parse_manifest(json.get("flow_lm_state_manifest"), "flow_lm_state_manifest")?,
            mimi_state_manifest: parse_manifest(json.get("mimi_state_manifest"), "mimi_state_manifest")?,
            flow_conditioning_dim: opt_i64(&json, "flow_conditioning_dim", req_i64(&json, "conditioning_dim")?),
            eos_threshold: opt_f64(&json, "eos_threshold", Self::DEFAULT_EOS_THRESHOLD as f64) as f32,
            min_frames_before_eos: opt_i64(&json, "min_frames_before_eos", 0),
            mimi_ring_axis: opt_i64(&json, "mimi_ring_axis", Self::MIMI_RING_AXIS),
        })
    }
}

fn req_i64(json: &serde_json::Value, key: &str) -> Result<i64, String> {
    json.get(key)
        .and_then(|v| v.as_i64())
        .ok_or_else(|| format!("missing or non-integer field `{key}`"))
}

fn req_f64(json: &serde_json::Value, key: &str) -> Result<f64, String> {
    json.get(key)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| format!("missing or non-numeric field `{key}`"))
}

fn opt_i64(json: &serde_json::Value, key: &str, default: i64) -> i64 {
    json.get(key).and_then(|v| v.as_i64()).unwrap_or(default)
}

fn opt_f64(json: &serde_json::Value, key: &str, default: f64) -> f64 {
    json.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
}

fn opt_bool(json: &serde_json::Value, key: &str, default: bool) -> bool {
    json.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
}

fn opt_str<'a>(json: &'a serde_json::Value, key: &'a str, default: &'a str) -> &'a str {
    json.get(key).and_then(|v| v.as_str()).unwrap_or(default)
}

/// `{"«": "", "’": "'"}` → char map. Every key is one character.
fn parse_replace_characters(value: Option<&serde_json::Value>) -> Result<BTreeMap<char, String>, String> {
    let mut out = BTreeMap::new();
    if let Some(obj) = value.and_then(|v| v.as_object()) {
        for (key, val) in obj {
            let mut chars = key.chars();
            let Some(ch) = chars.next() else {
                return Err(format!("replace_characters key '{key}' is empty"));
            };
            if chars.next().is_some() {
                return Err(format!("replace_characters key '{key}' is not one character"));
            }
            let replacement = val
                .as_str()
                .ok_or_else(|| format!("replace_characters value for '{key}' is not a string"))?;
            out.insert(ch, replacement.to_string());
        }
    }
    Ok(out)
}

/// Parse the optional `onnx_files` block. Bundles that omit it keep the
/// original `*_int8.onnx` filenames, encoder included.
fn parse_onnx_files(value: Option<&serde_json::Value>) -> Result<OnnxFiles, String> {
    let Some(obj) = value.and_then(|v| v.as_object()) else {
        return Ok(OnnxFiles {
            text_conditioner: "text_conditioner_int8.onnx".into(),
            names_encoder: true,
            mimi_decoder: "mimi_decoder_int8.onnx".into(),
            flow_lm_main: "flow_lm_main_int8.onnx".into(),
            flow_lm_flow: "flow_lm_flow_int8.onnx".into(),
        });
    };
    let names_encoder = obj.keys().any(|k| k.contains("encoder"));
    Ok(OnnxFiles {
        text_conditioner: req_str(obj, "text_conditioner")?,
        names_encoder,
        mimi_decoder: req_str(obj, "mimi_decoder")?,
        flow_lm_main: req_str(obj, "flow_lm_main")?,
        flow_lm_flow: req_str(obj, "flow_lm_flow")?,
    })
}

fn req_str(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Result<String, String> {
    obj.get(key)
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| format!("missing or non-string field `{key}`"))
}

fn parse_manifest(value: Option<&serde_json::Value>, field: &str) -> Result<Vec<StateSpec>, String> {
    let Some(arr) = value.and_then(|v| v.as_array()) else {
        return Err(format!("missing or non-array field `{field}`"));
    };
    let mut out = Vec::with_capacity(arr.len());
    for (i, entry) in arr.iter().enumerate() {
        let shape = entry
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("{field}[{i}] has no shape array"))?;
        let mut dims = Vec::with_capacity(shape.len());
        for (j, dim) in shape.iter().enumerate() {
            dims.push(
                dim.as_i64()
                    .ok_or_else(|| format!("{field}[{i}].shape[{j}] is not an integer"))?,
            );
        }
        let dtype = match entry.get("dtype").and_then(|v| v.as_str()) {
            Some("float32") => StateDtype::Float32,
            Some("int64") => StateDtype::Int64,
            Some("bool") => StateDtype::Bool,
            other => {
                return Err(format!(
                    "{field}[{i}] has unknown dtype {:?}",
                    other.unwrap_or("<missing>")
                ))
            }
        };
        let fill = match entry.get("fill").and_then(|v| v.as_str()) {
            Some("nan") => StateFill::Nan,
            Some("zeros") => StateFill::Zeros,
            Some("ones") => StateFill::Ones,
            Some("empty") => StateFill::Empty,
            other => {
                return Err(format!(
                    "{field}[{i}] has unknown fill {:?}",
                    other.unwrap_or("<missing>")
                ))
            }
        };
        out.push(StateSpec {
            index: entry.get("index").and_then(|v| v.as_i64()).unwrap_or(i as i64),
            input_name: req_str_of(entry, "input_name", &format!("{field}[{i}]"))?,
            output_name: req_str_of(entry, "output_name", &format!("{field}[{i}]"))?,
            dtype,
            fill,
            shape: dims,
            path: entry.get("path").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        });
    }
    Ok(out)
}

fn req_str_of(entry: &serde_json::Value, key: &str, where_: &str) -> Result<String, String> {
    entry
        .get(key)
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| format!("{where_} is missing `{key}`"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_spanish_bundle_shape_fields() {
        // The real pocket-tts-es bundle.json fields this port depends on.
        let json = serde_json::json!({
            "sample_rate": 24000,
            "frame_rate": 12.5,
            "samples_per_frame": 1920,
            "latent_dim": 32,
            "conditioning_dim": 1024,
            "max_token_per_chunk": 50,
            "insert_bos_before_voice": true,
            "remove_semicolons": false,
            "pad_with_spaces_for_short_inputs": false,
            "language": "spanish",
            "model_recommended_frames_after_eos": null,
            "onnx_files": {
                "text_conditioner": "text_conditioner.onnx",
                "mimi_decoder": "mimi_decoder_dyncache.onnx",
                "flow_lm_main": "flow_lm_main_int8_dyncache.onnx",
                "flow_lm_flow": "flow_lm_flow.onnx"
            },
            "quantization_variant": "mixed-fp32-mimi",
            "flow_lm_state_manifest": [{
                "dtype": "float32", "fill": "nan", "index": 0,
                "input_name": "state_0", "output_name": "out_state_0",
                "shape": [2, 1, 1000, 16, 64],
                "path": "transformer.layers.0.self_attn/cache"
            }],
            "mimi_state_manifest": [],
        });
        let bundle = PocketBundle::from_json(&json.to_string()).unwrap();
        assert_eq!(bundle.sample_rate, 24000);
        assert_eq!(bundle.samples_per_frame, 1920);
        assert!(bundle.insert_bos_before_voice);
        assert!(!bundle.remove_semicolons);
        assert_eq!(bundle.model_recommended_frames_after_eos, None);
        assert_eq!(bundle.flow_conditioning_dim, 1024);
        assert_eq!(bundle.eos_threshold, PocketBundle::DEFAULT_EOS_THRESHOLD);
        assert_eq!(bundle.mimi_ring_axis, PocketBundle::MIMI_RING_AXIS);
        assert!(!bundle.onnx_files.names_encoder);
        assert_eq!(bundle.flow_lm_state_manifest.len(), 1);
        let spec = &bundle.flow_lm_state_manifest[0];
        assert_eq!(spec.dtype, StateDtype::Float32);
        assert_eq!(spec.fill, StateFill::Nan);
        assert_eq!(spec.shape, vec![2, 1, 1000, 16, 64]);
    }

    #[test]
    fn rejects_a_bad_dtype() {
        let json = serde_json::json!({
            "sample_rate": 24000, "frame_rate": 12.5, "samples_per_frame": 1920,
            "latent_dim": 32, "conditioning_dim": 1024, "max_token_per_chunk": 50,
            "flow_lm_state_manifest": [{"dtype": "float16", "fill": "nan", "index": 0,
                "input_name": "s", "output_name": "o", "shape": [1]}],
            "mimi_state_manifest": [],
        });
        assert!(PocketBundle::from_json(&json.to_string()).is_err());
    }
}
