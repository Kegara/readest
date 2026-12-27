//! Marmalade TTS: Kyutai Pocket TTS inference ported from the Android app
//! (`marmalade-tts-android`, `engine/PocketEngine.kt` + `engine/pocket/*`).
//!
//! The pipeline per chunk of text:
//!   text → tokenize (SentencePiece Unigram) → text_conditioner → embeddings
//!   voice = shared latent × speaker_proj.npy → voice embedding
//!   flow_lm_main phase 1 (voice conditioning), phase 2 (text conditioning)
//!   flow_lm_main phase 3 (autoregressive, one latent frame at a time)
//!     + flow_lm_flow Euler step → latent frames
//!   mimi_decoder decodes latent slices → float PCM at the bundle's rate
//!
//! Everything shape-related comes from the bundle's `bundle.json` manifests;
//! nothing about a specific model is hardcoded here.

pub mod bundle;
pub mod engine;
pub mod eos_gate;
pub mod npy;
pub mod preprocess;
pub mod state;
pub mod tokenizer;
pub mod voices;

pub use bundle::PocketBundle;
pub use engine::{PocketEngine, StreamOutcome, SynthChunk, SynthEvent, SynthStream};
pub use voices::{VoiceInfo, latent_location, voices_for};
