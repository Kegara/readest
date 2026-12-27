//! Windows-only support for Marmalade TTS (local ONNX speech synthesis).
//! The plugin's other platforms keep their existing behaviour untouched.

pub mod commands;
pub mod models;
pub mod pocket;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use pocket::{PocketEngine, VoiceInfo};

/// Where this fork keeps its local TTS data: the app's data directory, so
/// models and voices live beside everything else Readest stores there.
/// `%APPDATA%\com.kegara.readest.marmalade\marmalade` on Windows (the folder
/// Tauri derives from the bundle identifier). User-installed engines go here;
/// the installer's bundled engines sit beside the exe.
fn marmalade_dir() -> Option<PathBuf> {
    let base = std::env::var_os("APPDATA").map(PathBuf::from)?;
    Some(base.join("com.kegara.readest.marmalade").join("marmalade"))
}

/// The engine bundles directories, in lookup order: the app data directory
/// (user installs) and the executable's directory (installer-bundled
/// resources land beside the exe).
fn engines_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(dir) = marmalade_dir() {
        dirs.push(dir.join("engines"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.join("engines"));
        }
    }
    dirs
}

/// Find a bundled file (latents.bin, onnxruntime.dll) in either location.
fn find_bundled(name: &str) -> Option<PathBuf> {
    if let Some(dir) = marmalade_dir() {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let candidate = parent.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// One installed language engine plus its loaded model, if it loaded.
pub struct InstalledEngine {
    pub engine_id: String,
    pub language_code: String,
    pub language_tag: String,
    pub display_name: String,
    /// Set once the bundle has been loaded (the heavy part).
    pub loaded: bool,
}

/// The global registry of installed engines. Lazily discovered from the
/// engines directory; loading a session happens on first use.
pub struct EngineRegistry {
    engines: Vec<InstalledEngine>,
    /// The loaded engine sessions, keyed by engine id. Only one is kept:
    /// switching languages releases the previous one.
    active: Option<(String, PocketEngine)>,
}

/// Live streaming runs' cancellation tokens, in start order, OUTSIDE the
/// registry mutex so a long run never blocks discovery, voice listing or
/// cancellation. Each token stops exactly ONE run: a superseded paragraph or
/// a withdrawn preload can be cancelled without touching the audio being
/// played now. Bounded by what playback can actually queue ahead — a couple
/// of paragraphs, never a whole chapter.
fn live_tokens() -> &'static Mutex<Vec<Arc<std::sync::atomic::AtomicBool>>> {
    static TOKENS: OnceLock<Mutex<Vec<Arc<std::sync::atomic::AtomicBool>>>> = OnceLock::new();
    TOKENS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Playback plus at most one preload paragraph: enough for continuous
/// delivery across boundaries, bounded so unheard generation stays sane.
const MAX_LIVE_TOKENS: usize = 3;

/// Streaming run id → its cancellation token. Lets the frontend cancel ONE
/// run (an aborted paragraph) without touching another (the preload warming
/// the next paragraph). Ids are monotonic per process, so an old id can never
/// name a new run; finished runs are dropped when the list is pruned.
fn stream_ids() -> &'static Mutex<std::collections::HashMap<u64, Arc<std::sync::atomic::AtomicBool>>> {
    static IDS: OnceLock<Mutex<std::collections::HashMap<u64, Arc<std::sync::atomic::AtomicBool>>>> =
        OnceLock::new();
    IDS.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// Record a live run's id and token. Called right after the stream starts;
/// the pump thread cancels the run through its own token when the frontend
/// goes away, and `cancel_stream` here covers explicit per-run cancels.
pub fn register_stream(id: u64, token: Arc<std::sync::atomic::AtomicBool>) {
    if let Ok(mut ids) = stream_ids().lock() {
        ids.insert(id, token);
        // Keep the map bounded the same way the token list is: an unbounded
        // map of dead ids would grow for the life of the process.
        if ids.len() > MAX_LIVE_TOKENS * 8 {
            let oldest: Vec<u64> = ids.keys().take(ids.len() - MAX_LIVE_TOKENS * 4).copied().collect();
            for id in oldest {
                ids.remove(&id);
            }
        }
    }
}

/// Cancel ONE streaming run by id. Unknown or already-finished ids are no-ops.
pub fn cancel_stream(id: u64) -> Result<(), crate::Error> {
    let token = stream_ids()
        .lock()
        .ok()
        .and_then(|mut ids| ids.remove(&id))
        .ok_or_else(|| {
            crate::Error::NativeTTSError(format!("no live stream with id {id}"))
        })?;
    token.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Cancel every live run and forget them: stop, seek, voice change, engine
/// swap. Takes no locks held by synthesis, so it stays immediate.
pub fn cancel_all_runs() {
    if let Ok(mut tokens) = live_tokens().lock() {
        for token in tokens.drain(..) {
            token.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if let Ok(mut ids) = stream_ids().lock() {
        for (_, token) in ids.drain() {
            token.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl EngineRegistry {
    fn new() -> Self {
        Self {
            engines: Vec::new(),
            active: None,
        }
    }

    /// Scan the engines directories for installed bundles. A bundle is a
    /// directory holding `bundle.json`; its language comes from the bundle.
    pub fn refresh(&mut self) {
        let mut found = Vec::new();
        for dir in engines_dirs() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.filter_map(|e| e.ok()) {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let bundle_path = path.join("bundle.json");
                let Ok(text) = std::fs::read_to_string(&bundle_path) else {
                    continue;
                };
                let Ok(bundle) = pocket::PocketBundle::from_json(&text) else {
                    continue;
                };
                // Engine ids mirror the Android catalog's naming.
                let engine_id = entry.file_name().to_string_lossy().into_owned();
                let (language_code, language_tag) = language_of(&bundle.language, &engine_id);
                // An engine already found in an earlier (higher-priority)
                // directory wins.
                if found.iter().any(|e: &InstalledEngine| e.engine_id == engine_id) {
                    continue;
                }
                found.push(InstalledEngine {
                    engine_id,
                    language_code: language_code.to_string(),
                    language_tag: language_tag.to_string(),
                    display_name: format!("Marmalade {}", bundle.language),
                    loaded: false,
                });
            }
        }
        found.sort_by(|a, b| a.engine_id.cmp(&b.engine_id));
        self.engines = found;
    }

    pub fn list(&self) -> &[InstalledEngine] {
        &self.engines
    }

    /// The voices an installed engine can speak, with the language tag the
    /// picker shows. Empty when no engine for the language is installed.
    pub fn voices_for(&mut self, language_code: &str) -> Vec<(VoiceInfo, String)> {
        let Some(engine_id) = self
            .engines
            .iter()
            .find(|e| e.language_code == language_code)
            .map(|e| e.engine_id.clone())
        else {
            return Vec::new();
        };
        // Load on demand so voice listing works before any synthesis.
        let _ = self.ensure_loaded(&engine_id);
        match &self.active {
            Some((_, engine)) => engine
                .available_voices(language_code)
                .into_iter()
                .map(|v| (v, engine.language().to_string()))
                .collect(),
            None => Vec::new(),
        }
    }

    /// Load (or return the already-loaded) engine for `engine_id`.
    pub fn ensure_loaded(&mut self, engine_id: &str) -> Result<(), String> {
        if let Some((id, _)) = &self.active {
            if id == engine_id {
                return Ok(());
            }
            // Switching engines releases the previous session first.
            self.active = None;
        }
        // Find the bundle in either engines directory.
        let engine_dir = engines_dirs()
            .into_iter()
            .map(|dir| dir.join(engine_id))
            .find(|path| path.is_dir());
        let Some(engine_dir) = engine_dir else {
            return Err(format!("engine {engine_id} is not installed"));
        };
        let latents = find_bundled("latents.bin")
            .ok_or_else(|| "shared latents file missing".to_string())?;
        let onnxruntime = find_bundled("onnxruntime.dll")
            .ok_or_else(|| "onnxruntime.dll not found beside the executable or in the app data directory".to_string())?;
        let engine = PocketEngine::load(&engine_dir, engine_id, latents, &onnxruntime)?;
        // Publish the cancel handle outside the registry lock so a running
        // synthesis can be interrupted without waiting for this mutex.
        let handle = engine.cancel_handle();
        if let Ok(mut slot) = cancel_slot().lock() {
            *slot = Some(handle);
        }
        self.active = Some((engine_id.to_string(), engine));
        Ok(())
    }

    /// Synthesize with the active engine. Errors when no engine is loaded
    /// or the voice is not available.
    ///
    /// The registry mutex is held only to resolve the engine; the run itself
    /// proceeds without it, so a blocking call (preloads, downloads) never
    /// head-of-line-blocks discovery, voice listing or cancellation of the
    /// audio being played now.
    pub fn synthesize(
        &self,
        text: &str,
        voice_key: &str,
        progress: &(dyn Fn(usize) + Send + Sync),
    ) -> Result<Vec<pocket::SynthChunk>, String> {
        let Some((_, engine)) = self.active.as_ref() else {
            return Err("no engine loaded".into());
        };
        engine.synthesize(text, voice_key, progress)
    }

    /// Start a streaming synthesis on the active engine: each finished
    /// mini-chunk arrives through the returned stream's channel as soon as it
    /// completes, so a consumer can play chunk 0 while the producer still
    /// generates chunk 1. The stream borrows nothing from the registry — the
    /// engine worker owns everything it needs — so this returns immediately
    /// and the mutex is free for cancel, voice listing, or engine swap while
    /// the run proceeds. The stream is tracked in the live-runs list so a
    /// later stop cancels exactly this run and no other.
    pub fn synthesize_stream(
        &self,
        text: &str,
        voice_key: &str,
    ) -> Result<pocket::SynthStream, String> {
        let Some((_, engine)) = self.active.as_ref() else {
            return Err("no engine loaded".into());
        };
        let stream = engine.synthesize_stream(text, voice_key)?;
        if let Ok(mut tokens) = live_tokens().lock() {
            // Superseded runs are cancelled as they are replaced: at most one
            // playback stream plus its preloads stay live, so unheard audio
            // generation stays bounded instead of piling up after stops.
            if tokens.len() >= MAX_LIVE_TOKENS {
                let excess = tokens.len() + 1 - MAX_LIVE_TOKENS;
                tokens.drain(..excess).for_each(|old| {
                    old.store(true, std::sync::atomic::Ordering::Relaxed);
                });
            }
            tokens.push(stream.cancel_token());
        }
        Ok(stream)
    }

    pub fn cancel(&self) {
        // Engine-wide stop (swap/shutdown) plus every live run's own token:
        // neither needs the registry mutex, so cancelling stays immediate.
        if let Some((_, engine)) = &self.active {
            engine.cancel();
        }
        cancel_all_runs();
    }

    /// Active engines' cancellation handles, published when each loads.
    pub fn cancel_handles(&self) -> Vec<Arc<std::sync::atomic::AtomicBool>> {
        self.active.iter().map(|(_, e)| e.cancel_handle()).collect()
    }

    pub fn active_engine(&self) -> Option<&PocketEngine> {
        self.active.as_ref().map(|(_, e)| e)
    }
}

/// The loaded engine's cancellation flag, published outside the registry
/// mutex so a running synthesis can be interrupted while that mutex is held
/// for the whole synth call. `None` when no engine is loaded yet.
fn cancel_slot() -> &'static Mutex<Option<Arc<std::sync::atomic::AtomicBool>>> {
    static SLOT: OnceLock<Mutex<Option<Arc<std::sync::atomic::AtomicBool>>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

/// Map a bundle's `language` field to an ISO code and BCP-47 tag.
fn language_of(bundle_language: &str, engine_id: &str) -> (&'static str, &'static str) {
    let lower = bundle_language.to_lowercase();
    // The bundle names the checkpoint ("spanish", "german", ...); the engine
    // id carries the ISO code as its suffix ("pocket-tts-es").
    let code = engine_id.rsplit('-').next().unwrap_or("");
    match lower.as_str() {
        "spanish" => ("es", "es-ES"),
        "german" => ("de", "de-DE"),
        "french" => ("fr", "fr-FR"),
        "portuguese" => ("pt", "pt-BR"),
        "italian" => ("it", "it-IT"),
        "dutch" => ("nl", "nl-NL"),
        "english" => ("en", "en-US"),
        _ => match code {
            "es" => ("es", "es-ES"),
            "de" => ("de", "de-DE"),
            "fr" => ("fr", "fr-FR"),
            "pt" => ("pt", "pt-BR"),
            "it" => ("it", "it-IT"),
            "nl" => ("nl", "nl-NL"),
            _ => ("en", "en-US"),
        },
    }
}

/// The process-wide registry.
pub fn registry() -> &'static Mutex<EngineRegistry> {
    static REGISTRY: OnceLock<Mutex<EngineRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(EngineRegistry::new()))
}
