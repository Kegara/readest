//! The Marmalade voice catalog: every shared Pocket voice an installed
//! language engine offers, and where its latent sits. Ported from the Android
//! app's `SharedVoices.kt` + `VoiceLibraryData.kt` under the 2.0.0 rule:
//! each voice is offered only by the engine of the language its reference
//! clip is recorded in, and withheld voices are offered nowhere.
//!
//! A voice is one consented reference recording encoded once into a shared
//! `[frames, 32]` latent; a language engine turns it into that engine's voice
//! embedding by multiplying with the download's `speaker_proj.npy`.

/// One shipped voice.
#[derive(Debug, Clone)]
pub struct VoiceInfo {
    /// Stable key; part of every voice id, never changes.
    pub key: &'static str,
    /// What the pickers call the voice.
    pub display_name: &'static str,
    pub gender: Option<&'static str>,
    /// ISO 639-1 of the language the reference clip is recorded in.
    pub language: &'static str,
}

/// Each language's featured voice (`VoiceLibraryData.featured`); it leads the
/// language's picker list.
const FEATURED: &[(&str, &str)] = &[
    ("de", "thorsten"),
    ("es", "zerocool"),
    ("fr", "estelle"),
];

/// Every shared voice the app carries that an engine can offer, in rank
/// order (library order within a language). Mirrors `SharedVoices.all`
/// filtered by `SharedVoices.offers`: the language's own, not withheld.
///
/// Keys marked as having no latent upstream (none here) would be omitted;
/// every entry below has a latent in `latents.bin`.
const ALL_VOICES: &[VoiceInfo] = &[
    // English Pocket's shipped order first.
    VoiceInfo { key: "alba", display_name: "Alba", gender: Some("male"), language: "en" },
    VoiceInfo { key: "kathleen", display_name: "Kathleen", gender: Some("female"), language: "en" },
    VoiceInfo { key: "ramone", display_name: "Lukas", gender: Some("male"), language: "en" },
    VoiceInfo { key: "brokenhypocrite", display_name: "Ethan", gender: Some("male"), language: "en" },
    VoiceInfo { key: "dwp", display_name: "Mitch", gender: Some("male"), language: "en" },
    VoiceInfo { key: "robert", display_name: "Robert", gender: Some("male"), language: "en" },
    VoiceInfo { key: "sp46", display_name: "Toby", gender: Some("male"), language: "en" },
    VoiceInfo { key: "youfied", display_name: "Tyler", gender: Some("male"), language: "en" },
    // German (only Thorsten is offered in this release; Kerstin comes later).
    VoiceInfo { key: "thorsten", display_name: "Thorsten", gender: Some("male"), language: "de" },
    VoiceInfo { key: "kerstin", display_name: "Kerstin", gender: Some("female"), language: "de" },
    // French.
    VoiceInfo { key: "estelle", display_name: "Estelle", gender: Some("female"), language: "fr" },
    VoiceInfo { key: "2181", display_name: "Julien", gender: Some("male"), language: "fr" },
    VoiceInfo { key: "erick", display_name: "Erick", gender: Some("male"), language: "fr" },
    // Spanish.
    VoiceInfo { key: "zerocool", display_name: "Javier", gender: Some("male"), language: "es" },
    VoiceInfo { key: "chujus", display_name: "Chujus", gender: Some("male"), language: "es" },
    // Portuguese.
    VoiceInfo { key: "cadu", display_name: "Cadu", gender: Some("male"), language: "pt" },
    // Italian.
    VoiceInfo { key: "paola", display_name: "Paola", gender: Some("female"), language: "it" },
    // Dutch.
    VoiceInfo { key: "alex", display_name: "Alex", gender: None, language: "nl" },
    VoiceInfo { key: "nathalie", display_name: "Nathalie", gender: Some("female"), language: "nl" },
];

/// Every voice an installed language engine offers, best-suited first: the
/// featured voice, then library order. Mirrors `SharedVoices.forEngine`.
pub fn voices_for(language_code: &str) -> Vec<VoiceInfo> {
    let mut voices: Vec<VoiceInfo> = ALL_VOICES
        .iter()
        .filter(|v| v.language == language_code)
        .cloned()
        .collect();
    let featured = FEATURED
        .iter()
        .find(|(lang, _)| *lang == language_code)
        .map(|(_, key)| *key);
    if let Some(featured_key) = featured {
        if let Some(idx) = voices.iter().position(|v| v.key == featured_key) {
            let featured_voice = voices.remove(idx);
            voices.insert(0, featured_voice);
        }
    }
    voices
}

/// Latent dim of every shared voice.
pub const LATENT_DIM: usize = 32;

/// Where a voice's latent sits in `latents.bin`: byte offset and frame count.
#[derive(Debug, Clone, Copy)]
pub struct LatentLocation {
    pub offset: u64,
    pub frames: usize,
}

/// The voice locations table for `latents.bin`, from the Android app's
/// generated `PocketVoiceLatentsData.kt`. Keys not listed have no latent.
pub fn latent_location(key: &str) -> Option<LatentLocation> {
    LATENTS.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// key → (offset, frames), float32 `[frames, 32]` latents.
const LATENTS: &[(&str, LatentLocation)] = &[
    ("2181", LatentLocation { offset: 0, frames: 101 }),
    ("alba", LatentLocation { offset: 12928, frames: 125 }),
    ("alex", LatentLocation { offset: 28928, frames: 120 }),
    ("amazon_box", LatentLocation { offset: 44288, frames: 125 }),
    ("anna", LatentLocation { offset: 60288, frames: 115 }),
    ("berta", LatentLocation { offset: 75008, frames: 120 }),
    ("brokenhypocrite", LatentLocation { offset: 90368, frames: 119 }),
    ("cadu", LatentLocation { offset: 105600, frames: 136 }),
    ("chitwan", LatentLocation { offset: 123008, frames: 121 }),
    ("chujus", LatentLocation { offset: 138496, frames: 125 }),
    ("darkman", LatentLocation { offset: 154496, frames: 115 }),
    ("denis", LatentLocation { offset: 169216, frames: 107 }),
    ("dimitar", LatentLocation { offset: 182912, frames: 119 }),
    ("dmitri", LatentLocation { offset: 198144, frames: 108 }),
    ("dwp", LatentLocation { offset: 211968, frames: 118 }),
    ("ei", LatentLocation { offset: 227072, frames: 152 }),
    ("erick", LatentLocation { offset: 246528, frames: 125 }),
    ("estelle", LatentLocation { offset: 262528, frames: 155 }),
    ("gosia", LatentLocation { offset: 282368, frames: 108 }),
    ("imre", LatentLocation { offset: 296192, frames: 102 }),
    ("kathleen", LatentLocation { offset: 309248, frames: 129 }),
    ("kerstin", LatentLocation { offset: 325760, frames: 104 }),
    ("kurage", LatentLocation { offset: 339072, frames: 139 }),
    ("lili", LatentLocation { offset: 356864, frames: 134 }),
    ("mahiro", LatentLocation { offset: 374016, frames: 172 }),
    ("mihai", LatentLocation { offset: 396032, frames: 107 }),
    ("nathalie", LatentLocation { offset: 409728, frames: 115 }),
    ("paola", LatentLocation { offset: 424448, frames: 111 }),
    ("ramone", LatentLocation { offset: 438656, frames: 125 }),
    ("robert", LatentLocation { offset: 454656, frames: 89 }),
    ("sp46", LatentLocation { offset: 466048, frames: 125 }),
    ("thorsten", LatentLocation { offset: 482048, frames: 163 }),
    ("youfied", LatentLocation { offset: 502912, frames: 125 }),
    ("zerocool", LatentLocation { offset: 518912, frames: 118 }),
];

/// Output gain per voice on each engine, in dB (`PocketVoiceGainData`).
/// Solved so the voice measures −15 LUFS after the chain. A voice missing
/// here gets no gain. Values are exact copies of the Android app's generated
/// table (per-engine blocks differ; a copy is not a substitute).
pub fn gain_db(engine: &str, voice_key: &str) -> f32 {
    GAINS
        .iter()
        .find(|(e, _)| *e == engine)
        .and_then(|(_, voices)| voices.iter().find(|(k, _)| *k == voice_key))
        .map(|(_, db)| *db)
        .unwrap_or(0.0)
}

/// Engine → voice → dB, from the Android app's generated gain table.
const GAINS: &[(&str, &[(&str, f32)])] = &[
    (
        "pocket-tts-en-v2026_04",
        &[
            ("2181", 7.7), ("alba", 3.5), ("alex", 6.3), ("amazon_box", 10.9), ("anna", 2.4),
            ("berta", 11.7), ("brokenhypocrite", 5.7), ("cadu", 8.3), ("chitwan", 8.1), ("chujus", 16.4),
            ("darkman", 9.7), ("denis", 10.6), ("dimitar", 14.9), ("dmitri", 11.5), ("dwp", 7.3),
            ("ei", 5.7), ("erick", 9.6), ("estelle", 3.8), ("gosia", 5.1), ("imre", 8.8),
            ("kathleen", 6.7), ("kerstin", 13.4), ("kurage", 7.5), ("lili", 10.2), ("mahiro", 8.6),
            ("mihai", 10.0), ("nathalie", 5.7), ("paola", 10.3), ("ramone", 7.2), ("robert", 10.9),
            ("sp46", 10.7), ("thorsten", 13.3), ("youfied", 17.8), ("zerocool", 10.2),
        ],
    ),
    (
        "pocket-tts-de",
        &[
            ("2181", 11.5), ("alba", 8.5), ("alex", 12.7), ("amazon_box", 14.6), ("anna", 5.5),
            ("berta", 11.4), ("brokenhypocrite", 9.7), ("cadu", 15.3), ("chitwan", 13.2), ("chujus", 18.8),
            ("darkman", 15.3), ("denis", 17.9), ("dimitar", 23.6), ("dmitri", 14.4), ("dwp", 13.9),
            ("ei", 9.5), ("erick", 16.2), ("estelle", 8.1), ("gosia", 8.5), ("imre", 21.0),
            ("kathleen", 8.7), ("kerstin", 17.3), ("kurage", 12.7), ("lili", 12.1), ("mahiro", 11.7),
            ("mihai", 17.3), ("nathalie", 9.9), ("paola", 12.6), ("ramone", 14.1), ("robert", 17.0),
            ("sp46", 16.1), ("thorsten", 15.0), ("youfied", 17.5), ("zerocool", 15.9),
        ],
    ),
    (
        "pocket-tts-fr",
        &[
            ("2181", 6.9), ("alba", 3.4), ("alex", 5.9), ("amazon_box", 11.3), ("anna", 2.4),
            ("berta", 8.7), ("brokenhypocrite", 6.6), ("cadu", 7.6), ("chitwan", 7.0), ("chujus", 13.6),
            ("darkman", 9.8), ("denis", 14.1), ("dimitar", 20.2), ("dmitri", 9.7), ("dwp", 9.1),
            ("ei", 3.2), ("erick", 6.9), ("estelle", 2.0), ("gosia", 4.2), ("imre", 11.2),
            ("kathleen", 6.3), ("kerstin", 13.8), ("kurage", 4.9), ("lili", 7.7), ("mahiro", 7.0),
            ("mihai", 9.5), ("nathalie", 5.1), ("paola", 9.6), ("ramone", 9.4), ("robert", 13.0),
            ("sp46", 11.0), ("thorsten", 13.9), ("youfied", 14.9), ("zerocool", 8.7),
        ],
    ),
    (
        "pocket-tts-es",
        &[
            ("2181", 9.7), ("alba", 8.2), ("alex", 10.5), ("amazon_box", 11.5), ("anna", 6.3),
            ("berta", 8.9), ("brokenhypocrite", 8.6), ("cadu", 11.5), ("chitwan", 9.5), ("chujus", 7.3),
            ("darkman", 9.5), ("denis", 10.4), ("dimitar", 15.9), ("dmitri", 9.2), ("dwp", 14.6),
            ("ei", 6.8), ("erick", 11.9), ("estelle", 6.5), ("gosia", 7.7), ("imre", 10.6),
            ("kathleen", 8.2), ("kerstin", 12.3), ("kurage", 8.3), ("lili", 10.2), ("mahiro", 7.9),
            ("mihai", 11.6), ("nathalie", 8.9), ("paola", 8.0), ("ramone", 12.7), ("robert", 13.8),
            ("sp46", 12.9), ("thorsten", 11.0), ("youfied", 12.6), ("zerocool", 9.7),
        ],
    ),
    (
        "pocket-tts-it",
        &[
            ("2181", 8.2), ("alba", 4.0), ("alex", 8.6), ("amazon_box", 10.5), ("anna", 4.0),
            ("berta", 10.5), ("brokenhypocrite", 7.0), ("cadu", 10.0), ("chitwan", 8.1), ("chujus", 14.2),
            ("darkman", 9.9), ("denis", 11.8), ("dimitar", 17.5), ("dmitri", 8.6), ("dwp", 9.6),
            ("ei", 5.6), ("erick", 9.5), ("estelle", 4.7), ("gosia", 7.4), ("imre", 9.6),
            ("kathleen", 7.5), ("kerstin", 14.9), ("kurage", 8.1), ("lili", 9.2), ("mahiro", 8.8),
            ("mihai", 9.8), ("nathalie", 6.5), ("paola", 8.6), ("ramone", 6.3), ("robert", 15.7),
            ("sp46", 8.5), ("thorsten", 12.6), ("youfied", 12.6), ("zerocool", 9.8),
        ],
    ),
    (
        "pocket-tts-pt",
        &[
            ("2181", 7.5), ("alba", 13.1), ("alex", 9.1), ("amazon_box", 10.2), ("anna", 8.0),
            ("berta", 8.0), ("brokenhypocrite", 7.3), ("cadu", 10.7), ("chitwan", 8.4), ("chujus", 12.5),
            ("darkman", 9.4), ("denis", 11.3), ("dimitar", 12.3), ("dmitri", 10.9), ("dwp", 11.5),
            ("ei", 7.2), ("erick", 11.3), ("estelle", 8.6), ("gosia", 7.3), ("imre", 12.6),
            ("kathleen", 9.0), ("kerstin", 11.7), ("kurage", 11.0), ("lili", 11.2), ("mahiro", 8.8),
            ("mihai", 10.0), ("nathalie", 7.9), ("paola", 9.0), ("ramone", 10.3), ("robert", 11.4),
            ("sp46", 10.5), ("thorsten", 11.2), ("youfied", 9.9), ("zerocool", 8.9),
        ],
    ),
    (
        "pocket-tts-nl",
        &[
            ("2181", 4.3), ("alba", 4.7), ("alex", 6.6), ("amazon_box", 8.2), ("anna", 4.1),
            ("berta", 8.2), ("brokenhypocrite", 5.4), ("cadu", 9.1), ("chitwan", 5.1), ("chujus", 13.7),
            ("darkman", 6.1), ("denis", 14.4), ("dimitar", 16.0), ("dmitri", 7.7), ("dwp", 6.3),
            ("ei", 3.0), ("erick", 9.2), ("estelle", 4.2), ("gosia", 6.7), ("imre", 9.4),
            ("kathleen", 4.2), ("kerstin", 10.4), ("kurage", 5.4), ("lili", 6.9), ("mahiro", 5.6),
            ("mihai", 9.4), ("nathalie", 3.5), ("paola", 7.2), ("ramone", 5.4), ("robert", 12.7),
            ("sp46", 7.7), ("thorsten", 10.0), ("youfied", 9.7), ("zerocool", 7.3),
        ],
    ),
];

/// Locked sampling temperature per voice (`PocketVoiceTemperatureData`);
/// a voice missing here samples at the default 0.3.
pub fn temperature(voice_key: &str) -> f32 {
    TEMPERATURES
        .iter()
        .find(|(k, _)| *k == voice_key)
        .map(|(_, t)| *t)
        .unwrap_or(0.3)
}

const TEMPERATURES: &[(&str, f32)] = &[
    ("2181", 0.7),
    ("brokenhypocrite", 0.7),
    ("cadu", 0.3),
    ("dwp", 0.3),
    ("erick", 0.3),
    ("estelle", 0.7),
    ("paola", 0.3),
    ("robert", 0.3),
    ("sp46", 0.5),
    ("youfied", 1.0),
    ("zerocool", 0.3),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spanish_voices_lead_with_the_featured_one() {
        let voices = voices_for("es");
        assert_eq!(voices.first().map(|v| v.key), Some("zerocool"));
        assert_eq!(voices.first().map(|v| v.display_name), Some("Javier"));
        // Every offered voice is a native es speaker, and none is withheld.
        assert!(voices.iter().all(|v| v.language == "es"));
        assert_eq!(voices.len(), 2);
    }

    #[test]
    fn zerocool_has_a_latent_and_gain() {
        let loc = latent_location("zerocool").expect("zerocool latent");
        assert_eq!(loc.offset, 518912);
        assert_eq!(loc.frames, 118);
        assert_eq!(gain_db("pocket-tts-es", "zerocool"), 9.7);
        assert_eq!(temperature("zerocool"), 0.3);
    }

    #[test]
    fn every_offered_voice_has_a_latent() {
        for voice in ALL_VOICES {
            assert!(
                latent_location(voice.key).is_some(),
                "{} has no latent",
                voice.key
            );
        }
    }
}
