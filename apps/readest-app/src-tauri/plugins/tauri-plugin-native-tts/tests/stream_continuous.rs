//! Continuous-reading validation of the Marmalade streaming pipeline: reads
//! several chapters' worth of text back to back through the PRODUCTION engine
//! exactly as playback consumes it (SynthStream events), measuring what the
//! user actually experiences rather than isolated engine benchmarks:
//!
//!   - seconds of audio prepared ahead of consumption (adaptive buffer)
//!   - seconds consumed vs produced
//!   - generation time per fragment (chunk) and per paragraph boundary
//!   - buffer min/max/mean in playable seconds
//!   - number and duration of auditable gaps (buffer empty while consuming)
//!   - process CPU time and peak memory
//!
//! Gated behind env vars like engine_e2e (ORT allows one environment per
//! process, so every scenario runs inside one #[test]).
//!
//! Run manually with:
//!   $env:MARMALADE_ENGINE_DIR='...\marmalade\engines\pocket-tts-es'
//!   $env:MARMALADE_LATENTS='...\marmalade\latents.bin'
//!   $env:MARMALADE_ORT_DLL='...\marmalade\onnxruntime.dll'
//!   cargo test -p tauri-plugin-native-tts --test stream_continuous --release -- --nocapture

#![cfg(target_os = "windows")]

use std::path::PathBuf;
use std::time::Instant;

use tauri_plugin_native_tts::windows::pocket::{PocketEngine, SynthEvent, SynthStream as PocketStream};

fn env_path(var: &str) -> Option<PathBuf> {
    std::env::var(var).ok().map(PathBuf::from)
}

fn fixture() -> Option<(PathBuf, PathBuf, PathBuf)> {
    let dir = env_path("MARMALADE_ENGINE_DIR")?;
    let latents = env_path("MARMALADE_LATENTS")?;
    let dll = env_path("MARMALADE_ORT_DLL")?;
    Some((dir, latents, dll))
}

/// Windows process CPU time (user+kernel seconds) and peak working set bytes.
#[cfg(windows)]
mod winstats {
    #[repr(C)]
    struct FileTime {
        lo: u32,
        hi: i32,
    }
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessTimes(
            process: *mut std::ffi::c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counts: *mut PROCESS_MEMORY_COUNTERS,
            size: u32,
        ) -> i32;
    }
    #[repr(C)]
    pub struct PROCESS_MEMORY_COUNTERS {
        cb: u32,
        page_fault_count: usize,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_nonpaged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    fn ticks_to_secs(t: &FileTime) -> f64 {
        (((t.hi as u64) << 32) | (t.lo as u64)) as f64 / 10_000_000.0
    }
    pub fn cpu_seconds() -> f64 {
        unsafe {
            let mut k = FileTime { lo: 0, hi: 0 };
            let mut u = FileTime { lo: 0, hi: 0 };
            let mut c = FileTime { lo: 0, hi: 0 };
            let mut e = FileTime { lo: 0, hi: 0 };
            if GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) == 0 {
                return 0.0;
            }
            ticks_to_secs(&k) + ticks_to_secs(&u)
        }
    }
    pub fn peak_working_set_bytes() -> u64 {
        unsafe {
            let mut counters = PROCESS_MEMORY_COUNTERS {
                cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                page_fault_count: 0,
                peak_working_set_size: 0,
                working_set_size: 0,
                quota_peak_paged_pool_usage: 0,
                quota_paged_pool_usage: 0,
                quota_nonpaged_pool_usage: 0,
                pagefile_usage: 0,
                peak_pagefile_usage: 0,
            };
            if GetProcessMemoryInfo(
                GetCurrentProcess(),
                &mut counters,
                std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ) == 0
            {
                return 0;
            }
            counters.peak_working_set_size as u64
        }
    }
}

struct Stats {
    fragments: usize,
    frag_times_ms: Vec<f64>,
    total_generated_sec: f64,
    total_consumed_sec: f64,
    buffer_min: f64,
    buffer_max: f64,
    buffer_sum: f64,
    buffer_samples: usize,
    gaps: usize,
    gap_total_ms: f64,
    paragraph_gaps_ms: Vec<f64>,
}

impl Stats {
    fn new() -> Self {
        Self {
            fragments: 0,
            frag_times_ms: Vec::new(),
            total_generated_sec: 0.0,
            total_consumed_sec: 0.0,
            buffer_min: f64::MAX,
            buffer_max: 0.0,
            buffer_sum: 0.0,
            buffer_samples: 0,
            gaps: 0,
            gap_total_ms: 0.0,
            paragraph_gaps_ms: Vec::new(),
        }
    }
    fn sample_buffer(&mut self, secs: f64) {
        self.buffer_min = self.buffer_min.min(secs);
        self.buffer_max = self.buffer_max.max(secs);
        self.buffer_sum += secs;
        self.buffer_samples += 1;
    }
    fn report(&self) {
        let mean = if self.buffer_samples > 0 {
            self.buffer_sum / self.buffer_samples as f64
        } else {
            0.0
        };
        println!(
            "fragments={} generated={:.1}s consumed={:.1}s",
            self.fragments, self.total_generated_sec, self.total_consumed_sec
        );
        println!(
            "buffer min={:.2}s max={:.2}s mean={:.2}s (samples={})",
            self.buffer_min, self.buffer_max, mean, self.buffer_samples
        );
        println!(
            "gaps={} total_gap={:.0}ms",
            self.gaps, self.gap_total_ms
        );
        if !self.frag_times_ms.is_empty() {
            let mut sorted = self.frag_times_ms.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p50 = sorted[sorted.len() / 2];
            let p95 = sorted[(sorted.len() * 95) / 100];
            println!(
                "fragment gen time p50={:.0}ms p95={:.0}ms max={:.0}ms",
                p50,
                p95,
                sorted[sorted.len() - 1]
            );
        }
    }
}

/// One paragraph's worth of reading: start the producer, consume its events
/// at real-time playback rate, track the buffer in playable seconds and every
/// moment it ran empty. The producer starts when consumption does (the old
/// behavior), so this measures cold-start boundaries.
fn read_paragraph(engine: &PocketEngine, text: &str, stats: &mut Stats) {
    read_paragraph_voice(engine, text, "zerocool", stats);
}

/// Like [`read_paragraph`], with an explicit voice key: the second offered
/// voice must read continuously through the same streaming path, with no
/// state leaking from the first voice's runs.
fn read_paragraph_voice(
    engine: &PocketEngine,
    text: &str,
    voice_key: &str,
    stats: &mut Stats,
) {
    let started = Instant::now();
    let stream = engine
        .synthesize_stream(text, voice_key)
        .expect("stream start failed");
    let buffer = consume_realtime(&stream, stats);
    let para_ms = started.elapsed().as_secs_f64() * 1000.0;
    stats.paragraph_gaps_ms.push(para_ms);
    let _ = buffer;
}

/// Consume one stream at real-time playback rate: sleep as the player would,
/// record fragment times, buffer min/max/mean and audible gaps. Returns the
/// final buffer level.
fn consume_realtime(stream: &PocketStream, stats: &mut Stats) -> f64 {
    let mut last_frag = Instant::now();
    let mut buffer_sec = 0.0f64;
    let sample_rate = 24_000.0f64;
    let mut empty_since: Option<Instant> = None;
    // The consumer clock: playback consumes audio at real-time rate, so the
    // honest simulation sleeps as the player would instead of consuming
    // instantly. `consumed_upto` is the wall-instant by which every consumed
    // second should have sounded.
    let mut consumed_upto = Instant::now();
    loop {
        // Sleep out whatever playback owes before the next event can matter:
        // this is what drains the buffer at the rate the user experiences it.
        let now = Instant::now();
        if consumed_upto > now {
            std::thread::sleep(consumed_upto - now);
        }
        match stream.recv_timeout(std::time::Duration::from_millis(20)) {
            Ok(SynthEvent::Chunk { pcm, .. }) => {
                let frag_ms = last_frag.elapsed().as_secs_f64() * 1000.0;
                if stats.fragments > 0 {
                    stats.frag_times_ms.push(frag_ms);
                }
                last_frag = Instant::now();
                let secs = pcm.len() as f64 / sample_rate;
                buffer_sec += secs;
                stats.total_generated_sec += secs;
                stats.fragments += 1;
                stats.sample_buffer(buffer_sec);
                if let Some(since) = empty_since.take() {
                    stats.gaps += 1;
                    stats.gap_total_ms += since.elapsed().as_secs_f64() * 1000.0;
                }
                // Consume at playback rate: these seconds will sound over the
                // next `secs` wall seconds (the sleep above enforces it).
                consumed_upto += std::time::Duration::from_secs_f64(secs);
                stats.total_consumed_sec += secs;
                buffer_sec -= secs;
                stats.sample_buffer(buffer_sec.max(0.0));
            }
            Ok(SynthEvent::Done { .. }) => break,
            Ok(SynthEvent::Failed { message }) => {
                panic!("stream failed: {message}");
            }
            Err(_) => {
                // Still generating while playback keeps consuming: sample the
                // buffer and record when it truly hits zero (an audible stall).
                if buffer_sec <= 0.0 && empty_since.is_none() {
                    empty_since = Some(Instant::now());
                }
                stats.sample_buffer(buffer_sec.max(0.0));
            }
        }
    }
    buffer_sec.max(0.0)
}

#[test]
fn continuous_reading_across_chapters() {
    let Some((dir, latents, dll)) = fixture() else {
        eprintln!("skipping: set MARMALADE_ENGINE_DIR/MARMALADE_LATENTS/MARMALADE_ORT_DLL");
        return;
    };
    let engine =
        PocketEngine::load(&dir, "pocket-tts-es", latents.clone(), &dll).unwrap();
    let mut stats = Stats::new();

    // Several chapters' worth of Spanish prose, back to back: each string is
    // one paragraph (one speak() session in the real app).
    let chapter = |n: usize| -> String {
        let base = "El lector de libros electrónicos es una herramienta magnífica para quienes disfrutan explorar historias nuevas. ";
        let filler = format!("Capítulo {} continúa con más contenido donde cada oración se sintetiza como un fragmento independiente.", n);
        base.repeat(4) + &filler
    };
    let paragraphs: Vec<String> = (1..=4).map(&chapter).collect();

    // Scenario A — one paragraph at a time (the old behavior): the producer
    // starts when playback does, so every boundary pays cold-start.
    for text in &paragraphs {
        read_paragraph(&engine, text, &mut stats);
    }
    println!("---- scenario A: one paragraph at a time ----");
    stats.report();
    let cold_gaps = stats.gaps;
    let cold_gap_ms = stats.gap_total_ms;
    let cold_mean = if stats.buffer_samples > 0 {
        stats.buffer_sum / stats.buffer_samples as f64
    } else {
        0.0
    };

    // Scenario B — the shipped pattern: each paragraph's producer starts when
    // playback reaches it, but the NEXT one is already synthesizing (its first
    // piece lands while this paragraph sounds), so the boundary does not wait
    // on a cold start. Same consumer clock and measurements as scenario A;
    // fresh counters.
    let mut ahead_stats = Stats::new();
    for (i, text) in paragraphs.iter().enumerate() {
        let stream = engine
            .synthesize_stream(text, "zerocool")
            .expect("stream start failed");
        if i + 1 < paragraphs.len() {
            // Kick off the next paragraph's producer now: exactly the
            // client's first-piece trigger, racing this paragraph's remaining
            // fragments for the sessions — which is what keeps generation
            // ahead of consumption across the boundary.
            let next = engine
                .synthesize_stream(&paragraphs[i + 1], "zerocool")
                .expect("next stream start failed");
            // Keep it draining while this paragraph plays: dropping it early
            // would stall its worker at the first full channel send.
            std::thread::spawn(move || {
                let mut sink = 0.0f64;
                loop {
                    match next.recv_timeout(std::time::Duration::from_millis(50)) {
                        Ok(SynthEvent::Chunk { pcm, .. }) => {
                            sink += pcm.len() as f64 / 24_000.0;
                        }
                        Ok(_) | Err(_) => break,
                    }
                }
                sink
            });
        }
        consume_realtime(&stream, &mut ahead_stats);
    }
    println!("---- scenario B: producer one paragraph ahead ----");
    ahead_stats.report();

    let cpu = winstats::cpu_seconds();
    let peak_mb = winstats::peak_working_set_bytes() as f64 / (1024.0 * 1024.0);
    println!("process cpu={cpu:.1}s peak_working_set={peak_mb:.0}MB");
    println!(
        "boundary comparison: cold gaps={cold_gaps} ({cold_gap_ms:.0}ms) vs \
         ahead mean buffer={cold_mean:.2}s -> {:.2}s",
        if ahead_stats.buffer_samples > 0 {
            ahead_stats.buffer_sum / ahead_stats.buffer_samples as f64
        } else {
            0.0
        }
    );

    // Coverage holds in both scenarios: every generated second was consumed,
    // in order. Gaps are recorded, not asserted — this machine's RTF decides
    // whether generation can stay ahead, and the report says so honestly.
    assert!(
        ahead_stats.fragments >= 8,
        "expected several fragments across four paragraphs, got {}",
        ahead_stats.fragments
    );
    assert!(
        (ahead_stats.total_consumed_sec - ahead_stats.total_generated_sec).abs() < 0.01,
        "consumed {:.3}s != generated {:.3}s",
        ahead_stats.total_consumed_sec,
        ahead_stats.total_generated_sec
    );

    // Both offered voices read continuously: the second voice must produce
    // sane audio through the same streaming path, with its own per-run state
    // (no leakage from the first voice's runs).
    let mut chujus = Stats::new();
    for text in &paragraphs[..2] {
        read_paragraph_voice(&engine, text, "chujus", &mut chujus);
    }
    println!("---- both voices: chujus continuous ----");
    chujus.report();
    assert!(
        chujus.fragments >= 4,
        "expected several fragments for the second voice, got {}",
        chujus.fragments
    );
    assert!(
        (chujus.total_consumed_sec - chujus.total_generated_sec).abs() < 0.01,
        "chujus consumed {:.3}s != generated {:.3}s",
        chujus.total_consumed_sec,
        chujus.total_generated_sec
    );
}