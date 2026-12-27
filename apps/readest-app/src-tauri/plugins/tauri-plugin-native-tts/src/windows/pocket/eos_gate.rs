//! EOS gating for Pocket's autoregressive loop. Port of the Android app's
//! `PocketEosGate.kt`. Decides where a chunk ends: fed each AR frame's
//! `eos_logit` in order; `on_frame` answers whether that frame was the
//! chunk's last.
//!
//! Upstream ends a chunk `frames_after_eos` frames after the first frame whose
//! logit passes `threshold`. A crossing must be confirmed within `WINDOW`
//! frames (reach `confirm_logit`, or stay above the threshold through the
//! window) or it is ignored and generation goes on.

/// Raw `eos_logit` threshold of the 100M models' export wrapper; a bundle may
/// say another (`bundle.eos_threshold`).
pub const THRESHOLD: f32 = -4.0;

/// Frames, counting the crossing, in which the logit must reach
/// `CONFIRM_LOGIT` or stay above the threshold.
pub const WINDOW: usize = 3;

/// The highest level that moved no real end in the reference measurements.
pub const CONFIRM_LOGIT: f32 = 0.0;

pub struct EosGate {
    frames_after_eos: usize,
    confirm_logit: f32,
    threshold: f32,
    min_frame: usize,
    /// The crossing that ended the chunk; usize::MAX until one is confirmed.
    pub fired_at: usize,
    /// Crossings ignored because the logit fell back short of confirmation.
    pub rejected: Vec<(usize, f32)>,
    // The confirmation must land before the chunk would stop.
    window: usize,
    candidate_at: Option<usize>,
    peak: f32,
    low: f32,
}

impl EosGate {
    pub fn new(
        frames_after_eos: usize,
        confirm_logit: f32,
        threshold: f32,
        min_frame: usize,
    ) -> Self {
        Self {
            frames_after_eos,
            confirm_logit,
            threshold,
            min_frame,
            fired_at: usize::MAX,
            rejected: Vec::new(),
            window: WINDOW.min(frames_after_eos.max(1)),
            candidate_at: None,
            peak: f32::NEG_INFINITY,
            low: f32::INFINITY,
        }
    }

    /// Feed one frame's logit; true once the chunk should stop.
    pub fn on_frame(&mut self, frame: usize, logit: f32) -> bool {
        if self.fired_at == usize::MAX {
            match self.candidate_at {
                None => {
                    if frame >= self.min_frame && logit > self.threshold {
                        self.candidate_at = Some(frame);
                        self.peak = logit;
                        self.low = logit;
                    }
                }
                Some(_) => {
                    self.peak = self.peak.max(logit);
                    self.low = self.low.min(logit);
                }
            }
            if let Some(candidate) = self.candidate_at {
                let window_done = frame - candidate + 1 >= self.window;
                if self.peak >= self.confirm_logit || (window_done && self.low > self.threshold) {
                    self.fired_at = candidate;
                } else if window_done {
                    self.rejected.push((candidate, self.peak));
                    self.candidate_at = None;
                }
            }
        }
        self.fired_at != usize::MAX && frame - self.fired_at + 1 >= self.frames_after_eos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_confirmed_crossing_ends_the_chunk_after_the_tail() {
        let mut gate = EosGate::new(3, CONFIRM_LOGIT, THRESHOLD, 0);
        assert!(!gate.on_frame(0, -10.0));
        assert!(!gate.on_frame(1, -9.0));
        // Crossing at frame 2, confirmed by the peak on frame 3.
        assert!(!gate.on_frame(2, -3.0));
        assert!(!gate.on_frame(3, 1.0));
        // fired_at = 2 → stops when frame - 2 + 1 >= 3, i.e. frame 4
        // (the crossing frame plus the tail), matching PocketEosGate.kt.
        assert!(gate.on_frame(4, -8.0));
        assert_eq!(gate.fired_at, 2);
    }

    #[test]
    fn an_unconfirmed_spike_is_ignored() {
        let mut gate = EosGate::new(3, CONFIRM_LOGIT, THRESHOLD, 0);
        // Spike at frame 1 that falls back below threshold within the window.
        assert!(!gate.on_frame(0, -10.0));
        assert!(!gate.on_frame(1, -3.5));
        assert!(!gate.on_frame(2, -5.0));
        assert!(!gate.on_frame(3, -9.0));
        assert!(gate.candidate_at.is_none());
        assert_eq!(gate.rejected.len(), 1);
        assert!(!gate.on_frame(4, -10.0));
    }
}
