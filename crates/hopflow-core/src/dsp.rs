//! Egress DSP primitives: quadratic soft-knee limiter, 1st-order DC blocker, and crossfade windows.

use std::f32::consts::{FRAC_1_SQRT_2, PI};

use crate::types::SampleRate;

/// Normalized soft-limiter threshold matching `mic-nr-core` (`LIMITER_THRESHOLD / 32768.0`, ~-3 dBFS).
pub const MIC_NR_LIMITER_THRESHOLD_NORM: f32 = 0.707_945_76;

/// Default egress soft-limiter threshold (~-0.45 dBFS) that prevents clipping while preserving TTS headroom.
pub const DEFAULT_EGRESS_LIMITER_THRESHOLD: f32 = 0.95;

const DC_BLOCK_CUTOFF_HZ: f32 = 20.0;

/// Applies a quadratic soft-knee limiter to a single sample, matching `mic-nr-core`'s transfer curve.
#[must_use]
#[inline]
pub fn soft_limit_sample(sample: f32, threshold: f32) -> f32 {
    let knee = threshold * 0.5;
    let x = sample.abs();
    let knee_start = threshold - knee;
    if x <= knee_start {
        return sample;
    }
    if x >= threshold + knee {
        return sample.signum() * threshold;
    }
    let t = (x - knee_start) / (2.0 * knee);
    let y = knee_start + (2.0 * knee) * t * (1.0 - 0.5 * t);
    sample.signum() * y.min(threshold)
}

/// Applies [`soft_limit_sample`] across a mutable slice in place.
pub fn soft_limit_in_place(samples: &mut [f32], threshold: f32) {
    for sample in samples.iter_mut() {
        *sample = soft_limit_sample(*sample, threshold);
    }
}

/// First-order high-pass DC-blocking filter (`y[n] = x[n] - x[n-1] + r * y[n-1]`).
#[derive(Debug, Clone, Copy)]
pub struct DcBlocker {
    r: f32,
    prev_x: f32,
    prev_y: f32,
}

impl DcBlocker {
    /// Creates a DC blocker configured for the given [`SampleRate`] (~20 Hz cutoff).
    #[must_use]
    pub fn new(sample_rate: SampleRate) -> Self {
        let r =
            (1.0 - (2.0 * PI * DC_BLOCK_CUTOFF_HZ / sample_rate.as_hz() as f32)).clamp(0.9, 0.9999);
        Self {
            r,
            prev_x: 0.0,
            prev_y: 0.0,
        }
    }

    /// Processes a single sample and updates filter state.
    #[must_use]
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let y = x - self.prev_x + self.r * self.prev_y;
        self.prev_x = x;
        self.prev_y = y;
        y
    }

    /// Filters a mutable slice in place.
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for sample in samples.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }

    /// Clears filter delay state without changing the pole coefficient.
    pub fn reset(&mut self) {
        self.prev_x = 0.0;
        self.prev_y = 0.0;
    }
}

/// Crossfade envelope shape used to blend adjacent TTS chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CrossfadeWindow {
    /// Raised-cosine (Hann) overlap-add (`fade_out + fade_in == 1.0`).
    Hann,
    /// Constant-power sqrt-Hann overlap-add (`fade_out^2 + fade_in^2 == 1.0`).
    SqrtHann,
    /// Linear ramp matching upstream `Qwen3-TTS-streaming` `_crossfade`.
    Linear,
}

impl CrossfadeWindow {
    /// Returns `(fade_out, fade_in)` weights for sample `index` of a crossfade of length `len`.
    #[must_use]
    #[inline]
    pub fn weight_at(self, index: usize, len: usize) -> (f32, f32) {
        if len == 0 {
            return (0.0, 0.0);
        }
        if len == 1 {
            return match self {
                Self::Hann | Self::Linear => (0.5, 0.5),
                Self::SqrtHann => (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            };
        }
        if index == 0 {
            return (1.0, 0.0);
        }
        if index + 1 >= len {
            return (0.0, 1.0);
        }
        let t = index as f32 / (len - 1) as f32;
        match self {
            Self::Linear => (1.0 - t, t),
            Self::Hann => (0.5 * (1.0 + (PI * t).cos()), 0.5 * (1.0 - (PI * t).cos())),
            Self::SqrtHann => ((0.5 * PI * t).cos(), (0.5 * PI * t).sin()),
        }
    }

    /// Precomputes `(fade_out, fade_in)` weight tables of length `len`.
    #[must_use]
    pub fn weights(self, len: usize) -> (Vec<f32>, Vec<f32>) {
        let mut fade_out = Vec::with_capacity(len);
        let mut fade_in = Vec::with_capacity(len);
        for i in 0..len {
            let (w_out, w_in) = self.weight_at(i, len);
            fade_out.push(w_out);
            fade_in.push(w_in);
        }
        (fade_out, fade_in)
    }
}

/// Blends `prev_tail` and `new_head` over `min(prev_tail.len(), new_head.len())` samples
/// into `out`, reusing `out`'s allocation.
pub fn crossfade_into(
    prev_tail: &[f32],
    new_head: &[f32],
    window: CrossfadeWindow,
    out: &mut Vec<f32>,
) {
    let n = prev_tail.len().min(new_head.len());
    out.clear();
    out.reserve(n);
    for i in 0..n {
        let (w_out, w_in) = window.weight_at(i, n);
        out.push(prev_tail[i] * w_out + new_head[i] * w_in);
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;

    fn mic_nr_reference_soft_limit(sample: f32) -> f32 {
        let thresh = 32_768.0 * MIC_NR_LIMITER_THRESHOLD_NORM;
        let knee = thresh * 0.5;
        let x = sample.abs();
        let knee_start = thresh - knee;
        if x <= knee_start {
            return sample;
        }
        if x >= thresh + knee {
            return sample.signum() * thresh;
        }
        let t = (x - knee_start) / (2.0 * knee);
        let y = knee_start + (2.0 * knee) * t * (1.0 - 0.5 * t);
        sample.signum() * y.min(thresh)
    }

    #[test]
    fn soft_limit_matches_mic_nr_reference_across_all_regions() {
        let probes = [
            -2.5f32, -1.5, -1.0619, -0.9, -0.7079, -0.5, -0.354, -0.1, 0.0, 0.1, 0.354, 0.5,
            0.7079, 0.9, 1.0619, 1.5, 2.5,
        ];
        for &x in &probes {
            let actual = soft_limit_sample(x, MIC_NR_LIMITER_THRESHOLD_NORM);
            let expected = mic_nr_reference_soft_limit(x * 32_768.0) / 32_768.0;
            assert!(
                (actual - expected).abs() < 1e-6,
                "mismatch at x={x}: actual={actual}, expected={expected}"
            );
            assert!(actual.abs() <= MIC_NR_LIMITER_THRESHOLD_NORM + 1e-6);
        }

        let mut buf = probes.to_vec();
        soft_limit_in_place(&mut buf, DEFAULT_EGRESS_LIMITER_THRESHOLD);
        for &y in &buf {
            assert!(y.abs() <= DEFAULT_EGRESS_LIMITER_THRESHOLD + 1e-6);
        }
    }

    #[test]
    fn dc_blocker_removes_dc_bias_and_preserves_1khz_sine() {
        let sr = SampleRate::Hz24000;
        let mut dc = DcBlocker::new(sr);

        let mut biased = vec![0.4f32; 4_800];
        dc.process_in_place(&mut biased);
        let tail = &biased[2_400..];
        let tail_mean = tail.iter().sum::<f32>() / tail.len() as f32;
        assert!(
            tail_mean.abs() < 0.01,
            "DC bias not removed: tail_mean={tail_mean}"
        );

        dc.reset();
        let mut sine: Vec<f32> = (0..4_800)
            .map(|n| (TAU * 1_000.0 * n as f32 / sr.as_hz() as f32).sin())
            .collect();
        dc.process_in_place(&mut sine);
        let steady = &sine[2_400..];
        let peak = steady.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.98, "1 kHz sine attenuated too much: peak={peak}");
    }

    #[test]
    fn crossfade_windows_satisfy_expected_invariants() {
        let len = 64;

        let (lin_out, lin_in) = CrossfadeWindow::Linear.weights(len);
        assert_eq!(lin_out.len(), len);
        assert_eq!(lin_in.len(), len);
        for i in 0..len {
            let expected_in = i as f32 / (len - 1) as f32;
            assert!((lin_in[i] - expected_in).abs() < 1e-6);
            assert!((lin_out[i] - (1.0 - expected_in)).abs() < 1e-6);
        }

        let (hann_out, hann_in) = CrossfadeWindow::Hann.weights(len);
        assert_eq!(hann_out[0], 1.0);
        assert_eq!(hann_in[0], 0.0);
        assert_eq!(hann_out[len - 1], 0.0);
        assert_eq!(hann_in[len - 1], 1.0);
        for i in 0..len {
            assert!(((hann_out[i] + hann_in[i]) - 1.0).abs() < 1e-6);
        }

        let (sqrt_out, sqrt_in) = CrossfadeWindow::SqrtHann.weights(len);
        assert_eq!(sqrt_out[0], 1.0);
        assert_eq!(sqrt_in[0], 0.0);
        assert_eq!(sqrt_out[len - 1], 0.0);
        assert_eq!(sqrt_in[len - 1], 1.0);
        for i in 0..len {
            let power = sqrt_out[i] * sqrt_out[i] + sqrt_in[i] * sqrt_in[i];
            assert!((power - 1.0).abs() < 1e-6);
        }

        assert_eq!(CrossfadeWindow::Hann.weights(0), (vec![], vec![]));
        assert_eq!(CrossfadeWindow::Linear.weights(1), (vec![0.5], vec![0.5]));
        assert_eq!(CrossfadeWindow::Hann.weights(1), (vec![0.5], vec![0.5]));
        let (s1_out, s1_in) = CrossfadeWindow::SqrtHann.weights(1);
        assert!((s1_out[0] * s1_out[0] + s1_in[0] * s1_in[0] - 1.0).abs() < 1e-6);

        let prev = vec![1.0f32; 8];
        let next = vec![0.0f32; 8];
        let mut blended = Vec::new();
        crossfade_into(&prev, &next, CrossfadeWindow::Linear, &mut blended);
        assert_eq!(blended.len(), 8);
        assert!((blended[0] - 1.0).abs() < 1e-6);
        assert!(blended[7].abs() < 1e-6);
    }
}
