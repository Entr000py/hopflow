//! Pure-Rust causal streaming loudness normalizer based on ITU-R BS.1770-4 K-weighting.
//!
//! Uses a two-stage `f64` Direct Form II Transposed K-weighting filter with
//! exact bilinear coefficients for every supported [`SampleRate`], a fast
//! silence gate to freeze gain during pauses, and asymmetric attack/release
//! per-sample gain smoothing with zero hot-path allocations.

use std::f64::consts::PI;

use crate::types::{HopflowError, SampleRate};

const BS1770_HIGH_SHELF_F0_HZ: f64 = 1_681.974_450_955_533;
const BS1770_HIGH_SHELF_GAIN_DB: f64 = 3.999_843_853_973_347;
const BS1770_HIGH_SHELF_Q: f64 = 0.707_175_236_955_419_6;
const BS1770_HIGH_SHELF_VB_EXP: f64 = 0.499_666_774_154_541_6;

const BS1770_RLB_HP_F0_HZ: f64 = 38.135_470_876_024_44;
const BS1770_RLB_HP_Q: f64 = 0.500_327_037_323_877_3;

const BS1770_LUFS_OFFSET: f64 = -0.691;
const MOMENTARY_WINDOW_SEC: f64 = 0.4;
const SILENCE_GATE_DETECTOR_TAU_SEC: f64 = 0.005;

/// Configuration for [`LoudnessNormalizer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoudnessConfig {
    /// Audio sample rate.
    pub sample_rate: SampleRate,
    /// Target integrated/momentary loudness in LUFS, within `[-40.0, -5.0]`.
    pub target_lufs: f32,
    /// Silence gate threshold in LUFS, within `[-80.0, -10.0]` and strictly `< target_lufs`.
    pub gate_lufs: f32,
    /// Maximum positive boost gain in dB, within `[0.0, 24.0]`.
    pub max_gain_db: f32,
    /// Minimum attenuation gain in dB, within `[-24.0, 0.0]`.
    pub min_gain_db: f32,
    /// Attenuation (gain reduction) smoothing time constant in ms, within `[1.0, 5000.0]`.
    pub attack_ms: f32,
    /// Boost (gain recovery) smoothing time constant in ms, within `[1.0, 5000.0]`.
    pub release_ms: f32,
}

impl Default for LoudnessConfig {
    fn default() -> Self {
        Self {
            sample_rate: SampleRate::Hz24000,
            target_lufs: -18.0,
            gate_lufs: -50.0,
            max_gain_db: 12.0,
            min_gain_db: -12.0,
            attack_ms: 20.0,
            release_ms: 200.0,
        }
    }
}

impl LoudnessConfig {
    pub(crate) fn validate(&self) -> Result<(), HopflowError> {
        Self::validate_fields(
            Some(self.target_lufs),
            self.gate_lufs,
            self.max_gain_db,
            self.min_gain_db,
            self.attack_ms,
            self.release_ms,
        )
    }

    pub(crate) fn validate_fields(
        target_lufs: Option<f32>,
        gate_lufs: f32,
        max_gain_db: f32,
        min_gain_db: f32,
        attack_ms: f32,
        release_ms: f32,
    ) -> Result<(), HopflowError> {
        if let Some(target) = target_lufs {
            if !target.is_finite() || !(-40.0..=-5.0).contains(&target) {
                return Err(HopflowError::InvalidLoudnessConfig(
                    "target_lufs must be finite and within [-40.0, -5.0]",
                ));
            }
        }
        if !gate_lufs.is_finite() || !(-80.0..=-10.0).contains(&gate_lufs) {
            return Err(HopflowError::InvalidLoudnessConfig(
                "gate_lufs must be finite and within [-80.0, -10.0]",
            ));
        }
        if let Some(target) = target_lufs {
            if gate_lufs >= target {
                return Err(HopflowError::InvalidLoudnessConfig(
                    "gate_lufs must be strictly less than target_lufs",
                ));
            }
        }
        if !max_gain_db.is_finite() || !(0.0..=24.0).contains(&max_gain_db) {
            return Err(HopflowError::InvalidLoudnessConfig(
                "max_gain_db must be finite and within [0.0, 24.0]",
            ));
        }
        if !min_gain_db.is_finite() || !(-24.0..=0.0).contains(&min_gain_db) {
            return Err(HopflowError::InvalidLoudnessConfig(
                "min_gain_db must be finite and within [-24.0, 0.0]",
            ));
        }
        if !attack_ms.is_finite() || !(1.0..=5000.0).contains(&attack_ms) {
            return Err(HopflowError::InvalidLoudnessConfig(
                "attack_ms must be finite and within [1.0, 5000.0]",
            ));
        }
        if !release_ms.is_finite() || !(1.0..=5000.0).contains(&release_ms) {
            return Err(HopflowError::InvalidLoudnessConfig(
                "release_ms must be finite and within [1.0, 5000.0]",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct BiquadF64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl BiquadF64 {
    fn bs1770_high_shelf(fs: f64) -> Self {
        let k = (PI * BS1770_HIGH_SHELF_F0_HZ / fs).tan();
        let k_sq = k * k;
        let vh = 10_f64.powf(BS1770_HIGH_SHELF_GAIN_DB / 20.0);
        let vb = vh.powf(BS1770_HIGH_SHELF_VB_EXP);
        let a0 = 1.0 + k / BS1770_HIGH_SHELF_Q + k_sq;
        Self {
            b0: (vh + vb * k / BS1770_HIGH_SHELF_Q + k_sq) / a0,
            b1: 2.0 * (k_sq - vh) / a0,
            b2: (vh - vb * k / BS1770_HIGH_SHELF_Q + k_sq) / a0,
            a1: 2.0 * (k_sq - 1.0) / a0,
            a2: (1.0 - k / BS1770_HIGH_SHELF_Q + k_sq) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn bs1770_rlb_high_pass(fs: f64) -> Self {
        let k = (PI * BS1770_RLB_HP_F0_HZ / fs).tan();
        let k_sq = k * k;
        let a0 = 1.0 + k / BS1770_RLB_HP_Q + k_sq;
        Self {
            b0: 1.0 / a0,
            b1: -2.0 / a0,
            b2: 1.0 / a0,
            a1: 2.0 * (k_sq - 1.0) / a0,
            a2: (1.0 - k / BS1770_RLB_HP_Q + k_sq) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

#[derive(Debug, Clone, Copy)]
struct KWeightingFilter {
    high_shelf: BiquadF64,
    rlb_high_pass: BiquadF64,
}

impl KWeightingFilter {
    fn new(sample_rate: SampleRate) -> Self {
        let fs = f64::from(sample_rate.as_hz());
        Self {
            high_shelf: BiquadF64::bs1770_high_shelf(fs),
            rlb_high_pass: BiquadF64::bs1770_rlb_high_pass(fs),
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        self.rlb_high_pass.process(self.high_shelf.process(x))
    }

    fn reset(&mut self) {
        self.high_shelf.reset();
        self.rlb_high_pass.reset();
    }
}

/// Causal streaming loudness normalizer with ITU-R BS.1770-4 K-weighting and silence gating.
pub struct LoudnessNormalizer {
    config: LoudnessConfig,
    k_filter: KWeightingFilter,
    gate_alpha: f64,
    gate_power_threshold: f64,
    momentary_alpha: f64,
    momentary_warmup_samples: u64,
    attack_alpha: f64,
    release_alpha: f64,
    target_lufs: f64,
    min_gain_db: f64,
    max_gain_db: f64,
    gate_power: f64,
    momentary_power: f64,
    active_samples: u64,
    current_gain: f64,
}

impl LoudnessNormalizer {
    /// Validates `config` and computes exact K-weighting and smoothing coefficients.
    pub fn new(config: LoudnessConfig) -> Result<Self, HopflowError> {
        config.validate()?;

        let fs = f64::from(config.sample_rate.as_hz());
        let gate_alpha = (-1.0 / (SILENCE_GATE_DETECTOR_TAU_SEC * fs)).exp();
        let gate_power_threshold =
            10_f64.powf((f64::from(config.gate_lufs) - BS1770_LUFS_OFFSET) / 10.0);
        let momentary_alpha = (-1.0 / (MOMENTARY_WINDOW_SEC * fs)).exp();
        let momentary_warmup_samples = (MOMENTARY_WINDOW_SEC * fs).round().max(1.0) as u64;
        let attack_alpha = (-1.0 / (f64::from(config.attack_ms) * 1e-3 * fs)).exp();
        let release_alpha = (-1.0 / (f64::from(config.release_ms) * 1e-3 * fs)).exp();

        Ok(Self {
            config,
            k_filter: KWeightingFilter::new(config.sample_rate),
            gate_alpha,
            gate_power_threshold,
            momentary_alpha,
            momentary_warmup_samples,
            attack_alpha,
            release_alpha,
            target_lufs: f64::from(config.target_lufs),
            min_gain_db: f64::from(config.min_gain_db),
            max_gain_db: f64::from(config.max_gain_db),
            gate_power: 0.0,
            momentary_power: 0.0,
            active_samples: 0,
            current_gain: 1.0,
        })
    }

    /// Processes a single sample, updating the K-weighted estimator and smoothed gain.
    #[must_use]
    #[inline]
    pub fn process_sample(&mut self, sample: f32) -> f32 {
        let x = f64::from(sample);
        let y_k = self.k_filter.process(x);
        let k_sq = y_k * y_k;

        self.gate_power = self.gate_alpha * self.gate_power + (1.0 - self.gate_alpha) * k_sq;

        if self.gate_power >= self.gate_power_threshold {
            self.active_samples += 1;
            if self.active_samples <= self.momentary_warmup_samples {
                self.momentary_power +=
                    (k_sq - self.momentary_power) / (self.active_samples as f64);
            } else {
                self.momentary_power = self.momentary_alpha * self.momentary_power
                    + (1.0 - self.momentary_alpha) * k_sq;
            }

            if self.momentary_power > 0.0 {
                let est_lufs = BS1770_LUFS_OFFSET + 10.0 * self.momentary_power.log10();
                let desired_db =
                    (self.target_lufs - est_lufs).clamp(self.min_gain_db, self.max_gain_db);
                let target_gain = 10_f64.powf(desired_db / 20.0);
                let alpha = if target_gain < self.current_gain {
                    self.attack_alpha
                } else {
                    self.release_alpha
                };
                self.current_gain = alpha * self.current_gain + (1.0 - alpha) * target_gain;
            }
        }

        (x * self.current_gain) as f32
    }

    /// Processes a mutable slice of mono audio samples in place.
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for sample in samples.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }

    /// Resets filter delay lines, loudness estimator, and gain to unity (`0.0 dB`).
    pub fn reset(&mut self) {
        self.k_filter.reset();
        self.gate_power = 0.0;
        self.momentary_power = 0.0;
        self.active_samples = 0;
        self.current_gain = 1.0;
    }

    /// Current applied gain in decibels (`0.0` at unity).
    #[must_use]
    pub fn current_gain_db(&self) -> f32 {
        (20.0 * self.current_gain.log10()) as f32
    }

    /// Current estimated input loudness in LUFS, or `None` before the gate opens.
    #[must_use]
    pub fn estimated_lufs(&self) -> Option<f32> {
        if self.active_samples == 0 || self.momentary_power <= 0.0 {
            return None;
        }
        Some((BS1770_LUFS_OFFSET + 10.0 * self.momentary_power.log10()) as f32)
    }

    /// Returns the validated configuration.
    #[must_use]
    pub const fn config(&self) -> &LoudnessConfig {
        &self.config
    }
}

/// Measures the ungated K-weighted mean loudness (ITU-R BS.1770-4) of a mono buffer in LUFS.
///
/// Returns `None` if `samples` is empty or has zero K-weighted energy.
#[must_use]
pub fn measure_k_weighted_lufs(samples: &[f32], sample_rate: SampleRate) -> Option<f32> {
    if samples.is_empty() {
        return None;
    }
    let mut filter = KWeightingFilter::new(sample_rate);
    let mut sum_sq = 0.0_f64;
    for &sample in samples {
        let y = filter.process(f64::from(sample));
        sum_sq += y * y;
    }
    let mean_sq = sum_sq / samples.len() as f64;
    if mean_sq <= 0.0 {
        return None;
    }
    Some((BS1770_LUFS_OFFSET + 10.0 * mean_sq.log10()) as f32)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use crate::dsp::{soft_limit_in_place, DEFAULT_EGRESS_LIMITER_THRESHOLD};

    use super::*;

    fn assert_send<T: Send>() {}

    fn bs1770_analog_response_db(freq_hz: f64) -> f64 {
        let u1 = freq_hz / BS1770_HIGH_SHELF_F0_HZ;
        let u1_sq = u1 * u1;
        let vh = 10_f64.powf(BS1770_HIGH_SHELF_GAIN_DB / 20.0);
        let vb = vh.powf(BS1770_HIGH_SHELF_VB_EXP);
        let num1 = (1.0 - vh * u1_sq).powi(2) + (vb * u1 / BS1770_HIGH_SHELF_Q).powi(2);
        let den1 = (1.0 - u1_sq).powi(2) + (u1 / BS1770_HIGH_SHELF_Q).powi(2);
        let h1_sq = num1 / den1;

        let u2 = freq_hz / BS1770_RLB_HP_F0_HZ;
        let u2_sq = u2 * u2;
        let h2_sq = (u2_sq * u2_sq) / ((1.0 - u2_sq).powi(2) + (u2 / BS1770_RLB_HP_Q).powi(2));

        10.0 * (h1_sq * h2_sq).log10()
    }

    fn speech_like_signal(duration_sec: f64, rate: SampleRate, target_lufs: f32) -> Vec<f32> {
        let fs = f64::from(rate.as_hz());
        let len = (duration_sec * fs).round() as usize;
        let mut raw = Vec::with_capacity(len);
        for n in 0..len {
            let t = n as f64 / fs;
            let s = 0.55 * (TAU * 220.0 * t).sin()
                + 0.30 * (TAU * 660.0 * t).sin()
                + 0.15 * (TAU * 1500.0 * t).sin();
            raw.push(s as f32);
        }
        let current = measure_k_weighted_lufs(&raw, rate).unwrap();
        let scale = 10_f32.powf((target_lufs - current) / 20.0);
        for s in &mut raw {
            *s *= scale;
        }
        raw
    }

    fn deterministic_noise(len: usize, amp: f32) -> Vec<f32> {
        let mut state = 0xfeed_face_cafe_babe_u64;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let unit = ((state >> 33) as f32 / (u32::MAX as f32 * 0.5)) - 1.0;
            out.push(unit * amp);
        }
        out
    }

    #[test]
    fn send_bound_and_config_validation() {
        assert_send::<LoudnessNormalizer>();

        let norm = LoudnessNormalizer::new(LoudnessConfig::default()).unwrap();
        assert_eq!(norm.config().sample_rate, SampleRate::Hz24000);
        assert_eq!(norm.current_gain_db(), 0.0);
        assert_eq!(norm.estimated_lufs(), None);

        let bad_configs = [
            LoudnessConfig {
                target_lufs: f32::NAN,
                ..Default::default()
            },
            LoudnessConfig {
                target_lufs: -40.1,
                ..Default::default()
            },
            LoudnessConfig {
                target_lufs: -4.9,
                ..Default::default()
            },
            LoudnessConfig {
                gate_lufs: f32::NEG_INFINITY,
                ..Default::default()
            },
            LoudnessConfig {
                gate_lufs: -80.1,
                ..Default::default()
            },
            LoudnessConfig {
                gate_lufs: -9.9,
                ..Default::default()
            },
            LoudnessConfig {
                target_lufs: -18.0,
                gate_lufs: -18.0,
                ..Default::default()
            },
            LoudnessConfig {
                target_lufs: -20.0,
                gate_lufs: -15.0,
                ..Default::default()
            },
            LoudnessConfig {
                max_gain_db: -0.1,
                ..Default::default()
            },
            LoudnessConfig {
                max_gain_db: 24.1,
                ..Default::default()
            },
            LoudnessConfig {
                min_gain_db: -24.1,
                ..Default::default()
            },
            LoudnessConfig {
                min_gain_db: 0.1,
                ..Default::default()
            },
            LoudnessConfig {
                attack_ms: 0.5,
                ..Default::default()
            },
            LoudnessConfig {
                attack_ms: 5000.1,
                ..Default::default()
            },
            LoudnessConfig {
                release_ms: 0.5,
                ..Default::default()
            },
            LoudnessConfig {
                release_ms: f32::NAN,
                ..Default::default()
            },
        ];

        for cfg in bad_configs {
            let err = LoudnessNormalizer::new(cfg).err();
            assert!(
                matches!(err, Some(HopflowError::InvalidLoudnessConfig(_))),
                "expected InvalidLoudnessConfig for {cfg:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn k_weighting_frequency_response_matches_bs1770_across_all_sample_rates() {
        let probe_freqs = [100.0_f64, 1000.0, 4000.0];

        for rate in SampleRate::ALL {
            let fs = f64::from(rate.as_hz());
            let total_len = (1.0 * fs) as usize;
            let steady_start = total_len / 2;

            for &freq in &probe_freqs {
                let mut filter = KWeightingFilter::new(rate);
                let mut in_sq = 0.0_f64;
                let mut out_sq = 0.0_f64;

                for n in 0..total_len {
                    let x = (TAU * freq * n as f64 / fs).sin();
                    let y = filter.process(x);
                    if n >= steady_start {
                        in_sq += x * x;
                        out_sq += y * y;
                    }
                }

                let measured_db = 10.0 * (out_sq / in_sq).log10();
                let expected_db = bs1770_analog_response_db(freq);
                let err_db = (measured_db - expected_db).abs();
                assert!(
                    err_db < 0.3,
                    "K-weighting mismatch at {rate} / {freq} Hz: measured={measured_db:.3} dB, expected={expected_db:.3} dB, err={err_db:.3} dB"
                );
            }
        }
    }

    #[test]
    fn loudness_converges_from_minus30_and_minus8_to_minus18_lufs() {
        let rate = SampleRate::Hz24000;
        let cfg = LoudnessConfig {
            sample_rate: rate,
            target_lufs: -18.0,
            ..Default::default()
        };

        let mut quiet = speech_like_signal(2.0, rate, -30.0);
        let mut loud = speech_like_signal(2.0, rate, -8.0);

        let mut norm_quiet = LoudnessNormalizer::new(cfg).unwrap();
        norm_quiet.process_in_place(&mut quiet);

        let mut norm_loud = LoudnessNormalizer::new(cfg).unwrap();
        norm_loud.process_in_place(&mut loud);

        let steady_start = rate.as_hz() as usize;
        let quiet_out_lufs = measure_k_weighted_lufs(&quiet[steady_start..], rate).unwrap();
        let loud_out_lufs = measure_k_weighted_lufs(&loud[steady_start..], rate).unwrap();

        assert!(
            (quiet_out_lufs - (-18.0)).abs() <= 1.5,
            "quiet steady-state {quiet_out_lufs:.2} LUFS not within 1.5 LU of -18.0"
        );
        assert!(
            (loud_out_lufs - (-18.0)).abs() <= 1.5,
            "loud steady-state {loud_out_lufs:.2} LUFS not within 1.5 LU of -18.0"
        );
        assert!(
            (quiet_out_lufs - loud_out_lufs).abs() <= 2.0,
            "steady-state spread {:.2} LU exceeded 2.0 LU (quiet={quiet_out_lufs:.2}, loud={loud_out_lufs:.2})",
            (quiet_out_lufs - loud_out_lufs).abs()
        );
    }

    #[test]
    fn silence_gate_freezes_gain_during_500ms_pause() {
        let rate = SampleRate::Hz24000;
        for &speech_lufs in &[-30.0_f32, -18.0, -8.0] {
            let mut norm = LoudnessNormalizer::new(LoudnessConfig {
                sample_rate: rate,
                target_lufs: -18.0,
                gate_lufs: -50.0,
                ..Default::default()
            })
            .unwrap();

            let mut speech = speech_like_signal(1.2, rate, speech_lufs);
            norm.process_in_place(&mut speech);
            let gain_before_pause_db = norm.current_gain_db();

            let pause_len = (0.500 * rate.as_hz() as f32) as usize;
            let pause_amp = 10_f32.powf(-65.0 / 20.0);
            let mut pause = deterministic_noise(pause_len, pause_amp);
            norm.process_in_place(&mut pause);
            let gain_after_pause_db = norm.current_gain_db();

            let drift_db = (gain_after_pause_db - gain_before_pause_db).abs();
            assert!(
                drift_db < 0.5,
                "gain drifted {drift_db:.3} dB during 500 ms pause after {speech_lufs} LUFS speech (before={gain_before_pause_db:.3}, after={gain_after_pause_db:.3})"
            );
        }
    }

    #[test]
    fn peak_safety_with_soft_limiter_on_loud_transient_burst() {
        let rate = SampleRate::Hz24000;
        let mut norm = LoudnessNormalizer::new(LoudnessConfig {
            sample_rate: rate,
            target_lufs: -18.0,
            max_gain_db: 12.0,
            ..Default::default()
        })
        .unwrap();

        let mut buf = speech_like_signal(1.0, rate, -30.0);
        let burst_len = 240;
        buf.extend((0..burst_len).map(|i| if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 }));

        norm.process_in_place(&mut buf);
        soft_limit_in_place(&mut buf, DEFAULT_EGRESS_LIMITER_THRESHOLD);

        let max_peak = buf.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        assert!(
            max_peak <= DEFAULT_EGRESS_LIMITER_THRESHOLD + 1e-6,
            "peak {max_peak} exceeded soft_limit_threshold {DEFAULT_EGRESS_LIMITER_THRESHOLD}"
        );
    }

    #[test]
    fn reset_restores_initial_state_and_produces_deterministic_output() {
        let rate = SampleRate::Hz24000;
        let mut norm = LoudnessNormalizer::new(LoudnessConfig {
            sample_rate: rate,
            ..Default::default()
        })
        .unwrap();

        let original = speech_like_signal(0.8, rate, -26.0);
        let mut first = original.clone();
        norm.process_in_place(&mut first);
        assert!(norm.estimated_lufs().is_some());
        assert!(norm.current_gain_db().abs() > 1.0);

        norm.reset();
        assert_eq!(norm.current_gain_db(), 0.0);
        assert_eq!(norm.estimated_lufs(), None);

        let mut second = original;
        norm.process_in_place(&mut second);
        assert_eq!(first, second);

        assert_eq!(measure_k_weighted_lufs(&[], rate), None);
        assert_eq!(measure_k_weighted_lufs(&[0.0; 256], rate), None);
    }
}
