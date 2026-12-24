//! Streaming leading-silence trimmer for low-TTFA TTS egress.
//!
//! Drops leading near-silence at the start of an utterance while retaining a
//! short pre-onset margin (`keep_ms`) and applying a 2 ms half-Hann onset
//! fade-in whenever samples were dropped. Once onset is detected (or
//! `max_trim_ms` is reached), subsequent chunks pass through zero-copy.

use std::f32::consts::PI;

use crate::dsp::DcBlocker;
use crate::types::{HopflowError, SampleRate};

const RMS_WINDOW_MS: f64 = 5.0;
const ONSET_FADE_IN_MS: f64 = 2.0;

/// Configuration for [`LeadingSilenceTrimmer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeadingSilenceConfig {
    /// Audio sample rate.
    pub sample_rate: SampleRate,
    /// Onset RMS detection threshold in dBFS, within `[-90.0, 0.0]`.
    pub threshold_db: f32,
    /// Maximum leading silence duration to drop in milliseconds, within `[0.0, 5000.0]`.
    pub max_trim_ms: f32,
    /// Pre-onset audio margin retained in the circular buffer in milliseconds, within `[0.0, 100.0]`.
    pub keep_ms: f32,
}

impl Default for LeadingSilenceConfig {
    fn default() -> Self {
        Self {
            sample_rate: SampleRate::Hz24000,
            threshold_db: -45.0,
            max_trim_ms: 300.0,
            keep_ms: 10.0,
        }
    }
}

impl LeadingSilenceConfig {
    pub(crate) fn validate(&self) -> Result<(), HopflowError> {
        if !self.threshold_db.is_finite() || !(-90.0..=0.0).contains(&self.threshold_db) {
            return Err(HopflowError::InvalidTrimmerConfig(
                "threshold_db must be finite and within [-90.0, 0.0]",
            ));
        }
        if !self.max_trim_ms.is_finite() || !(0.0..=5000.0).contains(&self.max_trim_ms) {
            return Err(HopflowError::InvalidTrimmerConfig(
                "max_trim_ms must be finite and within [0.0, 5000.0]",
            ));
        }
        if !self.keep_ms.is_finite() || !(0.0..=100.0).contains(&self.keep_ms) {
            return Err(HopflowError::InvalidTrimmerConfig(
                "keep_ms must be finite and within [0.0, 100.0]",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrimmerState {
    Trimming,
    FadingIn { pos: usize, len: usize },
    Active,
}

/// Stateful streaming leading-silence trimmer with zero hot-path allocations.
pub struct LeadingSilenceTrimmer {
    config: LeadingSilenceConfig,
    state: TrimmerState,
    keep_samples: usize,
    max_trim_samples: usize,
    fade_in_samples: usize,
    rms_window_samples: usize,
    threshold_amp_sq: f64,
    keep_ring: Vec<f32>,
    keep_write: usize,
    keep_len: usize,
    rms_ring: Vec<f64>,
    rms_pos: usize,
    rms_len: usize,
    sum_sq: f64,
    detector_dc: DcBlocker,
    dc_offset: Option<f32>,
    trimmed_samples: usize,
}

impl LeadingSilenceTrimmer {
    /// Validates `config` and pre-allocates the pre-onset and energy rings.
    pub fn new(config: LeadingSilenceConfig) -> Result<Self, HopflowError> {
        config.validate()?;

        let rate = f64::from(config.sample_rate.as_hz());
        let keep_samples = (f64::from(config.keep_ms) * rate / 1000.0).round() as usize;
        let max_trim_samples = (f64::from(config.max_trim_ms) * rate / 1000.0).round() as usize;
        let rms_window_samples = (RMS_WINDOW_MS * rate / 1000.0).round().max(1.0) as usize;
        let fade_in_samples = (ONSET_FADE_IN_MS * rate / 1000.0).round().max(1.0) as usize;
        let threshold_amp = 10_f64.powf(f64::from(config.threshold_db) / 20.0);

        Ok(Self {
            config,
            state: TrimmerState::Trimming,
            keep_samples,
            max_trim_samples,
            fade_in_samples,
            rms_window_samples,
            threshold_amp_sq: threshold_amp * threshold_amp,
            keep_ring: vec![0.0; keep_samples],
            keep_write: 0,
            keep_len: 0,
            rms_ring: vec![0.0; rms_window_samples],
            rms_pos: 0,
            rms_len: 0,
            sum_sq: 0.0,
            detector_dc: DcBlocker::new(config.sample_rate),
            dc_offset: None,
            trimmed_samples: 0,
        })
    }

    /// Processes a chunk of audio, returning either a direct zero-copy slice of
    /// `chunk` (once active or when no silence was trimmed) or a slice backed by
    /// the caller-owned `scratch` buffer.
    pub fn process_into<'a>(&mut self, chunk: &'a [f32], scratch: &'a mut Vec<f32>) -> &'a [f32] {
        match self.state {
            TrimmerState::Active => chunk,
            TrimmerState::FadingIn { pos, len } => {
                if chunk.is_empty() {
                    return &[];
                }
                scratch.clear();
                scratch.extend_from_slice(chunk);
                let remaining = len - pos;
                let n = scratch.len().min(remaining);
                for (i, sample) in scratch[..n].iter_mut().enumerate() {
                    *sample *= half_hann_fade_in(pos + i, len);
                }
                let next_pos = pos + n;
                self.state = if next_pos >= len {
                    TrimmerState::Active
                } else {
                    TrimmerState::FadingIn { pos: next_pos, len }
                };
                scratch.as_slice()
            }
            TrimmerState::Trimming => {
                if chunk.is_empty() {
                    return &[];
                }
                if self.max_trim_samples == 0 {
                    self.state = TrimmerState::Active;
                    return chunk;
                }

                let keep_len_before_chunk = self.keep_len;
                for (idx, &sample) in chunk.iter().enumerate() {
                    let offset = *self.dc_offset.get_or_insert(sample);
                    let hp = self.detector_dc.process_sample(sample - offset);
                    let sq = f64::from(hp) * f64::from(hp);

                    let old_sq = self.rms_ring[self.rms_pos];
                    self.rms_ring[self.rms_pos] = sq;
                    self.rms_pos = (self.rms_pos + 1) % self.rms_window_samples;
                    self.rms_len = (self.rms_len + 1).min(self.rms_window_samples);
                    self.sum_sq = (self.sum_sq - old_sq + sq).max(0.0);
                    let mean_sq = self.sum_sq / self.rms_len as f64;

                    if mean_sq >= self.threshold_amp_sq {
                        return self.activate_at(chunk, idx, keep_len_before_chunk, scratch);
                    }

                    self.push_keep(sample);
                    if self.trimmed_samples >= self.max_trim_samples {
                        return self.activate_at(chunk, idx + 1, keep_len_before_chunk, scratch);
                    }
                }

                &[]
            }
        }
    }

    /// Finalizes the trimmer at end-of-stream without emitting buffered silence.
    ///
    /// If the stream remained in `Trimming`, any silence still held in the
    /// pre-onset ring is discarded and accounted for in [`Self::trimmed_samples`].
    pub fn finish_eos(&mut self) {
        if self.state == TrimmerState::Trimming {
            self.trimmed_samples += self.keep_len;
            self.keep_len = 0;
            self.keep_write = 0;
            self.rms_ring.fill(0.0);
            self.rms_pos = 0;
            self.rms_len = 0;
            self.sum_sq = 0.0;
            self.detector_dc.reset();
            self.dc_offset = None;
        }
    }

    /// Re-arms the trimmer for a new utterance while keeping all allocations.
    pub fn reset(&mut self) {
        self.state = TrimmerState::Trimming;
        self.keep_write = 0;
        self.keep_len = 0;
        self.rms_ring.fill(0.0);
        self.rms_pos = 0;
        self.rms_len = 0;
        self.sum_sq = 0.0;
        self.detector_dc.reset();
        self.dc_offset = None;
        self.trimmed_samples = 0;
    }

    /// Total number of leading silent samples dropped in the current utterance.
    #[must_use]
    pub const fn trimmed_samples(&self) -> usize {
        self.trimmed_samples
    }

    /// Total leading silence dropped in milliseconds for the current utterance.
    #[must_use]
    pub fn trimmed_ms(&self) -> f64 {
        self.trimmed_samples as f64 * 1000.0 / f64::from(self.config.sample_rate.as_hz())
    }

    /// Returns `true` once onset has been detected (or `max_trim_ms` reached).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        !matches!(self.state, TrimmerState::Trimming)
    }

    /// Returns the validated configuration.
    #[must_use]
    pub const fn config(&self) -> &LeadingSilenceConfig {
        &self.config
    }

    #[inline]
    fn push_keep(&mut self, sample: f32) {
        if self.keep_samples == 0 {
            self.trimmed_samples += 1;
        } else if self.keep_len < self.keep_samples {
            self.keep_ring[self.keep_write] = sample;
            self.keep_write = (self.keep_write + 1) % self.keep_samples;
            self.keep_len += 1;
        } else {
            self.keep_ring[self.keep_write] = sample;
            self.keep_write = (self.keep_write + 1) % self.keep_samples;
            self.trimmed_samples += 1;
        }
    }

    fn activate_at<'a>(
        &mut self,
        chunk: &'a [f32],
        tail_start: usize,
        keep_len_before_chunk: usize,
        scratch: &'a mut Vec<f32>,
    ) -> &'a [f32] {
        if self.trimmed_samples == 0 {
            self.state = TrimmerState::Active;
            if keep_len_before_chunk == 0 {
                self.keep_len = 0;
                self.keep_write = 0;
                return chunk;
            }
            scratch.clear();
            self.drain_keep_into(scratch);
            scratch.extend_from_slice(&chunk[tail_start..]);
            return scratch.as_slice();
        }

        scratch.clear();
        self.drain_keep_into(scratch);
        scratch.extend_from_slice(&chunk[tail_start..]);

        let fade_len = self.fade_in_samples;
        let n = scratch.len().min(fade_len);
        for (i, sample) in scratch[..n].iter_mut().enumerate() {
            *sample *= half_hann_fade_in(i, fade_len);
        }
        self.state = if n >= fade_len {
            TrimmerState::Active
        } else {
            TrimmerState::FadingIn {
                pos: n,
                len: fade_len,
            }
        };
        scratch.as_slice()
    }

    fn drain_keep_into(&mut self, out: &mut Vec<f32>) {
        if self.keep_len == 0 {
            return;
        }
        if self.keep_len < self.keep_samples {
            out.extend_from_slice(&self.keep_ring[..self.keep_len]);
        } else {
            out.extend_from_slice(&self.keep_ring[self.keep_write..self.keep_samples]);
            out.extend_from_slice(&self.keep_ring[..self.keep_write]);
        }
        self.keep_len = 0;
        self.keep_write = 0;
    }
}

#[inline]
fn half_hann_fade_in(index: usize, len: usize) -> f32 {
    if len <= 1 || index == 0 {
        return 0.0;
    }
    if index + 1 >= len {
        return 1.0;
    }
    let t = index as f32 / (len - 1) as f32;
    0.5 * (1.0 - (PI * t).cos())
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;

    fn assert_send<T: Send>() {}

    fn deterministic_noise(len: usize, amp: f32) -> Vec<f32> {
        let mut state = 0x1234_5678_9abc_def0_u64;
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

    fn sine_wave(len: usize, freq_hz: f32, amp: f32, rate: SampleRate) -> Vec<f32> {
        let sr = rate.as_hz() as f32;
        (0..len)
            .map(|n| amp * (TAU * freq_hz * n as f32 / sr).sin())
            .collect()
    }

    #[test]
    fn send_bound_and_config_validation() {
        assert_send::<LeadingSilenceTrimmer>();

        let valid = LeadingSilenceTrimmer::new(LeadingSilenceConfig::default()).unwrap();
        assert_eq!(valid.config().sample_rate, SampleRate::Hz24000);
        assert!(!valid.is_active());
        assert_eq!(valid.trimmed_samples(), 0);

        let bad_configs = [
            LeadingSilenceConfig {
                threshold_db: f32::NAN,
                ..Default::default()
            },
            LeadingSilenceConfig {
                threshold_db: -90.1,
                ..Default::default()
            },
            LeadingSilenceConfig {
                threshold_db: 0.1,
                ..Default::default()
            },
            LeadingSilenceConfig {
                max_trim_ms: f32::INFINITY,
                ..Default::default()
            },
            LeadingSilenceConfig {
                max_trim_ms: -1.0,
                ..Default::default()
            },
            LeadingSilenceConfig {
                max_trim_ms: 5000.1,
                ..Default::default()
            },
            LeadingSilenceConfig {
                keep_ms: f32::NAN,
                ..Default::default()
            },
            LeadingSilenceConfig {
                keep_ms: -0.5,
                ..Default::default()
            },
            LeadingSilenceConfig {
                keep_ms: 100.1,
                ..Default::default()
            },
        ];

        for cfg in bad_configs {
            let err = LeadingSilenceTrimmer::new(cfg).err();
            assert!(
                matches!(err, Some(HopflowError::InvalidTrimmerConfig(_))),
                "expected InvalidTrimmerConfig for {cfg:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn trims_120ms_leading_silence_with_click_free_fade_in() {
        let rate = SampleRate::Hz24000;
        let cfg = LeadingSilenceConfig {
            sample_rate: rate,
            threshold_db: -45.0,
            max_trim_ms: 300.0,
            keep_ms: 10.0,
        };
        let mut trimmer = LeadingSilenceTrimmer::new(cfg).unwrap();

        let silence_len = (0.120 * rate.as_hz() as f32) as usize;
        let speech_len = (0.100 * rate.as_hz() as f32) as usize;
        let mut input = deterministic_noise(silence_len, 1e-3);
        input.extend(sine_wave(speech_len, 440.0, 0.5, rate));

        let mut scratch = Vec::new();
        let out = trimmer.process_into(&input, &mut scratch).to_vec();

        assert!(trimmer.is_active());
        assert!(
            (trimmer.trimmed_ms() - 110.0).abs() <= 5.0,
            "expected ~110 ms trimmed, got {:.2} ms",
            trimmer.trimmed_ms()
        );

        let speech_start_in_out = out
            .iter()
            .position(|&s| s.abs() > 0.05)
            .expect("speech onset should appear in trimmed output");
        let remaining_silence_ms = speech_start_in_out as f64 * 1000.0 / f64::from(rate.as_hz());
        assert!(
            remaining_silence_ms <= f64::from(cfg.keep_ms) + 5.0,
            "remaining leading silence {remaining_silence_ms:.2} ms exceeded keep_ms + 5 ms"
        );
        assert!(
            out[0].abs() < 0.01,
            "first emitted sample should fade in smoothly, got {}",
            out[0]
        );
        assert_eq!(out.len() + trimmer.trimmed_samples(), input.len());

        let tail_chunk = sine_wave(480, 440.0, 0.5, rate);
        let tail_out = trimmer.process_into(&tail_chunk, &mut scratch);
        assert!(std::ptr::eq(tail_out.as_ptr(), tail_chunk.as_ptr()));
    }

    #[test]
    fn dc_biased_silence_does_not_falsely_trigger_onset() {
        let rate = SampleRate::Hz24000;
        let cfg = LeadingSilenceConfig {
            sample_rate: rate,
            threshold_db: -45.0,
            max_trim_ms: 300.0,
            keep_ms: 10.0,
        };
        let mut trimmer = LeadingSilenceTrimmer::new(cfg).unwrap();

        let silence_len = (0.120 * rate.as_hz() as f32) as usize;
        let mut input: Vec<f32> = deterministic_noise(silence_len, 5e-4)
            .into_iter()
            .map(|s| s + 0.15)
            .collect();
        input.extend(
            sine_wave(2_400, 440.0, 0.4, rate)
                .into_iter()
                .map(|s| s + 0.15),
        );

        let mut scratch = Vec::new();
        let out = trimmer.process_into(&input, &mut scratch).to_vec();
        assert!(trimmer.is_active());
        assert!(
            trimmer.trimmed_ms() >= 105.0,
            "DC bias caused early trigger: trimmed {:.2} ms",
            trimmer.trimmed_ms()
        );
        assert!(out[0].abs() < 0.01);
        let fade_samples = (0.002 * rate.as_hz() as f32).round() as usize;
        let src_offset = trimmer.trimmed_samples();
        assert_eq!(out[fade_samples..], input[src_offset + fade_samples..]);
    }

    #[test]
    fn zero_leading_silence_is_bit_identical() {
        let rate = SampleRate::Hz24000;
        let mut trimmer = LeadingSilenceTrimmer::new(LeadingSilenceConfig {
            sample_rate: rate,
            ..Default::default()
        })
        .unwrap();

        let speech = sine_wave(2_400, 440.0, 0.5, rate);
        let mut scratch = Vec::new();
        let out = trimmer.process_into(&speech, &mut scratch);

        assert!(trimmer.is_active());
        assert_eq!(trimmer.trimmed_samples(), 0);
        assert_eq!(out, speech.as_slice());
        assert!(std::ptr::eq(out.as_ptr(), speech.as_ptr()));
    }

    #[test]
    fn cross_chunk_leading_silence_and_fade_in_seamlessly_trim() {
        let rate = SampleRate::Hz24000;
        let mut trimmer = LeadingSilenceTrimmer::new(LeadingSilenceConfig {
            sample_rate: rate,
            threshold_db: -45.0,
            max_trim_ms: 300.0,
            keep_ms: 10.0,
        })
        .unwrap();

        let chunk0 = deterministic_noise((0.080 * rate.as_hz() as f32) as usize, 1e-3);
        let mut chunk1 = deterministic_noise((0.040 * rate.as_hz() as f32) as usize, 1e-3);
        chunk1.extend(sine_wave(2_400, 440.0, 0.5, rate));

        let mut scratch = Vec::new();
        let out0 = trimmer.process_into(&chunk0, &mut scratch).to_vec();
        assert!(out0.is_empty());
        assert!(!trimmer.is_active());

        let out1 = trimmer.process_into(&chunk1, &mut scratch).to_vec();
        assert!(trimmer.is_active());
        assert!(
            (trimmer.trimmed_ms() - 110.0).abs() <= 5.0,
            "expected ~110 ms trimmed across chunks, got {:.2} ms",
            trimmer.trimmed_ms()
        );
        assert!(out1[0].abs() < 0.01);
        assert_eq!(
            out1.len() + trimmer.trimmed_samples(),
            chunk0.len() + chunk1.len()
        );
    }

    #[test]
    fn all_silence_respects_max_trim_ms_and_eos() {
        let rate = SampleRate::Hz24000;
        let cfg = LeadingSilenceConfig {
            sample_rate: rate,
            threshold_db: -45.0,
            max_trim_ms: 300.0,
            keep_ms: 10.0,
        };
        let mut trimmer = LeadingSilenceTrimmer::new(cfg).unwrap();
        let mut scratch = Vec::new();

        let long_silence = deterministic_noise((0.400 * rate.as_hz() as f32) as usize, 1e-4);
        let mut emitted = Vec::new();
        for chunk in long_silence.chunks(480) {
            emitted.extend_from_slice(trimmer.process_into(chunk, &mut scratch));
        }
        assert!(trimmer.is_active());
        assert!((trimmer.trimmed_ms() - 300.0).abs() < 1e-6);
        assert_eq!(
            emitted.len() + trimmer.trimmed_samples(),
            long_silence.len()
        );

        trimmer.reset();
        let short_silence = deterministic_noise((0.100 * rate.as_hz() as f32) as usize, 1e-4);
        let out = trimmer.process_into(&short_silence, &mut scratch);
        assert!(out.is_empty());
        assert!(!trimmer.is_active());
        trimmer.finish_eos();
        assert_eq!(trimmer.trimmed_samples(), short_silence.len());
        assert!(!trimmer.is_active());
        trimmer.finish_eos();
        assert_eq!(trimmer.trimmed_samples(), short_silence.len());
    }

    #[test]
    fn reset_produces_deterministic_identical_output() {
        let rate = SampleRate::Hz24000;
        let mut trimmer = LeadingSilenceTrimmer::new(LeadingSilenceConfig {
            sample_rate: rate,
            ..Default::default()
        })
        .unwrap();

        let mut stream = deterministic_noise((0.120 * rate.as_hz() as f32) as usize, 1e-3);
        stream.extend(sine_wave(4_800, 440.0, 0.4, rate));

        let run = |t: &mut LeadingSilenceTrimmer| -> (Vec<f32>, usize) {
            let mut scratch = Vec::new();
            let mut out = Vec::new();
            for chunk in stream.chunks(480) {
                out.extend_from_slice(t.process_into(chunk, &mut scratch));
            }
            (out, t.trimmed_samples())
        };

        let (first_out, first_trimmed) = run(&mut trimmer);
        trimmer.reset();
        assert!(!trimmer.is_active());
        assert_eq!(trimmer.trimmed_samples(), 0);
        let (second_out, second_trimmed) = run(&mut trimmer);

        assert_eq!(first_out, second_out);
        assert_eq!(first_trimmed, second_trimmed);
    }

    #[test]
    fn fade_in_across_small_chunks_matches_single_chunk_output() {
        let rate = SampleRate::Hz24000;
        let cfg = LeadingSilenceConfig {
            sample_rate: rate,
            threshold_db: -45.0,
            max_trim_ms: 300.0,
            keep_ms: 0.0,
        };

        let mut stream = deterministic_noise((0.060 * rate.as_hz() as f32) as usize, 1e-4);
        stream.extend(sine_wave(1_200, 440.0, 0.5, rate));

        let mut whole_trimmer = LeadingSilenceTrimmer::new(cfg).unwrap();
        let mut scratch = Vec::new();
        let whole_out = whole_trimmer.process_into(&stream, &mut scratch).to_vec();

        let mut chunked_trimmer = LeadingSilenceTrimmer::new(cfg).unwrap();
        let mut chunked_out = Vec::new();
        for chunk in stream.chunks(16) {
            chunked_out.extend_from_slice(chunked_trimmer.process_into(chunk, &mut scratch));
        }

        assert_eq!(
            chunked_trimmer.trimmed_samples(),
            whole_trimmer.trimmed_samples()
        );
        assert_eq!(chunked_out, whole_out);
        assert!(chunked_out[0].abs() < 0.01);
    }
}
