//! Streaming TTS egress pipeline: optional leading-silence trimming, two-stage
//! low-TTFA crossfading, DC removal, optional BS.1770-4 loudness normalization,
//! soft limiting, EOS tail fade-out, and lock-free SPSC jitter buffer framing.

use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

use crate::dsp::{
    soft_limit_in_place, CrossfadeWindow, DcBlocker, DEFAULT_EGRESS_LIMITER_THRESHOLD,
};
use crate::loudness::{LoudnessConfig, LoudnessNormalizer};
use crate::trimmer::{LeadingSilenceConfig, LeadingSilenceTrimmer};
use crate::types::{HopflowError, SampleRate};

const MAX_DURATION_MS: f32 = 60_000.0;

/// Configuration for [`EgressPipeline`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EgressConfig {
    /// Output sample rate.
    pub sample_rate: SampleRate,
    /// Overlap-add crossfade duration in milliseconds (`0.0` disables crossfading).
    pub crossfade_ms: f32,
    /// Crossfade envelope shape.
    pub window: CrossfadeWindow,
    /// Whether to apply quadratic soft-knee limiting before emission.
    pub soft_limit: bool,
    /// Soft-limiter threshold in `(0.0, 1.0]`.
    pub soft_limit_threshold: f32,
    /// Whether to apply the 1st-order DC-blocking high-pass filter.
    pub dc_block: bool,
    /// Optional fixed output frame duration in milliseconds (`None` emits immediately).
    pub frame_ms: Option<f32>,
    /// Lock-free SPSC jitter buffer capacity in milliseconds.
    pub jitter_capacity_ms: f32,
    /// Whether to trim utterance-leading silence before crossfading.
    pub trim_leading_silence: bool,
    /// Leading-silence onset RMS threshold in dBFS, within `[-90.0, 0.0]`.
    pub leading_silence_threshold_db: f32,
    /// Maximum leading silence duration to trim in milliseconds, within `[0.0, 5000.0]`.
    pub max_leading_trim_ms: f32,
    /// Pre-onset audio margin retained in milliseconds, within `[0.0, 100.0]`.
    pub leading_trim_keep_ms: f32,
    /// Optional target loudness in LUFS (`[-40.0, -5.0]`); `None` disables loudness normalization.
    pub target_lufs: Option<f32>,
    /// Silence gate threshold for loudness normalization in LUFS, within `[-80.0, -10.0]`.
    pub loudness_gate_lufs: f32,
    /// Maximum positive boost gain for loudness normalization in dB, within `[0.0, 24.0]`.
    pub loudness_max_gain_db: f32,
    /// Minimum attenuation gain for loudness normalization in dB, within `[-24.0, 0.0]`.
    pub loudness_min_gain_db: f32,
    /// Loudness attenuation smoothing time constant in milliseconds, within `[1.0, 5000.0]`.
    pub loudness_attack_ms: f32,
    /// Loudness boost smoothing time constant in milliseconds, within `[1.0, 5000.0]`.
    pub loudness_release_ms: f32,
}

impl Default for EgressConfig {
    fn default() -> Self {
        Self {
            sample_rate: SampleRate::Hz24000,
            crossfade_ms: 10.0,
            window: CrossfadeWindow::Hann,
            soft_limit: true,
            soft_limit_threshold: DEFAULT_EGRESS_LIMITER_THRESHOLD,
            dc_block: true,
            frame_ms: Some(20.0),
            jitter_capacity_ms: 1000.0,
            trim_leading_silence: false,
            leading_silence_threshold_db: -45.0,
            max_leading_trim_ms: 300.0,
            leading_trim_keep_ms: 10.0,
            target_lufs: None,
            loudness_gate_lufs: -50.0,
            loudness_max_gain_db: 12.0,
            loudness_min_gain_db: -12.0,
            loudness_attack_ms: 20.0,
            loudness_release_ms: 200.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EgressState {
    Idle,
    Streaming,
    Flushed,
}

struct Crossfader {
    crossfade_samples: usize,
    window: CrossfadeWindow,
    fade_out: Vec<f32>,
    fade_in: Vec<f32>,
    tail: Vec<f32>,
}

impl Crossfader {
    fn new(crossfade_samples: usize, window: CrossfadeWindow) -> Self {
        let (fade_out, fade_in) = window.weights(crossfade_samples);
        Self {
            crossfade_samples,
            window,
            fade_out,
            fade_in,
            tail: Vec::with_capacity(crossfade_samples),
        }
    }

    fn reset(&mut self) {
        self.tail.clear();
    }

    fn stage_chunk(&mut self, chunk: &[f32], stage_buf: &mut Vec<f32>) {
        let cf = self.crossfade_samples;
        if cf == 0 {
            stage_buf.extend_from_slice(chunk);
            return;
        }

        if self.tail.is_empty() {
            if chunk.len() > cf {
                let split = chunk.len() - cf;
                stage_buf.extend_from_slice(&chunk[..split]);
                self.tail.extend_from_slice(&chunk[split..]);
            } else {
                self.tail.extend_from_slice(chunk);
            }
            return;
        }

        let tail_len = self.tail.len();
        if chunk.len() >= tail_len {
            self.blend_into_stage(0, &chunk[..tail_len], stage_buf);
            self.tail.clear();

            let rest = &chunk[tail_len..];
            if rest.len() > cf {
                let split = rest.len() - cf;
                stage_buf.extend_from_slice(&rest[..split]);
                self.tail.extend_from_slice(&rest[split..]);
            } else {
                self.tail.extend_from_slice(rest);
            }
        } else {
            let keep = tail_len - chunk.len();
            stage_buf.extend_from_slice(&self.tail[..keep]);
            self.blend_into_stage(keep, chunk, stage_buf);
            self.tail.clear();
        }
    }

    fn blend_into_stage(&self, tail_offset: usize, new_head: &[f32], stage_buf: &mut Vec<f32>) {
        let tail_slice = &self.tail[tail_offset..];
        let ov = tail_slice.len();
        debug_assert_eq!(ov, new_head.len());

        stage_buf.reserve(ov);
        if ov == self.crossfade_samples {
            for i in 0..ov {
                stage_buf.push(tail_slice[i] * self.fade_out[i] + new_head[i] * self.fade_in[i]);
            }
        } else {
            let window = self.window;
            for i in 0..ov {
                let (w_out, w_in) = window.weight_at(i, ov);
                stage_buf.push(tail_slice[i] * w_out + new_head[i] * w_in);
            }
        }
    }

    fn stage_eos_fade_out(&mut self, stage_buf: &mut Vec<f32>) {
        if self.tail.is_empty() {
            return;
        }
        let len = self.tail.len();
        stage_buf.reserve(len);
        if len == self.crossfade_samples {
            for i in 0..len {
                stage_buf.push(self.tail[i] * self.fade_out[i]);
            }
        } else {
            let window = self.window;
            for i in 0..len {
                let (w_out, _) = window.weight_at(i, len);
                stage_buf.push(self.tail[i] * w_out);
            }
        }
        self.tail.clear();
    }
}

/// Stateful streaming TTS egress post-processing and stitching pipeline.
pub struct EgressPipeline {
    config: EgressConfig,
    frame_samples: Option<usize>,
    trimmer: Option<LeadingSilenceTrimmer>,
    trim_scratch: Vec<f32>,
    crossfader: Crossfader,
    stage_buf: Vec<f32>,
    prod: HeapProd<f32>,
    cons: HeapCons<f32>,
    out_buf: Vec<f32>,
    dc_blocker: DcBlocker,
    loudness: Option<LoudnessNormalizer>,
    state: EgressState,
}

impl EgressPipeline {
    /// Validates `config` and pre-allocates all crossfade tables and jitter buffers.
    pub fn new(config: EgressConfig) -> Result<Self, HopflowError> {
        if !config.crossfade_ms.is_finite()
            || config.crossfade_ms < 0.0
            || config.crossfade_ms > MAX_DURATION_MS
        {
            return Err(HopflowError::InvalidCrossfadeMs);
        }

        if !config.soft_limit_threshold.is_finite()
            || config.soft_limit_threshold <= 0.0
            || config.soft_limit_threshold > 1.0
        {
            return Err(HopflowError::InvalidLimiterThreshold);
        }

        let rate_hz = config.sample_rate.as_hz() as f32;
        let crossfade_samples = (config.crossfade_ms * rate_hz / 1000.0).round() as usize;

        let frame_samples = match config.frame_ms {
            Some(ms) => {
                if !ms.is_finite() || ms <= 0.0 || ms > MAX_DURATION_MS {
                    return Err(HopflowError::InvalidFrameMs);
                }
                let samples = (ms * rate_hz / 1000.0).round() as usize;
                if samples == 0 {
                    return Err(HopflowError::InvalidFrameMs);
                }
                Some(samples)
            }
            None => None,
        };

        if !config.jitter_capacity_ms.is_finite()
            || config.jitter_capacity_ms <= 0.0
            || config.jitter_capacity_ms > MAX_DURATION_MS
        {
            return Err(HopflowError::InvalidJitterCapacityMs);
        }
        let jitter_capacity = (config.jitter_capacity_ms * rate_hz / 1000.0).round() as usize;
        if jitter_capacity == 0
            || frame_samples.is_some_and(|frame_len| jitter_capacity < frame_len)
        {
            return Err(HopflowError::InvalidJitterCapacityMs);
        }

        let trimmer_config = LeadingSilenceConfig {
            sample_rate: config.sample_rate,
            threshold_db: config.leading_silence_threshold_db,
            max_trim_ms: config.max_leading_trim_ms,
            keep_ms: config.leading_trim_keep_ms,
        };
        let trimmer = if config.trim_leading_silence {
            Some(LeadingSilenceTrimmer::new(trimmer_config)?)
        } else {
            trimmer_config.validate()?;
            None
        };

        let loudness = match config.target_lufs {
            Some(target_lufs) => Some(LoudnessNormalizer::new(LoudnessConfig {
                sample_rate: config.sample_rate,
                target_lufs,
                gate_lufs: config.loudness_gate_lufs,
                max_gain_db: config.loudness_max_gain_db,
                min_gain_db: config.loudness_min_gain_db,
                attack_ms: config.loudness_attack_ms,
                release_ms: config.loudness_release_ms,
            })?),
            None => {
                LoudnessConfig::validate_fields(
                    None,
                    config.loudness_gate_lufs,
                    config.loudness_max_gain_db,
                    config.loudness_min_gain_db,
                    config.loudness_attack_ms,
                    config.loudness_release_ms,
                )?;
                None
            }
        };

        let (prod, cons) = HeapRb::<f32>::new(jitter_capacity).split();
        let stage_cap = jitter_capacity.max(crossfade_samples);
        let trim_scratch_cap = if trimmer.is_some() { stage_cap } else { 0 };

        Ok(Self {
            config,
            frame_samples,
            trimmer,
            trim_scratch: Vec::with_capacity(trim_scratch_cap),
            crossfader: Crossfader::new(crossfade_samples, config.window),
            stage_buf: Vec::with_capacity(stage_cap),
            prod,
            cons,
            out_buf: Vec::with_capacity(stage_cap),
            dc_blocker: DcBlocker::new(config.sample_rate),
            loudness,
            state: EgressState::Idle,
        })
    }

    /// Pushes a decoded TTS chunk into the pipeline and returns the ready output samples.
    pub fn push(&mut self, chunk: &[f32]) -> &[f32] {
        self.push_with_eos(chunk, false)
    }

    /// Pushes a decoded TTS chunk with an optional end-of-stream flag.
    ///
    /// On the first chunk, non-overlapping leading samples are emitted immediately for low TTFA.
    /// When `is_eos` is `true`, any held overlap tail receives a short fade-out and all buffered
    /// samples are drained.
    pub fn push_with_eos(&mut self, chunk: &[f32], is_eos: bool) -> &[f32] {
        self.stage_buf.clear();
        self.out_buf.clear();

        if !chunk.is_empty() {
            if self.state == EgressState::Flushed {
                self.dc_blocker.reset();
                if let Some(trimmer) = &mut self.trimmer {
                    trimmer.reset();
                }
                if let Some(loudness) = &mut self.loudness {
                    loudness.reset();
                }
            }
            self.state = EgressState::Streaming;
            let trimmed = if let Some(trimmer) = &mut self.trimmer {
                trimmer.process_into(chunk, &mut self.trim_scratch)
            } else {
                chunk
            };
            if !trimmed.is_empty() {
                self.crossfader.stage_chunk(trimmed, &mut self.stage_buf);
            }
        }

        if is_eos && self.state != EgressState::Flushed {
            if let Some(trimmer) = &mut self.trimmer {
                trimmer.finish_eos();
            }
            self.crossfader.stage_eos_fade_out(&mut self.stage_buf);
            self.state = EgressState::Flushed;
        }

        if !self.stage_buf.is_empty() {
            if self.config.dc_block {
                self.dc_blocker.process_in_place(&mut self.stage_buf);
            }
            if let Some(loudness) = &mut self.loudness {
                loudness.process_in_place(&mut self.stage_buf);
            }
            if self.config.soft_limit {
                soft_limit_in_place(&mut self.stage_buf, self.config.soft_limit_threshold);
            }
        }

        match (self.frame_samples, is_eos) {
            (Some(frame_len), false) => {
                let mut offset = 0usize;
                while offset < self.stage_buf.len() {
                    let pushed = self.prod.push_slice(&self.stage_buf[offset..]);
                    offset += pushed;
                    self.pop_complete_frames(frame_len);
                    if pushed == 0 {
                        break;
                    }
                }
                self.pop_complete_frames(frame_len);
            }
            _ => {
                let mut offset = 0usize;
                while offset < self.stage_buf.len() {
                    let pushed = self.prod.push_slice(&self.stage_buf[offset..]);
                    offset += pushed;
                    self.drain_jitter_into_out();
                    if pushed == 0 {
                        break;
                    }
                }
                self.drain_jitter_into_out();
            }
        }

        &self.out_buf
    }

    /// Signals end-of-stream, fades out any held overlap tail, and drains all buffered samples.
    /// Repeated calls without new audio return an empty slice.
    pub fn flush(&mut self) -> &[f32] {
        self.push_with_eos(&[], true)
    }

    /// Returns the number of samples currently queued in the SPSC jitter buffer.
    #[must_use]
    pub fn buffered_samples(&self) -> usize {
        self.cons.occupied_len()
    }

    /// Returns the configured fixed output frame length in samples, or `None` when unframed.
    #[must_use]
    pub const fn frame_samples(&self) -> Option<usize> {
        self.frame_samples
    }

    /// Returns the configured crossfade overlap length in samples.
    #[must_use]
    pub const fn crossfade_samples(&self) -> usize {
        self.crossfader.crossfade_samples
    }

    /// Returns the number of leading silent samples dropped in the current utterance.
    #[must_use]
    pub fn leading_trimmed_samples(&self) -> usize {
        self.trimmer
            .as_ref()
            .map_or(0, LeadingSilenceTrimmer::trimmed_samples)
    }

    /// Returns the leading silence dropped in milliseconds for the current utterance.
    #[must_use]
    pub fn leading_trimmed_ms(&self) -> f64 {
        self.trimmer
            .as_ref()
            .map_or(0.0, LeadingSilenceTrimmer::trimmed_ms)
    }

    /// Returns the current applied loudness gain in decibels (`0.0` when disabled or at unity).
    #[must_use]
    pub fn current_gain_db(&self) -> f32 {
        self.loudness
            .as_ref()
            .map_or(0.0, LoudnessNormalizer::current_gain_db)
    }

    /// Returns the current estimated input loudness in LUFS, or `None` when disabled or ungated.
    #[must_use]
    pub fn estimated_lufs(&self) -> Option<f32> {
        self.loudness
            .as_ref()
            .and_then(LoudnessNormalizer::estimated_lufs)
    }

    /// Returns the pipeline configuration.
    #[must_use]
    pub const fn config(&self) -> &EgressConfig {
        &self.config
    }

    /// Clears all internal buffers, jitter queue, and filter state while retaining allocations.
    pub fn reset(&mut self) {
        self.crossfader.reset();
        self.trim_scratch.clear();
        self.stage_buf.clear();
        self.out_buf.clear();
        self.cons.clear();
        self.dc_blocker.reset();
        if let Some(trimmer) = &mut self.trimmer {
            trimmer.reset();
        }
        if let Some(loudness) = &mut self.loudness {
            loudness.reset();
        }
        self.state = EgressState::Idle;
    }

    fn pop_complete_frames(&mut self, frame_len: usize) {
        let available = self.cons.occupied_len();
        let to_pop = available - (available % frame_len);
        if to_pop == 0 {
            return;
        }
        let start = self.out_buf.len();
        self.out_buf.resize(start + to_pop, 0.0);
        let popped = self
            .cons
            .pop_slice(&mut self.out_buf[start..start + to_pop]);
        self.out_buf.truncate(start + popped);
    }

    fn drain_jitter_into_out(&mut self) {
        let available = self.cons.occupied_len();
        if available == 0 {
            return;
        }
        let start = self.out_buf.len();
        self.out_buf.resize(start + available, 0.0);
        let popped = self
            .cons
            .pop_slice(&mut self.out_buf[start..start + available]);
        self.out_buf.truncate(start + popped);
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use crate::loudness::measure_k_weighted_lufs;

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

    fn calibrated_speech(duration_sec: f32, rate: SampleRate, target_lufs: f32) -> Vec<f32> {
        let fs = rate.as_hz() as f32;
        let len = (duration_sec * fs).round() as usize;
        let mut raw = Vec::with_capacity(len);
        for n in 0..len {
            let t = n as f32 / fs;
            let s = 0.55 * (TAU * 220.0 * t).sin()
                + 0.30 * (TAU * 660.0 * t).sin()
                + 0.15 * (TAU * 1500.0 * t).sin();
            raw.push(s);
        }
        let current = measure_k_weighted_lufs(&raw, rate).unwrap();
        let scale = 10_f32.powf((target_lufs - current) / 20.0);
        for s in &mut raw {
            *s *= scale;
        }
        raw
    }

    #[test]
    fn egress_pipeline_is_send() {
        assert_send::<EgressPipeline>();
    }

    #[test]
    fn rejects_invalid_configs() {
        assert_eq!(
            EgressPipeline::new(EgressConfig {
                crossfade_ms: -1.0,
                ..EgressConfig::default()
            })
            .err(),
            Some(HopflowError::InvalidCrossfadeMs)
        );
        assert_eq!(
            EgressPipeline::new(EgressConfig {
                crossfade_ms: f32::NAN,
                ..EgressConfig::default()
            })
            .err(),
            Some(HopflowError::InvalidCrossfadeMs)
        );
        assert_eq!(
            EgressPipeline::new(EgressConfig {
                frame_ms: Some(0.0),
                ..EgressConfig::default()
            })
            .err(),
            Some(HopflowError::InvalidFrameMs)
        );
        assert_eq!(
            EgressPipeline::new(EgressConfig {
                frame_ms: Some(f32::INFINITY),
                ..EgressConfig::default()
            })
            .err(),
            Some(HopflowError::InvalidFrameMs)
        );
        assert_eq!(
            EgressPipeline::new(EgressConfig {
                soft_limit_threshold: 0.0,
                ..EgressConfig::default()
            })
            .err(),
            Some(HopflowError::InvalidLimiterThreshold)
        );
        assert_eq!(
            EgressPipeline::new(EgressConfig {
                soft_limit_threshold: 1.5,
                ..EgressConfig::default()
            })
            .err(),
            Some(HopflowError::InvalidLimiterThreshold)
        );
        assert_eq!(
            EgressPipeline::new(EgressConfig {
                jitter_capacity_ms: 10.0,
                frame_ms: Some(20.0),
                ..EgressConfig::default()
            })
            .err(),
            Some(HopflowError::InvalidJitterCapacityMs)
        );
    }

    #[test]
    fn rejects_invalid_v02_trimmer_and_loudness_configs() {
        let bad_trimmer = [
            EgressConfig {
                trim_leading_silence: false,
                leading_silence_threshold_db: f32::NAN,
                ..EgressConfig::default()
            },
            EgressConfig {
                trim_leading_silence: true,
                leading_silence_threshold_db: -95.0,
                ..EgressConfig::default()
            },
            EgressConfig {
                trim_leading_silence: false,
                max_leading_trim_ms: -1.0,
                ..EgressConfig::default()
            },
            EgressConfig {
                trim_leading_silence: true,
                leading_trim_keep_ms: 105.0,
                ..EgressConfig::default()
            },
        ];
        for cfg in bad_trimmer {
            assert!(
                matches!(
                    EgressPipeline::new(cfg).err(),
                    Some(HopflowError::InvalidTrimmerConfig(_))
                ),
                "expected InvalidTrimmerConfig for {cfg:?}"
            );
        }

        let bad_loudness = [
            EgressConfig {
                target_lufs: Some(f32::NAN),
                ..EgressConfig::default()
            },
            EgressConfig {
                target_lufs: Some(-4.0),
                ..EgressConfig::default()
            },
            EgressConfig {
                target_lufs: Some(-18.0),
                loudness_gate_lufs: -18.0,
                ..EgressConfig::default()
            },
            EgressConfig {
                target_lufs: None,
                loudness_gate_lufs: -85.0,
                ..EgressConfig::default()
            },
            EgressConfig {
                target_lufs: None,
                loudness_max_gain_db: 25.0,
                ..EgressConfig::default()
            },
            EgressConfig {
                target_lufs: None,
                loudness_min_gain_db: 1.0,
                ..EgressConfig::default()
            },
            EgressConfig {
                target_lufs: None,
                loudness_attack_ms: 0.5,
                ..EgressConfig::default()
            },
            EgressConfig {
                target_lufs: None,
                loudness_release_ms: f32::INFINITY,
                ..EgressConfig::default()
            },
        ];
        for cfg in bad_loudness {
            assert!(
                matches!(
                    EgressPipeline::new(cfg).err(),
                    Some(HopflowError::InvalidLoudnessConfig(_))
                ),
                "expected InvalidLoudnessConfig for {cfg:?}"
            );
        }
    }

    #[test]
    fn default_config_preserves_v01_getters_and_disabled_behavior() {
        let cfg = EgressConfig::default();
        assert!(!cfg.trim_leading_silence);
        assert_eq!(cfg.target_lufs, None);

        let mut pipeline = EgressPipeline::new(cfg).unwrap();
        assert_eq!(pipeline.leading_trimmed_samples(), 0);
        assert_eq!(pipeline.leading_trimmed_ms(), 0.0);
        assert_eq!(pipeline.current_gain_db(), 0.0);
        assert_eq!(pipeline.estimated_lufs(), None);

        let mut input = deterministic_noise(2_880, 5e-4);
        input.extend(calibrated_speech(0.2, SampleRate::Hz24000, -24.0));
        let mut out = Vec::new();
        for chunk in input.chunks(480) {
            out.extend_from_slice(pipeline.push(chunk));
        }
        out.extend_from_slice(pipeline.flush());

        let mut explicit_disabled = EgressPipeline::new(EgressConfig {
            trim_leading_silence: false,
            target_lufs: None,
            ..EgressConfig::default()
        })
        .unwrap();
        let mut disabled_out = Vec::new();
        for chunk in input.chunks(480) {
            disabled_out.extend_from_slice(explicit_disabled.push(chunk));
        }
        disabled_out.extend_from_slice(explicit_disabled.flush());

        assert_eq!(out, disabled_out);
        assert_eq!(pipeline.leading_trimmed_samples(), 0);
        assert_eq!(pipeline.leading_trimmed_ms(), 0.0);
        assert_eq!(pipeline.current_gain_db(), 0.0);
        assert_eq!(pipeline.estimated_lufs(), None);
        assert_eq!(out.len() + pipeline.crossfade_samples() * 15, input.len());
    }

    #[test]
    fn full_v02_chain_trims_normalizes_limits_and_handles_all_silence_eos() {
        let rate = SampleRate::Hz24000;
        let cfg = EgressConfig {
            sample_rate: rate,
            crossfade_ms: 10.0,
            window: CrossfadeWindow::Hann,
            soft_limit: true,
            dc_block: true,
            frame_ms: Some(20.0),
            trim_leading_silence: true,
            target_lufs: Some(-18.0),
            ..EgressConfig::default()
        };
        let mut pipeline = EgressPipeline::new(cfg).unwrap();

        let silence_only = deterministic_noise(2_400, 3e-4);
        let mut silence_out = Vec::new();
        for chunk in silence_only.chunks(480) {
            silence_out.extend_from_slice(pipeline.push(chunk));
        }
        silence_out.extend_from_slice(pipeline.flush());
        assert!(silence_out.is_empty());
        assert_eq!(pipeline.leading_trimmed_samples(), silence_only.len());
        assert!((pipeline.leading_trimmed_ms() - 100.0).abs() < 1e-6);
        assert_eq!(pipeline.estimated_lufs(), None);
        assert_eq!(pipeline.current_gain_db(), 0.0);

        let mut utterance1 = deterministic_noise(2_880, 5e-4);
        utterance1.extend(calibrated_speech(1.5, rate, -28.0));
        let mut out1 = Vec::new();
        for chunk in utterance1.chunks(960) {
            let emitted = pipeline.push(chunk);
            assert_eq!(emitted.len() % 480, 0);
            out1.extend_from_slice(emitted);
        }
        out1.extend_from_slice(pipeline.flush());

        assert!(pipeline.leading_trimmed_ms() >= 105.0);
        assert!(out1[0].abs() < 0.01);
        assert!(pipeline.estimated_lufs().is_some());
        assert!(pipeline.current_gain_db() > 5.0);
        let max_abs1 = out1.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(max_abs1 <= cfg.soft_limit_threshold + 1e-6);

        let mut utterance2 = deterministic_noise(1_920, 5e-4);
        utterance2.extend(calibrated_speech(1.5, rate, -8.0));
        let mut out2 = Vec::new();
        for chunk in utterance2.chunks(960) {
            let emitted = pipeline.push(chunk);
            assert_eq!(emitted.len() % 480, 0);
            out2.extend_from_slice(emitted);
        }
        out2.extend_from_slice(pipeline.flush());

        assert!(
            (pipeline.leading_trimmed_ms() - 70.0).abs() <= 5.0,
            "expected ~70 ms trimmed on second utterance across flush, got {:.2} ms",
            pipeline.leading_trimmed_ms()
        );
        assert!(pipeline.current_gain_db() < -5.0);
        let max_abs2 = out2.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(max_abs2 <= cfg.soft_limit_threshold + 1e-6);

        pipeline.reset();
        assert_eq!(pipeline.leading_trimmed_samples(), 0);
        assert_eq!(pipeline.leading_trimmed_ms(), 0.0);
        assert_eq!(pipeline.current_gain_db(), 0.0);
        assert_eq!(pipeline.estimated_lufs(), None);

        let mut replay1 = Vec::new();
        for chunk in utterance1.chunks(960) {
            replay1.extend_from_slice(pipeline.push(chunk));
        }
        replay1.extend_from_slice(pipeline.flush());
        assert_eq!(out1, replay1);
    }

    #[test]
    fn first_chunk_emits_immediately_for_low_ttfa() {
        let mut pipeline = EgressPipeline::new(EgressConfig {
            frame_ms: None,
            dc_block: false,
            soft_limit: false,
            ..EgressConfig::default()
        })
        .unwrap();

        let cf = pipeline.crossfade_samples();
        let chunk = vec![0.25f32; 1_000];
        let out = pipeline.push(&chunk);
        assert_eq!(out.len(), 1_000 - cf);
        assert!(out.iter().all(|&s| (s - 0.25).abs() < 1e-6));
    }

    #[test]
    fn eos_fades_tail_to_zero_and_flush_is_idempotent() {
        let mut pipeline = EgressPipeline::new(EgressConfig {
            frame_ms: None,
            dc_block: false,
            soft_limit: false,
            ..EgressConfig::default()
        })
        .unwrap();

        let cf = pipeline.crossfade_samples();
        let chunk: Vec<f32> = (0..1_200)
            .map(|n| 0.8 * (TAU * 440.0 * n as f32 / 24_000.0).sin())
            .collect();
        let _ = pipeline.push(&chunk);
        let tail = pipeline.flush();

        assert_eq!(tail.len(), cf);
        assert!(tail.last().copied().unwrap().abs() < 1e-6);
        assert!(pipeline.flush().is_empty());
        assert_eq!(pipeline.buffered_samples(), 0);
    }

    #[test]
    fn framing_enforces_exact_multiples_and_bursts_never_drop_samples() {
        let mut pipeline = EgressPipeline::new(EgressConfig {
            sample_rate: SampleRate::Hz24000,
            crossfade_ms: 0.0,
            dc_block: false,
            soft_limit: false,
            frame_ms: Some(20.0),
            jitter_capacity_ms: 25.0,
            ..EgressConfig::default()
        })
        .unwrap();
        assert_eq!(pipeline.frame_samples(), Some(480));

        let burst: Vec<f32> = (0..2_500).map(|i| i as f32).collect();
        let mut collected = Vec::new();

        let emitted = pipeline.push(&burst);
        assert_eq!(emitted.len(), 2_400);
        assert_eq!(emitted.len() % 480, 0);
        collected.extend_from_slice(emitted);
        assert_eq!(pipeline.buffered_samples(), 100);

        let tail = pipeline.flush();
        assert_eq!(tail.len(), 100);
        collected.extend_from_slice(tail);
        assert_eq!(pipeline.buffered_samples(), 0);

        assert_eq!(collected, burst);
    }

    #[test]
    fn soft_limit_caps_overlapping_loud_chunks() {
        let threshold = 0.85f32;
        let mut pipeline = EgressPipeline::new(EgressConfig {
            window: CrossfadeWindow::SqrtHann,
            soft_limit: true,
            soft_limit_threshold: threshold,
            dc_block: false,
            frame_ms: None,
            ..EgressConfig::default()
        })
        .unwrap();

        let loud = vec![0.95f32; 960];
        let mut out = Vec::new();
        out.extend_from_slice(pipeline.push(&loud));
        out.extend_from_slice(pipeline.push(&loud));
        out.extend_from_slice(pipeline.flush());

        let max_abs = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(
            max_abs <= threshold + 1e-6,
            "exceeded limiter threshold: max_abs={max_abs}, threshold={threshold}"
        );
    }

    #[test]
    fn reset_produces_identical_deterministic_output() {
        let mut pipeline = EgressPipeline::new(EgressConfig::default()).unwrap();
        let c1: Vec<f32> = (0..1_111)
            .map(|n| 0.6 * (TAU * 330.0 * n as f32 / 24_000.0).sin() + 0.15)
            .collect();
        let c2: Vec<f32> = (0..987)
            .map(|n| 0.6 * (TAU * 550.0 * n as f32 / 24_000.0).cos() - 0.1)
            .collect();

        let mut run1 = Vec::new();
        run1.extend_from_slice(pipeline.push(&c1));
        run1.extend_from_slice(pipeline.push(&c2));
        run1.extend_from_slice(pipeline.flush());

        pipeline.reset();
        assert_eq!(pipeline.buffered_samples(), 0);
        assert!(pipeline.flush().is_empty());

        pipeline.reset();
        let mut run2 = Vec::new();
        run2.extend_from_slice(pipeline.push(&c1));
        run2.extend_from_slice(pipeline.push(&c2));
        run2.extend_from_slice(pipeline.flush());

        assert_eq!(run1, run2);
    }

    #[test]
    fn handles_tiny_chunks_shorter_than_crossfade_without_panicking() {
        let mut pipeline = EgressPipeline::new(EgressConfig {
            crossfade_ms: 10.0,
            dc_block: false,
            soft_limit: false,
            frame_ms: None,
            ..EgressConfig::default()
        })
        .unwrap();

        let mut total_out = Vec::new();
        total_out.extend_from_slice(pipeline.push(&vec![0.5f32; 500]));
        total_out.extend_from_slice(pipeline.push(&vec![0.25f32; 80]));
        total_out.extend_from_slice(pipeline.push(&vec![0.75f32; 300]));
        total_out.extend_from_slice(pipeline.flush());

        assert_eq!(total_out.len(), 500 + 80 + 300 - 80);
    }
}
