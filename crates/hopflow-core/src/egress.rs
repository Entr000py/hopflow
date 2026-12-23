//! Streaming TTS egress pipeline: two-stage low-TTFA crossfading, DC removal,
//! soft limiting, EOS tail fade-out, and lock-free SPSC jitter buffer framing.

use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

use crate::dsp::{
    soft_limit_in_place, CrossfadeWindow, DcBlocker, DEFAULT_EGRESS_LIMITER_THRESHOLD,
};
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
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EgressState {
    Idle,
    Streaming,
    Flushed,
}

/// Stateful streaming TTS egress post-processing and stitching pipeline.
pub struct EgressPipeline {
    config: EgressConfig,
    crossfade_samples: usize,
    frame_samples: Option<usize>,
    fade_out: Vec<f32>,
    fade_in: Vec<f32>,
    tail: Vec<f32>,
    stage_buf: Vec<f32>,
    prod: HeapProd<f32>,
    cons: HeapCons<f32>,
    out_buf: Vec<f32>,
    dc_blocker: DcBlocker,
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

        let (fade_out, fade_in) = config.window.weights(crossfade_samples);
        let (prod, cons) = HeapRb::<f32>::new(jitter_capacity).split();
        let stage_cap = jitter_capacity.max(crossfade_samples);

        Ok(Self {
            config,
            crossfade_samples,
            frame_samples,
            fade_out,
            fade_in,
            tail: Vec::with_capacity(crossfade_samples),
            stage_buf: Vec::with_capacity(stage_cap),
            prod,
            cons,
            out_buf: Vec::with_capacity(stage_cap),
            dc_blocker: DcBlocker::new(config.sample_rate),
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
            }
            self.state = EgressState::Streaming;
            self.stage_chunk(chunk);
        }

        if is_eos && self.state != EgressState::Flushed {
            self.stage_eos_fade_out();
            self.state = EgressState::Flushed;
        }

        if !self.stage_buf.is_empty() {
            if self.config.dc_block {
                self.dc_blocker.process_in_place(&mut self.stage_buf);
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
        self.crossfade_samples
    }

    /// Returns the pipeline configuration.
    #[must_use]
    pub const fn config(&self) -> &EgressConfig {
        &self.config
    }

    /// Clears all internal buffers, jitter queue, and filter state while retaining allocations.
    pub fn reset(&mut self) {
        self.tail.clear();
        self.stage_buf.clear();
        self.out_buf.clear();
        self.cons.clear();
        self.dc_blocker.reset();
        self.state = EgressState::Idle;
    }

    fn stage_chunk(&mut self, chunk: &[f32]) {
        let cf = self.crossfade_samples;
        if cf == 0 {
            self.stage_buf.extend_from_slice(chunk);
            return;
        }

        if self.tail.is_empty() {
            if chunk.len() > cf {
                let split = chunk.len() - cf;
                self.stage_buf.extend_from_slice(&chunk[..split]);
                self.tail.extend_from_slice(&chunk[split..]);
            } else {
                self.tail.extend_from_slice(chunk);
            }
            return;
        }

        let tail_len = self.tail.len();
        if chunk.len() >= tail_len {
            self.blend_into_stage(0, &chunk[..tail_len]);
            self.tail.clear();

            let rest = &chunk[tail_len..];
            if rest.len() > cf {
                let split = rest.len() - cf;
                self.stage_buf.extend_from_slice(&rest[..split]);
                self.tail.extend_from_slice(&rest[split..]);
            } else {
                self.tail.extend_from_slice(rest);
            }
        } else {
            let keep = tail_len - chunk.len();
            self.stage_buf.extend_from_slice(&self.tail[..keep]);
            self.blend_into_stage(keep, chunk);
            self.tail.clear();
        }
    }

    fn blend_into_stage(&mut self, tail_offset: usize, new_head: &[f32]) {
        let tail_slice = &self.tail[tail_offset..];
        let ov = tail_slice.len();
        debug_assert_eq!(ov, new_head.len());

        self.stage_buf.reserve(ov);
        if ov == self.crossfade_samples {
            for i in 0..ov {
                self.stage_buf
                    .push(tail_slice[i] * self.fade_out[i] + new_head[i] * self.fade_in[i]);
            }
        } else {
            let window = self.config.window;
            for i in 0..ov {
                let (w_out, w_in) = window.weight_at(i, ov);
                self.stage_buf
                    .push(tail_slice[i] * w_out + new_head[i] * w_in);
            }
        }
    }

    fn stage_eos_fade_out(&mut self) {
        if self.tail.is_empty() {
            return;
        }
        let len = self.tail.len();
        self.stage_buf.reserve(len);
        if len == self.crossfade_samples {
            for i in 0..len {
                self.stage_buf.push(self.tail[i] * self.fade_out[i]);
            }
        } else {
            let window = self.config.window;
            for i in 0..len {
                let (w_out, _) = window.weight_at(i, len);
                self.stage_buf.push(self.tail[i] * w_out);
            }
        }
        self.tail.clear();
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

    use super::*;

    fn assert_send<T: Send>() {}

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
