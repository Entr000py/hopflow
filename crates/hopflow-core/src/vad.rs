//! Zero-dependency adaptive voice activity detector and streaming segmenter.
//!
//! Operates on fixed 10 ms mono frames using an adaptive noise-floor SNR estimator,
//! optional calibrated speech presence probability (`spp_bin` from `VoiceEnhancer`),
//! Schmitt-trigger onset/sustain hysteresis, a fixed-capacity `ringbuf` pre-roll buffer,
//! and bounded `max_segment_sec` low-energy backtracking splits.

use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

use crate::types::{HopflowError, SampleRate};

const NOISE_FLOOR_EPS: f32 = 1e-7;
const NOISE_ALPHA_DOWN: f32 = 0.25;
const NOISE_ALPHA_UP: f32 = 0.05;
const SPP_FLOOR: f32 = 0.73;
const MAX_SEGMENT_SEC_LIMIT: f32 = 300.0;
const MAX_PRE_ROLL_MS: u32 = 10_000;
const MAX_HANGOVER_MS: u32 = 60_000;
const MAX_MIN_SPEECH_MS: u32 = 60_000;
const INITIAL_SEGMENT_FRAMES_CAP: usize = 200;

/// Configuration for [`VadSegmenter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadConfig {
    /// Sample rate of incoming 10 ms mono frames.
    pub sample_rate: SampleRate,
    /// Pre-roll audio retained in the fixed ring buffer before speech onset, in milliseconds.
    pub pre_roll_ms: u32,
    /// Trailing hangover duration after speech drops before closing a segment, in milliseconds.
    pub hangover_ms: u32,
    /// Minimum consecutive active speech duration required to trigger onset, in milliseconds.
    pub min_speech_ms: u32,
    /// Maximum emitted segment duration in seconds before forcing a low-energy split.
    pub max_segment_sec: f32,
    /// Backtracking search window before `max_segment_sec` used to find the lowest-RMS split point.
    pub split_search_sec: f32,
    /// Absolute minimum frame RMS required for speech onset.
    pub min_speech_rms: f32,
    /// Minimum SNR above the adaptive noise floor required for speech onset, in dB.
    pub snr_onset_db: f32,
    /// Minimum SNR above the adaptive noise floor required to sustain active speech, in dB.
    pub snr_sustain_db: f32,
    /// Minimum raw `spp_bin` required for speech onset when speech probability is provided.
    pub spp_onset: f32,
    /// Minimum raw `spp_bin` required to sustain speech when speech probability is provided.
    pub spp_sustain: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            sample_rate: SampleRate::Hz16000,
            pre_roll_ms: 250,
            hangover_ms: 500,
            min_speech_ms: 30,
            max_segment_sec: 28.0,
            split_search_sec: 2.0,
            min_speech_rms: 0.008,
            snr_onset_db: 6.0,
            snr_sustain_db: 3.0,
            spp_onset: 0.90,
            spp_sustain: 0.87,
        }
    }
}

/// A segmented speech chunk emitted by [`VadSegmenter`].
#[derive(Debug, Clone, PartialEq)]
pub struct IngressSegment {
    /// Mono PCM audio samples in `[-1.0, 1.0]` for this segment.
    pub pcm: Vec<f32>,
    /// Inclusive starting sample index in the segmenter's sample-rate domain.
    pub start_sample: u64,
    /// Exclusive ending sample index in the segmenter's sample-rate domain.
    pub end_sample: u64,
    /// Segment start timestamp in milliseconds.
    pub start_ms: f64,
    /// Segment end timestamp in milliseconds.
    pub end_ms: f64,
    /// Calibrated mean frame speech confidence in `[0.0, 1.0]` across the segment.
    pub speech_prob: f32,
    /// `true` on natural hangover completion or [`VadSegmenter::flush`]; `false` on mid-utterance split.
    pub is_final: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VadState {
    Silence { onset_frames: usize },
    Speech { hangover_remaining: usize },
}

#[derive(Debug, Clone, Copy)]
struct FrameMeta {
    rms: f32,
    score: f32,
    is_speech: bool,
}

struct PreRollRing {
    capacity_frames: usize,
    frame_samples: usize,
    pcm_prod: HeapProd<f32>,
    pcm_cons: HeapCons<f32>,
    meta_prod: HeapProd<FrameMeta>,
    meta_cons: HeapCons<FrameMeta>,
}

impl PreRollRing {
    fn new(capacity_frames: usize, frame_samples: usize) -> Self {
        let (pcm_prod, pcm_cons) = HeapRb::<f32>::new(capacity_frames * frame_samples).split();
        let (meta_prod, meta_cons) = HeapRb::<FrameMeta>::new(capacity_frames).split();
        Self {
            capacity_frames,
            frame_samples,
            pcm_prod,
            pcm_cons,
            meta_prod,
            meta_cons,
        }
    }

    fn push_frame(&mut self, frame: &[f32], meta: FrameMeta) {
        if self.meta_cons.occupied_len() >= self.capacity_frames {
            self.pcm_cons.skip(self.frame_samples);
            self.meta_cons.skip(1);
        }
        let pushed_samples = self.pcm_prod.push_slice(frame);
        debug_assert_eq!(pushed_samples, self.frame_samples);
        let pushed_meta = self.meta_prod.try_push(meta);
        debug_assert!(pushed_meta.is_ok());
    }

    fn drain_into(
        &mut self,
        max_frames: usize,
        out_pcm: &mut Vec<f32>,
        out_meta: &mut Vec<FrameMeta>,
    ) -> usize {
        let occupied_frames = self.meta_cons.occupied_len();
        if occupied_frames > max_frames {
            let excess = occupied_frames - max_frames;
            self.pcm_cons.skip(excess * self.frame_samples);
            self.meta_cons.skip(excess);
        }
        let sample_count = self.pcm_cons.occupied_len();
        if sample_count > 0 {
            let start = out_pcm.len();
            out_pcm.resize(start + sample_count, 0.0);
            let popped = self
                .pcm_cons
                .pop_slice(&mut out_pcm[start..start + sample_count]);
            out_pcm.truncate(start + popped);
            while let Some(meta) = self.meta_cons.try_pop() {
                out_meta.push(meta);
            }
            popped
        } else {
            0
        }
    }

    fn clear(&mut self) {
        self.pcm_cons.clear();
        self.meta_cons.clear();
    }
}

/// Stateful streaming VAD and speech segmenter for fixed 10 ms mono frames.
pub struct VadSegmenter {
    config: VadConfig,
    frame_samples: usize,
    min_speech_frames: usize,
    hangover_frames: usize,
    max_frames: usize,
    search_frames: usize,
    pre_roll: Option<PreRollRing>,
    state: VadState,
    noise_rms: f32,
    noise_initialized: bool,
    segment_start_sample: u64,
    segment_pcm: Vec<f32>,
    segment_frames: Vec<FrameMeta>,
}

impl VadSegmenter {
    /// Validates `config` and pre-allocates the fixed pre-roll ring buffer and segment scratch buffers.
    pub fn new(config: VadConfig) -> Result<Self, HopflowError> {
        validate_config(&config)?;

        let frame_samples = config.sample_rate.samples_per_10ms();
        let pre_roll_frames = ((config.pre_roll_ms + 5) / 10) as usize;
        let hangover_frames = ((config.hangover_ms + 5) / 10) as usize;
        let min_speech_frames = (((config.min_speech_ms + 5) / 10) as usize).max(1);
        let max_frames = ((config.max_segment_sec * 100.0).round() as usize).max(1);
        let search_frames =
            ((config.split_search_sec * 100.0).round() as usize).min(max_frames.saturating_sub(1));

        let ring_frames = pre_roll_frames + min_speech_frames.saturating_sub(1);
        let pre_roll = if ring_frames > 0 {
            Some(PreRollRing::new(ring_frames, frame_samples))
        } else {
            None
        };

        let init_frames = INITIAL_SEGMENT_FRAMES_CAP.min(max_frames);

        Ok(Self {
            config,
            frame_samples,
            min_speech_frames,
            hangover_frames,
            max_frames,
            search_frames,
            pre_roll,
            state: VadState::Silence { onset_frames: 0 },
            noise_rms: 0.0,
            noise_initialized: false,
            segment_start_sample: 0,
            segment_pcm: Vec::with_capacity(init_frames * frame_samples),
            segment_frames: Vec::with_capacity(init_frames),
        })
    }

    /// Processes a single 10 ms mono frame starting at `frame_start_sample`.
    ///
    /// Pass `spp = Some(raw_spp)` when speech presence probability from `VoiceEnhancer` is
    /// available, or `None` when running without denoiser SPP guidance.
    pub fn push_frame(
        &mut self,
        frame: &[f32],
        frame_start_sample: u64,
        spp: Option<f32>,
    ) -> Result<Option<IngressSegment>, HopflowError> {
        if frame.len() != self.frame_samples {
            return Err(HopflowError::InvalidFrameLength {
                expected: self.frame_samples,
                actual: frame.len(),
            });
        }
        if let Some(raw_spp) = spp {
            if !raw_spp.is_finite() || !(0.0..=1.0).contains(&raw_spp) {
                return Err(HopflowError::InvalidVadConfig(
                    "spp must be finite and within [0.0, 1.0]",
                ));
            }
        }

        let frame_rms = compute_rms(frame);
        if !self.noise_initialized && frame_rms > NOISE_FLOOR_EPS {
            self.noise_rms = frame_rms.min(self.config.min_speech_rms);
            self.noise_initialized = true;
        }

        let snr_db = compute_snr_db(frame_rms, self.noise_rms);
        let is_speech = self.classify_frame(frame_rms, snr_db, spp);
        let score = self.frame_confidence(frame_rms, snr_db, spp);
        let meta = FrameMeta {
            rms: frame_rms,
            score,
            is_speech,
        };

        match self.state {
            VadState::Silence { onset_frames } => {
                if !is_speech {
                    self.update_noise_floor(frame_rms);
                    if let Some(ring) = &mut self.pre_roll {
                        ring.push_frame(frame, meta);
                    }
                    self.state = VadState::Silence { onset_frames: 0 };
                    return Ok(None);
                }

                let next_onset = onset_frames + 1;
                if next_onset < self.min_speech_frames {
                    if let Some(ring) = &mut self.pre_roll {
                        ring.push_frame(frame, meta);
                    }
                    self.state = VadState::Silence {
                        onset_frames: next_onset,
                    };
                    return Ok(None);
                }

                self.segment_pcm.clear();
                self.segment_frames.clear();
                let pre_samples = match &mut self.pre_roll {
                    Some(ring) => ring.drain_into(
                        self.max_frames.saturating_sub(1),
                        &mut self.segment_pcm,
                        &mut self.segment_frames,
                    ),
                    None => 0,
                };
                self.segment_start_sample = frame_start_sample.saturating_sub(pre_samples as u64);
                self.segment_pcm.extend_from_slice(frame);
                self.segment_frames.push(meta);
                self.state = VadState::Speech {
                    hangover_remaining: self.hangover_frames,
                };

                if self.segment_frames.len() >= self.max_frames {
                    return Ok(Some(self.split_at_low_energy()));
                }
                Ok(None)
            }
            VadState::Speech { hangover_remaining } => {
                self.segment_pcm.extend_from_slice(frame);
                self.segment_frames.push(meta);

                let next_hangover = if is_speech {
                    self.hangover_frames
                } else {
                    hangover_remaining.saturating_sub(1)
                };

                if !is_speech && next_hangover == 0 {
                    let segment = self.take_full_segment(true);
                    self.state = VadState::Silence { onset_frames: 0 };
                    return Ok(segment);
                }

                self.state = VadState::Speech {
                    hangover_remaining: next_hangover,
                };

                if self.segment_frames.len() >= self.max_frames {
                    return Ok(Some(self.split_at_low_energy()));
                }

                Ok(None)
            }
        }
    }

    /// Emits any accumulated speech segment with `is_final = true` and returns to silence.
    ///
    /// Calling `flush` repeatedly without new speech frames returns `None`.
    pub fn flush(&mut self) -> Option<IngressSegment> {
        let segment = match self.state {
            VadState::Speech { .. } => self.take_full_segment(true),
            VadState::Silence { .. } => None,
        };
        if let Some(ring) = &mut self.pre_roll {
            ring.clear();
        }
        self.state = VadState::Silence { onset_frames: 0 };
        segment
    }

    /// Clears all buffered audio, VAD state, and noise-floor tracking while retaining allocations.
    pub fn reset(&mut self) {
        if let Some(ring) = &mut self.pre_roll {
            ring.clear();
        }
        self.segment_pcm.clear();
        self.segment_frames.clear();
        self.state = VadState::Silence { onset_frames: 0 };
        self.noise_rms = 0.0;
        self.noise_initialized = false;
        self.segment_start_sample = 0;
    }

    /// Returns whether the detector is currently inside an active speech segment.
    #[must_use]
    pub const fn is_in_speech(&self) -> bool {
        matches!(self.state, VadState::Speech { .. })
    }

    /// Returns the required input frame length in samples (10 ms at the configured rate).
    #[must_use]
    pub const fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    /// Returns the segmenter configuration.
    #[must_use]
    pub const fn config(&self) -> &VadConfig {
        &self.config
    }

    fn classify_frame(&self, frame_rms: f32, snr_db: f32, spp: Option<f32>) -> bool {
        match self.state {
            VadState::Silence { .. } => {
                if frame_rms < self.config.min_speech_rms {
                    return false;
                }
                match spp {
                    Some(s) => {
                        (snr_db >= self.config.snr_onset_db && s >= self.config.spp_sustain)
                            || (snr_db >= self.config.snr_sustain_db && s >= self.config.spp_onset)
                    }
                    None => snr_db >= self.config.snr_onset_db,
                }
            }
            VadState::Speech { .. } => {
                if frame_rms < self.config.min_speech_rms * 0.7 {
                    return false;
                }
                match spp {
                    Some(s) => snr_db >= self.config.snr_sustain_db || s >= self.config.spp_sustain,
                    None => snr_db >= self.config.snr_sustain_db,
                }
            }
        }
    }

    fn update_noise_floor(&mut self, frame_rms: f32) {
        if !self.noise_initialized {
            return;
        }
        let alpha = if frame_rms < self.noise_rms {
            NOISE_ALPHA_DOWN
        } else {
            NOISE_ALPHA_UP
        };
        self.noise_rms += alpha * (frame_rms - self.noise_rms);
    }

    fn frame_confidence(&self, frame_rms: f32, snr_db: f32, spp: Option<f32>) -> f32 {
        if frame_rms < self.config.min_speech_rms * 0.5 {
            return 0.0;
        }
        let snr_span = (self.config.snr_onset_db - self.config.snr_sustain_db) + 12.0;
        let snr_conf = ((snr_db - self.config.snr_sustain_db) / snr_span).clamp(0.0, 1.0);
        match spp {
            Some(raw_spp) => {
                let spp_norm = ((raw_spp - SPP_FLOOR) / (1.0 - SPP_FLOOR)).clamp(0.0, 1.0);
                (0.5 * spp_norm + 0.5 * snr_conf).clamp(0.0, 1.0)
            }
            None => snr_conf,
        }
    }

    fn take_full_segment(&mut self, is_final: bool) -> Option<IngressSegment> {
        if self.segment_pcm.is_empty() || !self.segment_frames.iter().any(|m| m.is_speech) {
            self.segment_pcm.clear();
            self.segment_frames.clear();
            return None;
        }

        let pcm = self.segment_pcm.clone();
        let speech_prob = mean_score(&self.segment_frames);
        let start_sample = self.segment_start_sample;
        let end_sample = start_sample + pcm.len() as u64;

        self.segment_pcm.clear();
        self.segment_frames.clear();

        Some(build_segment(
            pcm,
            start_sample,
            end_sample,
            self.config.sample_rate,
            speech_prob,
            is_final,
        ))
    }

    fn split_at_low_energy(&mut self) -> IngressSegment {
        let limit = self.max_frames.min(self.segment_frames.len());
        let cut_frames = if self.search_frames == 0 {
            limit
        } else {
            let seek_start = limit.saturating_sub(self.search_frames);
            let mut min_idx = seek_start;
            let mut min_rms = self.segment_frames[seek_start].rms;
            for (offset, meta) in self.segment_frames[seek_start..limit].iter().enumerate() {
                if meta.rms <= min_rms {
                    min_rms = meta.rms;
                    min_idx = seek_start + offset;
                }
            }
            min_idx + 1
        };

        let cut_samples = cut_frames * self.frame_samples;
        let pcm = self.segment_pcm[..cut_samples].to_vec();
        let speech_prob = mean_score(&self.segment_frames[..cut_frames]);
        let start_sample = self.segment_start_sample;
        let end_sample = start_sample + cut_samples as u64;

        self.segment_pcm.drain(..cut_samples);
        self.segment_frames.drain(..cut_frames);
        self.segment_start_sample = end_sample;

        build_segment(
            pcm,
            start_sample,
            end_sample,
            self.config.sample_rate,
            speech_prob,
            false,
        )
    }
}

fn validate_config(config: &VadConfig) -> Result<(), HopflowError> {
    if config.pre_roll_ms > MAX_PRE_ROLL_MS {
        return Err(HopflowError::InvalidVadConfig(
            "pre_roll_ms must be <= 10000",
        ));
    }
    if config.hangover_ms > MAX_HANGOVER_MS {
        return Err(HopflowError::InvalidVadConfig(
            "hangover_ms must be <= 60000",
        ));
    }
    if config.min_speech_ms < 10 || config.min_speech_ms > MAX_MIN_SPEECH_MS {
        return Err(HopflowError::InvalidVadConfig(
            "min_speech_ms must be within [10, 60000]",
        ));
    }
    if !config.max_segment_sec.is_finite()
        || config.max_segment_sec <= 0.0
        || config.max_segment_sec > MAX_SEGMENT_SEC_LIMIT
    {
        return Err(HopflowError::InvalidVadConfig(
            "max_segment_sec must be finite and within (0.0, 300.0]",
        ));
    }
    if !config.split_search_sec.is_finite()
        || config.split_search_sec < 0.0
        || config.split_search_sec >= config.max_segment_sec
    {
        return Err(HopflowError::InvalidVadConfig(
            "split_search_sec must be finite and within [0.0, max_segment_sec)",
        ));
    }
    if !config.min_speech_rms.is_finite()
        || config.min_speech_rms <= 0.0
        || config.min_speech_rms > 1.0
    {
        return Err(HopflowError::InvalidVadConfig(
            "min_speech_rms must be finite and within (0.0, 1.0]",
        ));
    }
    if !config.snr_onset_db.is_finite() || config.snr_onset_db < 0.0 {
        return Err(HopflowError::InvalidVadConfig(
            "snr_onset_db must be finite and >= 0.0",
        ));
    }
    if !config.snr_sustain_db.is_finite()
        || config.snr_sustain_db < 0.0
        || config.snr_sustain_db > config.snr_onset_db
    {
        return Err(HopflowError::InvalidVadConfig(
            "snr_sustain_db must be finite and within [0.0, snr_onset_db]",
        ));
    }
    if !config.spp_onset.is_finite() || !(0.0..=1.0).contains(&config.spp_onset) {
        return Err(HopflowError::InvalidVadConfig(
            "spp_onset must be finite and within [0.0, 1.0]",
        ));
    }
    if !config.spp_sustain.is_finite()
        || config.spp_sustain < 0.0
        || config.spp_sustain > config.spp_onset
    {
        return Err(HopflowError::InvalidVadConfig(
            "spp_sustain must be finite and within [0.0, spp_onset]",
        ));
    }
    Ok(())
}

fn compute_rms(frame: &[f32]) -> f32 {
    let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
    (sum_sq / frame.len() as f32).sqrt()
}

fn compute_snr_db(frame_rms: f32, noise_rms: f32) -> f32 {
    20.0 * ((frame_rms + NOISE_FLOOR_EPS) / noise_rms.max(NOISE_FLOOR_EPS)).log10()
}

fn mean_score(frames: &[FrameMeta]) -> f32 {
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for m in frames {
        if m.is_speech {
            sum += m.score;
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    (sum / count as f32).clamp(0.0, 1.0)
}

fn sample_to_ms(sample: u64, sample_rate: SampleRate) -> f64 {
    (sample as f64) * 1_000.0 / f64::from(sample_rate.as_hz())
}

fn build_segment(
    pcm: Vec<f32>,
    start_sample: u64,
    end_sample: u64,
    sample_rate: SampleRate,
    speech_prob: f32,
    is_final: bool,
) -> IngressSegment {
    IngressSegment {
        pcm,
        start_sample,
        end_sample,
        start_ms: sample_to_ms(start_sample, sample_rate),
        end_ms: sample_to_ms(end_sample, sample_rate),
        speech_prob,
        is_final,
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;

    fn assert_send<T: Send>() {}

    fn tone_frame(sample_rate: SampleRate, freq_hz: f32, amp: f32, frame_idx: usize) -> Vec<f32> {
        let sr = sample_rate.as_hz() as f32;
        let len = sample_rate.samples_per_10ms();
        let base = frame_idx * len;
        (0..len)
            .map(|i| amp * (TAU * freq_hz * (base + i) as f32 / sr).sin())
            .collect()
    }

    #[test]
    fn vad_segmenter_is_send() {
        assert_send::<VadSegmenter>();
    }

    #[test]
    fn rejects_invalid_configs_and_inputs() {
        let invalid_configs = [
            VadConfig {
                min_speech_ms: 0,
                ..VadConfig::default()
            },
            VadConfig {
                min_speech_ms: 5,
                ..VadConfig::default()
            },
            VadConfig {
                max_segment_sec: 0.0,
                ..VadConfig::default()
            },
            VadConfig {
                max_segment_sec: 301.0,
                ..VadConfig::default()
            },
            VadConfig {
                max_segment_sec: f32::NAN,
                ..VadConfig::default()
            },
            VadConfig {
                max_segment_sec: 10.0,
                split_search_sec: 10.0,
                ..VadConfig::default()
            },
            VadConfig {
                split_search_sec: -0.5,
                ..VadConfig::default()
            },
            VadConfig {
                min_speech_rms: 0.0,
                ..VadConfig::default()
            },
            VadConfig {
                min_speech_rms: 1.5,
                ..VadConfig::default()
            },
            VadConfig {
                snr_onset_db: 5.0,
                snr_sustain_db: 6.0,
                ..VadConfig::default()
            },
            VadConfig {
                spp_onset: 0.85,
                spp_sustain: 0.90,
                ..VadConfig::default()
            },
            VadConfig {
                spp_onset: 1.2,
                ..VadConfig::default()
            },
        ];

        for cfg in invalid_configs {
            assert!(
                matches!(
                    VadSegmenter::new(cfg),
                    Err(HopflowError::InvalidVadConfig(_))
                ),
                "expected InvalidVadConfig for {cfg:?}"
            );
        }

        let mut vad = VadSegmenter::new(VadConfig::default()).unwrap();
        assert_eq!(vad.frame_samples(), 160);
        assert_eq!(
            vad.push_frame(&[0.0; 100], 0, None),
            Err(HopflowError::InvalidFrameLength {
                expected: 160,
                actual: 100
            })
        );
        assert!(matches!(
            vad.push_frame(&[0.0; 160], 0, Some(f32::NAN)),
            Err(HopflowError::InvalidVadConfig(_))
        ));
        assert!(matches!(
            vad.push_frame(&[0.0; 160], 0, Some(1.1)),
            Err(HopflowError::InvalidVadConfig(_))
        ));
    }

    #[test]
    fn single_frame_click_is_rejected_and_flush_is_idempotent() {
        let mut vad = VadSegmenter::new(VadConfig::default()).unwrap();
        let silence = vec![0.0f32; 160];
        let click = tone_frame(SampleRate::Hz16000, 440.0, 0.5, 0);

        for i in 0..50u64 {
            assert!(vad
                .push_frame(&silence, i * 160, Some(0.80))
                .unwrap()
                .is_none());
        }
        assert!(vad
            .push_frame(&click, 50 * 160, Some(0.98))
            .unwrap()
            .is_none());
        assert!(!vad.is_in_speech());

        for i in 51..100u64 {
            assert!(vad
                .push_frame(&silence, i * 160, Some(0.80))
                .unwrap()
                .is_none());
        }
        assert!(!vad.is_in_speech());
        assert!(vad.flush().is_none());
        assert!(vad.flush().is_none());
    }

    #[test]
    fn frame_confidence_separates_voiced_speech_from_silence_and_stationary_noise() {
        let vad = VadSegmenter::new(VadConfig::default()).unwrap();

        let silence_conf_none = vad.frame_confidence(0.0, 0.0, None);
        let silence_conf_spp = vad.frame_confidence(0.0, 0.0, Some(0.835));
        let noise_conf_spp = vad.frame_confidence(0.015, 0.0, Some(0.835));
        let speech_conf_spp = vad.frame_confidence(0.12, 18.0, Some(0.958));
        let speech_conf_none = vad.frame_confidence(0.12, 18.0, None);

        assert_eq!(silence_conf_none, 0.0);
        assert_eq!(silence_conf_spp, 0.0);
        assert!(noise_conf_spp < 0.25, "noise_conf_spp={noise_conf_spp}");
        assert!(speech_conf_spp > 0.65, "speech_conf_spp={speech_conf_spp}");
        assert!(
            speech_conf_none > 0.65,
            "speech_conf_none={speech_conf_none}"
        );
    }

    #[test]
    fn zero_pre_roll_and_reset_determinism() {
        let cfg = VadConfig {
            pre_roll_ms: 0,
            min_speech_ms: 10,
            hangover_ms: 20,
            ..VadConfig::default()
        };
        let mut vad = VadSegmenter::new(cfg).unwrap();
        let silence = vec![0.0f32; 160];

        let run = |vad: &mut VadSegmenter| -> Vec<IngressSegment> {
            let mut segments = Vec::new();
            for i in 0..40usize {
                let frame = if (10..25).contains(&i) {
                    tone_frame(SampleRate::Hz16000, 300.0, 0.25, i)
                } else {
                    silence.clone()
                };
                if let Some(seg) = vad.push_frame(&frame, (i * 160) as u64, None).unwrap() {
                    segments.push(seg);
                }
            }
            if let Some(seg) = vad.flush() {
                segments.push(seg);
            }
            segments
        };

        let first = run(&mut vad);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].start_sample, 10 * 160);
        assert_eq!(first[0].end_sample, 27 * 160);
        assert!(first[0].is_final);

        vad.reset();
        assert!(!vad.is_in_speech());
        let second = run(&mut vad);
        assert_eq!(first, second);
    }
}
