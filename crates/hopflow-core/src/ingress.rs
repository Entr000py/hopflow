//! Streaming speech ingress pipeline connecting framing, automatic resampling around
//! 48 kHz `hopflow-denoise` enhancement, sample-accurate delay compensation, and VAD segmentation.

use hopflow_denoise::{
    EnhancerMode, MonoWienerConfig, SpeechEnhancer, NATIVE_HOP_SAMPLES, NATIVE_STEREO_SAMPLES,
};

use crate::clock::SampleClock;
use crate::framer::FrameFramer;
use crate::resampler::StreamingResampler;
use crate::types::{i16_le_bytes_to_f32, i16_slice_to_f32, Channels, HopflowError, SampleRate};
use crate::vad::{IngressSegment, VadConfig, VadSegmenter};

const ZERO_STEREO_HOP: [f32; NATIVE_STEREO_SAMPLES] = [0.0; NATIVE_STEREO_SAMPLES];

/// Configuration for [`IngressPipeline`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IngressConfig {
    /// Input PCM sample rate.
    pub in_rate: SampleRate,
    /// Output segment PCM sample rate.
    pub out_rate: SampleRate,
    /// Input channel layout (`Mono` for `Off`/`MonoWiener`, `Stereo` for `DualMic`).
    pub channels: Channels,
    /// Speech enhancement mode executed in the pipeline.
    pub enhancer: EnhancerMode,
    /// Voice activity detection and segmentation parameters.
    ///
    /// During [`IngressPipeline::new`], `vad.sample_rate` is synchronized to `out_rate`.
    pub vad: VadConfig,
}

impl Default for IngressConfig {
    fn default() -> Self {
        Self {
            in_rate: SampleRate::Hz48000,
            out_rate: SampleRate::Hz16000,
            channels: Channels::Mono,
            enhancer: EnhancerMode::MonoWiener(MonoWienerConfig::default()),
            vad: VadConfig::default(),
        }
    }
}

struct EnhancerChain {
    enhancer: SpeechEnhancer,
    mono_scratch: [f32; NATIVE_HOP_SAMPLES],
    post_resampler: StreamingResampler,
}

impl EnhancerChain {
    fn process_hop(
        &mut self,
        channels: Channels,
        frame: &[f32],
        sink: &mut OutputSink,
        propagate_spp: bool,
        segments: &mut Vec<IngressSegment>,
    ) -> Result<(), HopflowError> {
        let metrics = match channels {
            Channels::Mono => {
                self.mono_scratch.copy_from_slice(frame);
                self.enhancer.process_mono_f32(&mut self.mono_scratch)?
            }
            Channels::Stereo => self
                .enhancer
                .process_stereo_f32(frame, &mut self.mono_scratch)?,
        };
        let spp = if propagate_spp {
            metrics.speech_prob
        } else {
            None
        };
        let post_out = self.post_resampler.push(&self.mono_scratch)?;
        sink.push_samples(post_out, spp, segments)
    }

    fn drain_ola_and_post(
        &mut self,
        channels: Channels,
        sink: &mut OutputSink,
        segments: &mut Vec<IngressSegment>,
    ) -> Result<(), HopflowError> {
        let drain_hops = self.enhancer.delay_samples() / NATIVE_HOP_SAMPLES;
        for _ in 0..drain_hops {
            match channels {
                Channels::Mono => {
                    self.mono_scratch.fill(0.0);
                    self.enhancer.process_mono_f32(&mut self.mono_scratch)?;
                }
                Channels::Stereo => {
                    self.enhancer
                        .process_stereo_f32(&ZERO_STEREO_HOP, &mut self.mono_scratch)?;
                }
            }
            let post_out = self.post_resampler.push(&self.mono_scratch)?;
            sink.push_samples(post_out, None, segments)?;
        }

        let post_tail = self.post_resampler.flush()?;
        sink.push_samples(post_tail, None, segments)
    }

    fn reset(&mut self) {
        self.enhancer.reset();
        self.mono_scratch.fill(0.0);
        self.post_resampler.reset();
    }
}

struct Enhanced48kStage {
    pre_resampler: StreamingResampler,
    enhancer_framer: FrameFramer,
    chain: EnhancerChain,
}

enum IngressStage {
    Direct { resampler: StreamingResampler },
    Enhanced48k(Box<Enhanced48kStage>),
}

struct OutputSink {
    out_framer: FrameFramer,
    clock: SampleClock,
    vad: VadSegmenter,
    warmup_remaining: u64,
    aligned_out_samples: u64,
}

impl OutputSink {
    fn push_samples(
        &mut self,
        samples: &[f32],
        spp: Option<f32>,
        segments: &mut Vec<IngressSegment>,
    ) -> Result<(), HopflowError> {
        if samples.is_empty() {
            return Ok(());
        }

        self.clock.advance(samples.len() as u64);

        let usable = if self.warmup_remaining > 0 {
            let skip = (samples.len() as u64).min(self.warmup_remaining) as usize;
            self.warmup_remaining -= skip as u64;
            &samples[skip..]
        } else {
            samples
        };

        if usable.is_empty() {
            return Ok(());
        }

        let out_hop = self.out_framer.frame_samples() as u64;
        let vad = &mut self.vad;
        let aligned = &mut self.aligned_out_samples;
        let mut vad_err: Option<HopflowError> = None;

        self.out_framer.push(usable, |frame| {
            if vad_err.is_some() {
                return;
            }
            let frame_start = *aligned;
            *aligned += out_hop;
            match vad.push_frame(frame, frame_start, spp) {
                Ok(Some(seg)) => segments.push(seg),
                Ok(None) => {}
                Err(err) => vad_err = Some(err),
            }
        })?;

        if let Some(err) = vad_err {
            return Err(err);
        }
        Ok(())
    }

    fn flush_tail(&mut self, segments: &mut Vec<IngressSegment>) -> Result<(), HopflowError> {
        if self.out_framer.pending_samples() > 0 {
            let out_hop = self.out_framer.frame_samples() as u64;
            let vad = &mut self.vad;
            let aligned = &mut self.aligned_out_samples;
            let mut vad_err: Option<HopflowError> = None;

            self.out_framer.flush_zero_padded(|frame| {
                let frame_start = *aligned;
                *aligned += out_hop;
                match vad.push_frame(frame, frame_start, None) {
                    Ok(Some(seg)) => segments.push(seg),
                    Ok(None) => {}
                    Err(err) => vad_err = Some(err),
                }
            });

            if let Some(err) = vad_err {
                return Err(err);
            }
        }

        if let Some(seg) = self.vad.flush() {
            segments.push(seg);
        }

        self.out_framer.reset();
        self.warmup_remaining = self.clock.delay_samples();
        Ok(())
    }

    fn reset(&mut self) {
        self.out_framer.reset();
        self.clock.reset();
        self.vad.reset();
        self.warmup_remaining = self.clock.delay_samples();
        self.aligned_out_samples = 0;
    }
}

/// Complete pure-Rust streaming speech ingress pipeline.
///
/// Orchestrates optional pre-resampling to 48 kHz, 48 kHz speech enhancement
/// (`Off`, `MonoWiener`, or `DualMic`), post-resampling to the target output rate,
/// exact algorithmic delay trimming, and adaptive VAD speech segmentation.
pub struct IngressPipeline {
    config: IngressConfig,
    stage: IngressStage,
    sink: OutputSink,
    pcm_scratch: Vec<f32>,
    has_unflushed_input: bool,
}

impl IngressPipeline {
    /// Validates `config`, registers all stage delays, and pre-allocates internal buffers.
    pub fn new(mut config: IngressConfig) -> Result<Self, HopflowError> {
        validate_channel_mode(config.enhancer, config.channels)?;
        config.vad.sample_rate = config.out_rate;

        let vad = VadSegmenter::new(config.vad)?;
        let out_framer = FrameFramer::new(config.out_rate.samples_per_10ms(), Channels::Mono)?;
        let mut clock = SampleClock::new(config.out_rate);

        let stage = match config.enhancer {
            EnhancerMode::Off => {
                let resampler =
                    StreamingResampler::new(config.in_rate, config.out_rate, Channels::Mono)?;
                clock.add_delay_samples(resampler.output_delay_samples() as u64, config.out_rate);
                IngressStage::Direct { resampler }
            }
            EnhancerMode::MonoWiener(_) | EnhancerMode::DualMic(_) => {
                let enhancer = SpeechEnhancer::new(config.enhancer)?;
                let pre_resampler =
                    StreamingResampler::new(config.in_rate, SampleRate::Hz48000, config.channels)?;
                let enhancer_framer = FrameFramer::new(NATIVE_HOP_SAMPLES, config.channels)?;
                let post_resampler =
                    StreamingResampler::new(SampleRate::Hz48000, config.out_rate, Channels::Mono)?;

                clock.add_delay_samples(
                    pre_resampler.output_delay_samples() as u64,
                    SampleRate::Hz48000,
                );
                clock.add_delay_samples(enhancer.delay_samples() as u64, SampleRate::Hz48000);
                clock.add_delay_samples(
                    post_resampler.output_delay_samples() as u64,
                    config.out_rate,
                );

                IngressStage::Enhanced48k(Box::new(Enhanced48kStage {
                    pre_resampler,
                    enhancer_framer,
                    chain: EnhancerChain {
                        enhancer,
                        mono_scratch: [0.0; NATIVE_HOP_SAMPLES],
                        post_resampler,
                    },
                }))
            }
        };

        let warmup_remaining = clock.delay_samples();
        let pcm_scratch_cap = config.in_rate.samples_per_10ms() * config.channels.as_usize() * 2;

        Ok(Self {
            config,
            stage,
            sink: OutputSink {
                out_framer,
                clock,
                vad,
                warmup_remaining,
                aligned_out_samples: 0,
            },
            pcm_scratch: Vec::with_capacity(pcm_scratch_cap),
            has_unflushed_input: false,
        })
    }

    /// Pushes arbitrary-length interleaved normalized `f32` PCM samples and returns any completed
    /// speech segments.
    pub fn push(&mut self, pcm_interleaved: &[f32]) -> Result<Vec<IngressSegment>, HopflowError> {
        let ch = self.config.channels.as_usize();
        if pcm_interleaved.len() % ch != 0 {
            return Err(HopflowError::UnalignedInterleavedLength {
                len: pcm_interleaved.len(),
                channels: ch,
            });
        }
        if pcm_interleaved.is_empty() {
            return Ok(Vec::new());
        }

        self.has_unflushed_input = true;
        let mut segments = Vec::new();

        match &mut self.stage {
            IngressStage::Direct { resampler } => {
                let resampled = resampler.push(pcm_interleaved)?;
                self.sink.push_samples(resampled, None, &mut segments)?;
            }
            IngressStage::Enhanced48k(enhanced) => {
                let Enhanced48kStage {
                    pre_resampler,
                    enhancer_framer,
                    chain,
                } = &mut **enhanced;

                let pre_out = pre_resampler.push(pcm_interleaved)?;
                let channels = self.config.channels;
                let sink = &mut self.sink;
                let mut hop_err: Option<HopflowError> = None;

                enhancer_framer.push(pre_out, |frame| {
                    if hop_err.is_some() {
                        return;
                    }
                    if let Err(err) = chain.process_hop(channels, frame, sink, true, &mut segments)
                    {
                        hop_err = Some(err);
                    }
                })?;

                if let Some(err) = hop_err {
                    return Err(err);
                }
            }
        }

        Ok(segments)
    }

    /// Converts interleaved signed 16-bit PCM samples into normalized `f32` using a reusable
    /// scratch buffer and pushes them through the pipeline.
    pub fn push_i16(
        &mut self,
        pcm_interleaved: &[i16],
    ) -> Result<Vec<IngressSegment>, HopflowError> {
        let ch = self.config.channels.as_usize();
        if pcm_interleaved.len() % ch != 0 {
            return Err(HopflowError::UnalignedInterleavedLength {
                len: pcm_interleaved.len(),
                channels: ch,
            });
        }
        if pcm_interleaved.is_empty() {
            return Ok(Vec::new());
        }

        let mut scratch = std::mem::take(&mut self.pcm_scratch);
        i16_slice_to_f32(pcm_interleaved, &mut scratch);
        let result = self.push(&scratch);
        self.pcm_scratch = scratch;
        result
    }

    /// Converts little-endian signed 16-bit PCM bytes into normalized `f32` using a reusable
    /// scratch buffer and pushes them through the pipeline.
    pub fn push_i16_le_bytes(&mut self, bytes: &[u8]) -> Result<Vec<IngressSegment>, HopflowError> {
        if bytes.len() % 2 != 0 {
            return Err(HopflowError::InvalidPcmBytesLength(bytes.len()));
        }
        let sample_count = bytes.len() / 2;
        let ch = self.config.channels.as_usize();
        if sample_count % ch != 0 {
            return Err(HopflowError::UnalignedInterleavedLength {
                len: sample_count,
                channels: ch,
            });
        }
        if bytes.is_empty() {
            return Ok(Vec::new());
        }

        let mut scratch = std::mem::take(&mut self.pcm_scratch);
        i16_le_bytes_to_f32(bytes, &mut scratch)?;
        let result = self.push(&scratch);
        self.pcm_scratch = scratch;
        result
    }

    /// Drains all buffered resampler, overlap-add, framer, and VAD state at end-of-stream.
    ///
    /// Calling `flush` repeatedly without intervening non-empty input is idempotent and returns
    /// an empty vector.
    pub fn flush(&mut self) -> Result<Vec<IngressSegment>, HopflowError> {
        if !self.has_unflushed_input {
            return Ok(Vec::new());
        }

        let mut segments = Vec::new();
        let channels = self.config.channels;

        match &mut self.stage {
            IngressStage::Direct { resampler } => {
                let tail = resampler.flush()?;
                self.sink.push_samples(tail, None, &mut segments)?;
                self.sink.flush_tail(&mut segments)?;
                resampler.reset();
            }
            IngressStage::Enhanced48k(enhanced) => {
                let Enhanced48kStage {
                    pre_resampler,
                    enhancer_framer,
                    chain,
                } = &mut **enhanced;

                let sink = &mut self.sink;
                let mut hop_err: Option<HopflowError> = None;

                let pre_tail = pre_resampler.flush()?;
                enhancer_framer.push(pre_tail, |frame| {
                    if hop_err.is_some() {
                        return;
                    }
                    if let Err(err) = chain.process_hop(channels, frame, sink, true, &mut segments)
                    {
                        hop_err = Some(err);
                    }
                })?;
                if let Some(err) = hop_err {
                    return Err(err);
                }

                enhancer_framer.flush_zero_padded(|frame| {
                    if hop_err.is_some() {
                        return;
                    }
                    if let Err(err) = chain.process_hop(channels, frame, sink, false, &mut segments)
                    {
                        hop_err = Some(err);
                    }
                });
                if let Some(err) = hop_err {
                    return Err(err);
                }

                chain.drain_ola_and_post(channels, sink, &mut segments)?;
                sink.flush_tail(&mut segments)?;

                pre_resampler.reset();
                enhancer_framer.reset();
                chain.reset();
            }
        }

        self.has_unflushed_input = false;
        Ok(segments)
    }

    /// Resets all DSP, framing, clock, and VAD state to `t = 0` while retaining heap allocations.
    pub fn reset(&mut self) {
        match &mut self.stage {
            IngressStage::Direct { resampler } => resampler.reset(),
            IngressStage::Enhanced48k(enhanced) => {
                enhanced.pre_resampler.reset();
                enhanced.enhancer_framer.reset();
                enhanced.chain.reset();
            }
        }
        self.sink.reset();
        self.pcm_scratch.clear();
        self.has_unflushed_input = false;
    }

    /// Returns the effective pipeline configuration (with `vad.sample_rate == out_rate`).
    #[must_use]
    pub const fn config(&self) -> &IngressConfig {
        &self.config
    }

    /// Returns the output-domain sample clock ledger.
    #[must_use]
    pub const fn clock(&self) -> &SampleClock {
        &self.sink.clock
    }

    /// Returns total registered algorithmic delay in output samples.
    #[must_use]
    pub const fn total_delay_samples(&self) -> u64 {
        self.sink.clock.delay_samples()
    }

    /// Returns total registered algorithmic delay in milliseconds.
    #[must_use]
    pub fn total_delay_ms(&self) -> f64 {
        self.sink
            .clock
            .sample_to_ms(self.sink.clock.delay_samples())
    }

    /// Returns whether the VAD is currently accumulating an active speech segment.
    #[must_use]
    pub const fn is_in_speech(&self) -> bool {
        self.sink.vad.is_in_speech()
    }
}

fn validate_channel_mode(enhancer: EnhancerMode, channels: Channels) -> Result<(), HopflowError> {
    match (enhancer, channels) {
        (EnhancerMode::Off, Channels::Mono)
        | (EnhancerMode::MonoWiener(_), Channels::Mono)
        | (EnhancerMode::DualMic(_), Channels::Stereo) => Ok(()),
        (EnhancerMode::Off, Channels::Stereo) => Err(HopflowError::InvalidIngressConfig(
            "enhancer mode Off requires mono input",
        )),
        (EnhancerMode::MonoWiener(_), Channels::Stereo) => Err(HopflowError::InvalidIngressConfig(
            "enhancer mode MonoWiener requires mono input",
        )),
        (EnhancerMode::DualMic(_), Channels::Mono) => Err(HopflowError::InvalidIngressConfig(
            "enhancer mode DualMic requires stereo input",
        )),
    }
}

#[cfg(test)]
mod tests {
    use hopflow_denoise::DualMicConfig;

    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn ingress_pipeline_is_send() {
        assert_send::<IngressPipeline>();
    }

    #[test]
    fn synchronizes_vad_sample_rate_to_out_rate() {
        let cfg = IngressConfig {
            in_rate: SampleRate::Hz48000,
            out_rate: SampleRate::Hz24000,
            channels: Channels::Mono,
            enhancer: EnhancerMode::Off,
            vad: VadConfig {
                sample_rate: SampleRate::Hz16000,
                ..VadConfig::default()
            },
        };
        let pipeline = IngressPipeline::new(cfg).unwrap();
        assert_eq!(pipeline.config().vad.sample_rate, SampleRate::Hz24000);
        assert_eq!(pipeline.clock().sample_rate(), SampleRate::Hz24000);
    }

    #[test]
    fn rejects_invalid_channel_enhancer_combinations_and_bad_gain_floor() {
        let bad_combos = [
            (EnhancerMode::Off, Channels::Stereo),
            (
                EnhancerMode::MonoWiener(MonoWienerConfig::default()),
                Channels::Stereo,
            ),
            (
                EnhancerMode::DualMic(DualMicConfig::default()),
                Channels::Mono,
            ),
        ];

        for (enhancer, channels) in bad_combos {
            let err = IngressPipeline::new(IngressConfig {
                enhancer,
                channels,
                ..IngressConfig::default()
            })
            .err()
            .unwrap();
            assert!(matches!(err, HopflowError::InvalidIngressConfig(_)));
        }

        let err = IngressPipeline::new(IngressConfig {
            enhancer: EnhancerMode::MonoWiener(MonoWienerConfig { gain_floor: 0.0 }),
            ..IngressConfig::default()
        })
        .err()
        .unwrap();
        assert!(matches!(err, HopflowError::Denoise(_)));
    }

    #[test]
    fn empty_pushes_and_idle_flush_return_empty() {
        let mut pipeline = IngressPipeline::new(IngressConfig::default()).unwrap();
        assert!(pipeline.push(&[]).unwrap().is_empty());
        assert!(pipeline.push_i16(&[]).unwrap().is_empty());
        assert!(pipeline.push_i16_le_bytes(&[]).unwrap().is_empty());
        assert!(pipeline.flush().unwrap().is_empty());
        assert_eq!(pipeline.clock().raw_samples(), 0);
        assert!(!pipeline.is_in_speech());
    }
}
