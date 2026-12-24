//! Validated audio domain types, error definitions, and boundary PCM conversions.

use std::fmt;

const I16_TO_F32_SCALE: f32 = 1.0 / 32_768.0;

/// Supported streaming audio sample rates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum SampleRate {
    /// 16 kHz (standard ASR input rate).
    Hz16000 = 16_000,
    /// 24 kHz (standard streaming TTS output rate).
    Hz24000 = 24_000,
    /// 44.1 kHz (consumer audio rate).
    Hz44100 = 44_100,
    /// 48 kHz (native denoiser and microphone capture rate).
    Hz48000 = 48_000,
}

impl SampleRate {
    /// All supported sample rates in ascending order.
    pub const ALL: [Self; 4] = [Self::Hz16000, Self::Hz24000, Self::Hz44100, Self::Hz48000];

    /// Parses a raw sample rate in Hz into a validated [`SampleRate`].
    pub const fn from_hz(hz: u32) -> Result<Self, HopflowError> {
        match hz {
            16_000 => Ok(Self::Hz16000),
            24_000 => Ok(Self::Hz24000),
            44_100 => Ok(Self::Hz44100),
            48_000 => Ok(Self::Hz48000),
            _ => Err(HopflowError::UnsupportedSampleRate(hz)),
        }
    }

    /// Returns the sample rate in Hz.
    #[must_use]
    pub const fn as_hz(self) -> u32 {
        self as u32
    }

    /// Returns the exact number of per-channel samples in a 10 ms frame.
    #[must_use]
    pub const fn samples_per_10ms(self) -> usize {
        match self {
            Self::Hz16000 => 160,
            Self::Hz24000 => 240,
            Self::Hz44100 => 441,
            Self::Hz48000 => 480,
        }
    }
}

impl TryFrom<u32> for SampleRate {
    type Error = HopflowError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::from_hz(value)
    }
}

impl From<SampleRate> for u32 {
    fn from(rate: SampleRate) -> Self {
        rate.as_hz()
    }
}

impl fmt::Display for SampleRate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} Hz", self.as_hz())
    }
}

/// Supported audio channel layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u16)]
pub enum Channels {
    /// Single-channel mono audio.
    Mono = 1,
    /// Two-channel interleaved stereo audio.
    Stereo = 2,
}

impl Channels {
    /// Parses a raw channel count into a validated [`Channels`].
    pub const fn from_count(count: usize) -> Result<Self, HopflowError> {
        match count {
            1 => Ok(Self::Mono),
            2 => Ok(Self::Stereo),
            _ => Err(HopflowError::UnsupportedChannels(count)),
        }
    }

    /// Returns the channel count as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Returns the channel count as `u16`.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }
}

impl TryFrom<u16> for Channels {
    type Error = HopflowError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        Self::from_count(usize::from(value))
    }
}

impl TryFrom<usize> for Channels {
    type Error = HopflowError;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        Self::from_count(value)
    }
}

impl From<Channels> for usize {
    fn from(channels: Channels) -> Self {
        channels.as_usize()
    }
}

impl From<Channels> for u16 {
    fn from(channels: Channels) -> Self {
        channels.as_u16()
    }
}

impl fmt::Display for Channels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mono => f.write_str("mono"),
            Self::Stereo => f.write_str("stereo"),
        }
    }
}

/// Errors produced by `hopflow-core` boundary validation and DSP primitives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HopflowError {
    /// Sample rate is outside the supported set (`16000`, `24000`, `44100`, `48000`).
    UnsupportedSampleRate(u32),
    /// Channel count is outside the supported set (`1` or `2`).
    UnsupportedChannels(usize),
    /// Requested frame size in per-channel samples is invalid (e.g., `0` or overflows).
    InvalidFrameSamples(usize),
    /// Input frame length does not match the expected fixed hop size.
    InvalidFrameLength {
        /// Expected frame length in samples.
        expected: usize,
        /// Actual slice length in samples.
        actual: usize,
    },
    /// VAD configuration parameter or frame metadata is invalid.
    InvalidVadConfig(&'static str),
    /// Ingress pipeline configuration is invalid or incompatible with the chosen enhancer mode.
    InvalidIngressConfig(&'static str),
    /// Leading-silence trimmer configuration is invalid.
    InvalidTrimmerConfig(&'static str),
    /// Loudness normalizer configuration is invalid.
    InvalidLoudnessConfig(&'static str),
    /// Speech enhancer initialization or processing failed.
    Denoise(hopflow_denoise::DenoiseError),
    /// Interleaved sample slice length is not a multiple of the channel count.
    UnalignedInterleavedLength {
        /// Actual slice length in scalar samples.
        len: usize,
        /// Configured channel count.
        channels: usize,
    },
    /// Little-endian 16-bit PCM byte slice has an odd length.
    InvalidPcmBytesLength(usize),
    /// Crossfade duration in milliseconds is negative, NaN, infinite, or out of range.
    InvalidCrossfadeMs,
    /// Output frame duration in milliseconds is non-positive, NaN, infinite, or out of range.
    InvalidFrameMs,
    /// Jitter buffer capacity in milliseconds is non-positive, NaN, infinite, or smaller than one frame.
    InvalidJitterCapacityMs,
    /// Soft-limiter threshold is outside `(0.0, 1.0]` or NaN.
    InvalidLimiterThreshold,
    /// Sliding-window stitcher configuration is invalid.
    InvalidSlidingWindowConfig {
        /// Configured or requested emitted frames per step.
        emit_every_frames: usize,
        /// Configured or actual decode window length in frames.
        decode_window_frames: usize,
        /// Samples per codec frame.
        samples_per_frame: usize,
    },
    /// Decoded audio window contains fewer samples than required by the stitcher step.
    DecodedWindowTooShort {
        /// Actual slice length in samples.
        actual: usize,
        /// Minimum required slice length in samples.
        required: usize,
    },
    /// Resampler construction failed.
    ResamplerInit(String),
    /// Resampler processing failed.
    ResamplerProcess(String),
}

impl fmt::Display for HopflowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSampleRate(hz) => {
                write!(
                    f,
                    "unsupported sample rate {hz} Hz (expected 16000, 24000, 44100, or 48000)"
                )
            }
            Self::UnsupportedChannels(count) => {
                write!(f, "unsupported channel count {count} (expected 1 or 2)")
            }
            Self::InvalidFrameSamples(samples) => {
                write!(f, "invalid frame size {samples} samples per channel")
            }
            Self::InvalidFrameLength { expected, actual } => {
                write!(
                    f,
                    "invalid frame length {actual} (expected {expected} samples)"
                )
            }
            Self::InvalidVadConfig(msg) => write!(f, "invalid VAD configuration: {msg}"),
            Self::InvalidIngressConfig(msg) => {
                write!(f, "invalid ingress configuration: {msg}")
            }
            Self::InvalidTrimmerConfig(msg) => {
                write!(f, "invalid leading-silence trimmer configuration: {msg}")
            }
            Self::InvalidLoudnessConfig(msg) => {
                write!(f, "invalid loudness normalizer configuration: {msg}")
            }
            Self::Denoise(err) => write!(f, "speech enhancer error: {err}"),
            Self::UnalignedInterleavedLength { len, channels } => {
                write!(
                    f,
                    "interleaved slice length {len} is not a multiple of {channels} channels"
                )
            }
            Self::InvalidPcmBytesLength(len) => {
                write!(f, "16-bit PCM byte length {len} must be even")
            }
            Self::InvalidCrossfadeMs => {
                f.write_str("crossfade duration in ms must be finite and non-negative")
            }
            Self::InvalidFrameMs => {
                f.write_str("frame duration in ms must be finite and greater than zero")
            }
            Self::InvalidJitterCapacityMs => f.write_str(
                "jitter buffer capacity in ms must be finite, positive, and at least one frame",
            ),
            Self::InvalidLimiterThreshold => {
                f.write_str("soft-limiter threshold must be finite and within (0.0, 1.0]")
            }
            Self::InvalidSlidingWindowConfig {
                emit_every_frames,
                decode_window_frames,
                samples_per_frame,
            } => {
                write!(
                    f,
                    "invalid sliding window config (emit_every_frames={emit_every_frames}, decode_window_frames={decode_window_frames}, samples_per_frame={samples_per_frame})"
                )
            }
            Self::DecodedWindowTooShort { actual, required } => {
                write!(
                    f,
                    "decoded window length {actual} is shorter than required {required} samples"
                )
            }
            Self::ResamplerInit(msg) => write!(f, "failed to initialize resampler: {msg}"),
            Self::ResamplerProcess(msg) => write!(f, "resampler processing failed: {msg}"),
        }
    }
}

impl std::error::Error for HopflowError {}

impl From<hopflow_denoise::DenoiseError> for HopflowError {
    fn from(err: hopflow_denoise::DenoiseError) -> Self {
        Self::Denoise(err)
    }
}

/// Converts signed 16-bit PCM samples into normalized `f32` samples (`[-1.0, 1.0)`),
/// reusing the caller-owned buffer.
pub fn i16_slice_to_f32(input: &[i16], out: &mut Vec<f32>) {
    out.clear();
    out.reserve(input.len());
    out.extend(input.iter().map(|&s| f32::from(s) * I16_TO_F32_SCALE));
}

/// Converts little-endian signed 16-bit PCM bytes into normalized `f32` samples (`[-1.0, 1.0)`),
/// reusing the caller-owned buffer.
pub fn i16_le_bytes_to_f32(bytes: &[u8], out: &mut Vec<f32>) -> Result<(), HopflowError> {
    if bytes.len() % 2 != 0 {
        return Err(HopflowError::InvalidPcmBytesLength(bytes.len()));
    }
    out.clear();
    out.reserve(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let sample = i16::from_le_bytes([pair[0], pair[1]]);
        out.push(f32::from(sample) * I16_TO_F32_SCALE);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_rate_validation_and_10ms_counts() {
        assert_eq!(SampleRate::try_from(16_000), Ok(SampleRate::Hz16000));
        assert_eq!(SampleRate::try_from(24_000), Ok(SampleRate::Hz24000));
        assert_eq!(SampleRate::try_from(44_100), Ok(SampleRate::Hz44100));
        assert_eq!(SampleRate::try_from(48_000), Ok(SampleRate::Hz48000));
        assert_eq!(
            SampleRate::try_from(8_000),
            Err(HopflowError::UnsupportedSampleRate(8_000))
        );

        assert_eq!(SampleRate::Hz16000.samples_per_10ms(), 160);
        assert_eq!(SampleRate::Hz24000.samples_per_10ms(), 240);
        assert_eq!(SampleRate::Hz44100.samples_per_10ms(), 441);
        assert_eq!(SampleRate::Hz48000.samples_per_10ms(), 480);
        assert_eq!(u32::from(SampleRate::Hz48000), 48_000);
    }

    #[test]
    fn channels_validation() {
        assert_eq!(Channels::try_from(1u16), Ok(Channels::Mono));
        assert_eq!(Channels::try_from(2u16), Ok(Channels::Stereo));
        assert_eq!(
            Channels::try_from(0u16),
            Err(HopflowError::UnsupportedChannels(0))
        );
        assert_eq!(
            Channels::from_count(3),
            Err(HopflowError::UnsupportedChannels(3))
        );
        assert_eq!(Channels::Mono.as_usize(), 1);
        assert_eq!(Channels::Stereo.as_usize(), 2);
    }

    #[test]
    fn i16_slice_conversion_normalizes_and_reuses_capacity() {
        let mut out = Vec::with_capacity(16);
        out.push(42.0);
        let cap_before = out.capacity();

        let input = [i16::MIN, -16_384, 0, 16_384, i16::MAX];
        i16_slice_to_f32(&input, &mut out);

        assert_eq!(out.capacity(), cap_before);
        assert_eq!(out.len(), 5);
        assert_eq!(out[0], -1.0);
        assert_eq!(out[1], -0.5);
        assert_eq!(out[2], 0.0);
        assert_eq!(out[3], 0.5);
        assert!((out[4] - (32_767.0 / 32_768.0)).abs() < 1e-7);
    }

    #[test]
    fn i16_le_bytes_conversion_and_odd_length_rejection() {
        let samples = [i16::MIN, -1, 0, 1, i16::MAX];
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }

        let mut from_bytes = Vec::new();
        let mut from_slice = Vec::new();
        i16_le_bytes_to_f32(&bytes, &mut from_bytes).unwrap();
        i16_slice_to_f32(&samples, &mut from_slice);
        assert_eq!(from_bytes, from_slice);

        let err = i16_le_bytes_to_f32(&[0u8, 1, 2], &mut from_bytes);
        assert_eq!(err, Err(HopflowError::InvalidPcmBytesLength(3)));
        assert_eq!(from_bytes, from_slice);
    }
}
