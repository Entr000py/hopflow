//! Core streaming audio pre/post-processing engine for `hopflow`.
//!
//! This crate hosts the pure-Rust streaming primitives:
//! - validated audio domain types and PCM boundary conversion
//! - fixed-hop framing (`FrameFramer`) and sample-accurate clock ledger (`SampleClock`)
//! - pre-allocated streaming resampling (`StreamingResampler`)
//! - zero-dependency VAD segmentation with pre-roll ring buffer
//! - streaming TTS egress crossfading, DC removal, soft limiting, and sliding-window stitching

#![forbid(unsafe_code)]

pub mod clock;
pub mod dsp;
pub mod egress;
pub mod framer;
pub mod ingress;
pub mod loudness;
pub mod resampler;
pub mod stitcher;
pub mod trimmer;
pub mod types;
pub mod vad;

pub use clock::SampleClock;
pub use dsp::{
    soft_limit_in_place, soft_limit_sample, CrossfadeWindow, DcBlocker,
    DEFAULT_EGRESS_LIMITER_THRESHOLD, MIC_NR_LIMITER_THRESHOLD_NORM,
};
pub use egress::{EgressConfig, EgressPipeline};
pub use framer::FrameFramer;
pub use hopflow_denoise::{DualMicConfig, EnhancerMode, MonoWienerConfig};
pub use ingress::{IngressConfig, IngressPipeline};
pub use loudness::{measure_k_weighted_lufs, LoudnessConfig, LoudnessNormalizer};
pub use resampler::StreamingResampler;
pub use stitcher::{SlidingWindowConfig, SlidingWindowStitcher};
pub use trimmer::{LeadingSilenceConfig, LeadingSilenceTrimmer};
pub use types::{i16_le_bytes_to_f32, i16_slice_to_f32, Channels, HopflowError, SampleRate};
pub use vad::{IngressSegment, VadConfig, VadSegmenter};

/// Crate version string from Cargo metadata.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Re-exported version of the companion `hopflow-denoise` crate.
pub const DENOISE_VERSION: &str = hopflow_denoise::VERSION;

/// Standard sample rates supported by the streaming pipeline (Hz).
pub const SUPPORTED_SAMPLE_RATES_HZ: &[u32] = &[16_000, 24_000, 44_100, 48_000];

/// Returns whether a sample rate is in the default supported set.
#[must_use]
pub fn is_supported_sample_rate(sample_rate_hz: u32) -> bool {
    SampleRate::from_hz(sample_rate_hz).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_sample_rates_smoke() {
        assert_eq!(VERSION, "0.1.0");
        assert_eq!(VERSION, DENOISE_VERSION);
        assert!(is_supported_sample_rate(16_000));
        assert!(is_supported_sample_rate(24_000));
        assert!(is_supported_sample_rate(44_100));
        assert!(is_supported_sample_rate(48_000));
        assert!(!is_supported_sample_rate(8_000));
    }
}
