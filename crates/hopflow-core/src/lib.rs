//! Core streaming audio pre/post-processing engine for `hopflow`.
//!
//! This crate hosts the pure-Rust streaming primitives:
//! - fixed-hop framing (`FrameFramer`) and sample-accurate clock ledger
//! - pre-allocated streaming resampling
//! - zero-dependency VAD segmentation with pre-roll ring buffer
//! - streaming TTS egress crossfading, DC removal, soft limiting, and sliding-window stitching

#![forbid(unsafe_code)]

/// Crate version string from Cargo metadata.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Re-exported version of the companion `hopflow-denoise` crate.
pub const DENOISE_VERSION: &str = hopflow_denoise::VERSION;

/// Standard sample rates supported by the streaming pipeline (Hz).
pub const SUPPORTED_SAMPLE_RATES_HZ: &[u32] = &[16_000, 24_000, 44_100, 48_000];

/// Returns whether a sample rate is in the default supported set.
#[must_use]
pub fn is_supported_sample_rate(sample_rate_hz: u32) -> bool {
    SUPPORTED_SAMPLE_RATES_HZ.contains(&sample_rate_hz)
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
