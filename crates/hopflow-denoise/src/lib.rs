//! Pure-Rust speech enhancement modules for `hopflow`.
//!
//! Week 2 will migrate the reusable 48 kHz single-channel Wiener filter (`VoiceEnhancer` +
//! `spp_bin`), dual-mic beamformer/postfilter, real FFT, and `soft_limit` from
//! `upstream/rust-mic-nr/`.

#![forbid(unsafe_code)]

/// Crate version string from Cargo metadata.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Native processing sample rate (Hz) required by the 48 kHz `mic-nr-core` DSP path.
pub const NATIVE_SAMPLE_RATE_HZ: u32 = 48_000;

/// Native 10 ms hop size (samples) at 48 kHz.
pub const NATIVE_HOP_SAMPLES: usize = 480;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_constants_match_contract() {
        assert_eq!(VERSION, "0.1.0");
        assert_eq!(NATIVE_SAMPLE_RATE_HZ, 48_000);
        assert_eq!(NATIVE_HOP_SAMPLES, 480);
    }
}
