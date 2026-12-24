//! Pure-Rust 48 kHz speech enhancement and dual-microphone DSP modules for `hopflow`.
//!
//! Adapted from `upstream/rust-mic-nr/crates/mic-nr-core` with zero external dependencies:
//! - single-channel 16-band Wiener [`VoiceEnhancer`] exposing per-bin `spp_bin` and 300-3400 Hz
//!   speech presence probability
//! - dual-mic GCC-PHAT [`Beamformer`] and STFT [`CoherencePostfilter`]
//! - unified [`SpeechEnhancer`] supporting `Off`, `MonoWiener`, and `DualMic` modes with accurate
//!   overlap-add delay reporting and zero-allocation `reset()`

#![forbid(unsafe_code)]

pub mod audio_utils;
pub mod beamformer;
pub mod enhancer;
pub mod fft;
pub mod postfilter;
pub mod voice_enhance;

pub use audio_utils::{
    soft_limit_pcm16, NATIVE_HOP_SAMPLES, NATIVE_SAMPLE_RATE_HZ, NATIVE_STEREO_SAMPLES,
};
pub use beamformer::Beamformer;
pub use enhancer::{
    DenoiseError, DualMicConfig, EnhancerMode, FrameMetrics, MonoWienerConfig, SpeechEnhancer,
};
pub use postfilter::CoherencePostfilter;
pub use voice_enhance::VoiceEnhancer;

/// Crate version string from Cargo metadata.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_constants_match_contract() {
        assert_eq!(VERSION, "0.1.0");
        assert_eq!(NATIVE_SAMPLE_RATE_HZ, 48_000);
        assert_eq!(NATIVE_HOP_SAMPLES, 480);
        assert_eq!(NATIVE_STEREO_SAMPLES, 960);
    }
}
