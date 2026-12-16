//! Pure-Rust dual-mic noise reduction core.
//!
//! Implements the self-written pipeline (beamformer → coherence postfilter →
//! APM → voice enhance) at 48 kHz / 480 samples per frame. On host builds the
//! APM backend defaults to a no-op **stub**; enable the `webrtc` feature when
//! linking the Android prebuilt WebRTC Audio Processing library.
//!
//! # Example
//!
//! ```no_run
//! use mic_nr_core::{Config, Engine, FRAME_SAMPLES, STEREO_SAMPLES};
//!
//! let mut engine = Engine::new().expect("init");
//! let stereo = [0i16; STEREO_SAMPLES];
//! let mut mono = [0i16; FRAME_SAMPLES];
//! engine
//!     .process_frame(&stereo, &mut mono, &Config::natural())
//!     .expect("process");
//! ```
//!
//! See the workspace `docs/` tree for architecture and migration notes.

// DSP loops mirror the C++ reference; keep index-based forms and full float
// literals for bit-level parity rather than Clippy style rewrites.
#![allow(
    clippy::excessive_precision,
    clippy::manual_memcpy,
    clippy::manual_range_contains,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord
)]

pub mod audio_utils;
pub mod beamformer;
pub mod config;
pub mod engine;
pub mod fft;
pub mod postfilter;
pub mod voice_enhance;

pub use audio_utils::{FRAME_SAMPLES, SAMPLE_RATE_HZ, STEREO_SAMPLES};
pub use config::Config;
pub use engine::{Engine, ProcessError};
