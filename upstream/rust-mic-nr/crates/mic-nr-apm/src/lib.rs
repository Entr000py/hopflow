//! WebRTC APM facade for mic-nr.
//!
//! - Default / host: [`StubApm`] (identity).
//! - Feature `webrtc` on Android: narrowed C shim (`mic_nr_apm_c_*`) + prebuilt `.so`.
//! - Feature `webrtc` on non-Android: falls back to stub (build warns).
//!
//! Prebuilt WebRTC binaries are **not** vendored in this repository; see the
//! workspace `THIRD_PARTY_NOTICES.md`.

/// Adaptive digital AGC parameters (mirrors C++ `ApmAgcParams`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgcParams {
    pub headroom_db: f32,
    pub max_gain_db: f32,
    pub initial_gain_db: f32,
    pub max_gain_change_db_per_second: f32,
    pub max_output_noise_level_dbfs: f32,
}

impl AgcParams {
    /// WebRTC AdaptiveDigital stock defaults.
    pub fn stock() -> Self {
        Self {
            headroom_db: 5.0,
            max_gain_db: 50.0,
            initial_gain_db: 15.0,
            max_gain_change_db_per_second: 6.0,
            max_output_noise_level_dbfs: -50.0,
        }
    }

    /// Phase-3 tight AGC (production default).
    pub fn tight() -> Self {
        Self {
            headroom_db: 5.0,
            max_gain_db: 30.0,
            initial_gain_db: 12.0,
            max_gain_change_db_per_second: 3.0,
            max_output_noise_level_dbfs: -60.0,
        }
    }
}

/// Runtime APM configuration applied to the capture stream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApmRuntimeConfig {
    /// `-1` disables NS; `0..=3` maps to Low..VeryHigh.
    pub ns_level: i32,
    pub agc: AgcParams,
}

/// Trait used by `mic-nr-core` so APM can be stubbed or swapped.
pub trait ApmProcessor: Send {
    fn is_ready(&self) -> bool;
    fn apply_runtime_config(&mut self, config: ApmRuntimeConfig);
    fn process_capture_frame(
        &mut self,
        mono: &mut [i16],
        sample_rate_hz: i32,
    ) -> Result<(), ApmError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApmError {
    NotReady,
    ProcessFailed,
}

/// No-op APM used on host and when WebRTC is unavailable.
#[derive(Debug, Default)]
pub struct StubApm {
    config: Option<ApmRuntimeConfig>,
}

impl StubApm {
    pub fn new(ns_level: i32, agc: AgcParams) -> Self {
        Self {
            config: Some(ApmRuntimeConfig { ns_level, agc }),
        }
    }

    pub fn config(&self) -> Option<ApmRuntimeConfig> {
        self.config
    }
}

impl ApmProcessor for StubApm {
    fn is_ready(&self) -> bool {
        true
    }

    fn apply_runtime_config(&mut self, config: ApmRuntimeConfig) {
        self.config = Some(config);
    }

    fn process_capture_frame(
        &mut self,
        _mono: &mut [i16],
        _sample_rate_hz: i32,
    ) -> Result<(), ApmError> {
        Ok(())
    }
}

#[cfg(all(feature = "webrtc", target_os = "android"))]
mod ffi;
#[cfg(all(feature = "webrtc", target_os = "android"))]
mod webrtc_backend;

#[cfg(all(feature = "webrtc", target_os = "android"))]
pub use webrtc_backend::WebrtcApm;

/// Create the default APM backend for the current feature / target.
///
/// On Android with `webrtc`, returns a live WebRTC-backed processor, or a
/// not-ready stand-in when init fails — callers that need NULL-on-failure
/// should use [`try_create_default_apm`].
pub fn create_default_apm(ns_level: i32, agc: AgcParams) -> Box<dyn ApmProcessor> {
    match try_create_default_apm(ns_level, agc) {
        Some(apm) => apm,
        None => Box::new(NotReadyApm),
    }
}

/// Like [`create_default_apm`], but returns `None` if WebRTC APM failed to init.
pub fn try_create_default_apm(ns_level: i32, agc: AgcParams) -> Option<Box<dyn ApmProcessor>> {
    #[cfg(all(feature = "webrtc", target_os = "android"))]
    {
        return WebrtcApm::new(ns_level, agc).map(|a| Box::new(a) as Box<dyn ApmProcessor>);
    }
    #[cfg(not(all(feature = "webrtc", target_os = "android")))]
    {
        Some(Box::new(StubApm::new(ns_level, agc)))
    }
}

/// Sentinel used only if create path cannot return None through Box factory.
struct NotReadyApm;

impl ApmProcessor for NotReadyApm {
    fn is_ready(&self) -> bool {
        false
    }

    fn apply_runtime_config(&mut self, _config: ApmRuntimeConfig) {}

    fn process_capture_frame(
        &mut self,
        _mono: &mut [i16],
        _sample_rate_hz: i32,
    ) -> Result<(), ApmError> {
        Err(ApmError::NotReady)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_is_ready_and_passthrough() {
        let mut apm = StubApm::new(0, AgcParams::tight());
        assert!(apm.is_ready());
        let mut frame = [100i16, -100, 50];
        apm.process_capture_frame(&mut frame, 48_000).unwrap();
        assert_eq!(frame, [100, -100, 50]);
    }

    #[test]
    fn stub_apply_runtime_config() {
        let mut apm = StubApm::new(0, AgcParams::tight());
        apm.apply_runtime_config(ApmRuntimeConfig {
            ns_level: -1,
            agc: AgcParams::stock(),
        });
        let cfg = apm.config().unwrap();
        assert_eq!(cfg.ns_level, -1);
        assert_eq!(cfg.agc, AgcParams::stock());
    }

    #[test]
    fn try_create_default_on_host_is_stub() {
        let apm = try_create_default_apm(0, AgcParams::tight()).unwrap();
        assert!(apm.is_ready());
    }

    #[test]
    fn create_default_apm_on_host() {
        let mut apm = create_default_apm(1, AgcParams::stock());
        assert!(apm.is_ready());
        apm.apply_runtime_config(ApmRuntimeConfig {
            ns_level: 2,
            agc: AgcParams::tight(),
        });
        let mut frame = [1i16, 2, 3];
        apm.process_capture_frame(&mut frame, 48_000).unwrap();
    }

    #[test]
    fn not_ready_apm_errors() {
        let mut apm = NotReadyApm;
        assert!(!apm.is_ready());
        apm.apply_runtime_config(ApmRuntimeConfig {
            ns_level: 0,
            agc: AgcParams::tight(),
        });
        let mut frame = [0i16; 3];
        assert_eq!(
            apm.process_capture_frame(&mut frame, 48_000),
            Err(ApmError::NotReady)
        );
    }

    #[test]
    fn stub_default_and_agc_presets_differ() {
        let d = StubApm::default();
        assert!(d.config().is_none());
        assert_ne!(
            AgcParams::stock().max_gain_db,
            AgcParams::tight().max_gain_db
        );
    }
}
