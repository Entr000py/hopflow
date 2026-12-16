//! Pipeline orchestrator (mirrors `mic_nr_engine.cpp`).

use mic_nr_apm::{try_create_default_apm, AgcParams, ApmProcessor, ApmRuntimeConfig};

use crate::audio_utils::{FRAME_SAMPLES, SAMPLE_RATE_HZ, STEREO_SAMPLES};
use crate::beamformer::Beamformer;
use crate::config::{Config, AGC_PROFILE_TIGHT, NS_LEVEL_DEFAULT};
use crate::postfilter::CoherencePostfilter;
use crate::voice_enhance::VoiceEnhancer;

/// Errors returned by [`Engine::process_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessError {
    /// Buffer lengths do not match [`FRAME_SAMPLES`] / [`STEREO_SAMPLES`].
    InvalidArg,
    /// APM (or another stage) reported a processing failure.
    ProcessFailed,
}

/// Dual-mic noise-reduction engine.
///
/// Owns beamformer, postfilter, voice enhancer, and the APM backend. Create with
/// [`Engine::new`]; process interleaved stereo PCM16 frames with
/// [`Engine::process_frame`].
pub struct Engine {
    beamformer: Beamformer,
    postfilter: CoherencePostfilter,
    voice_enhancer: VoiceEnhancer,
    apm: Box<dyn ApmProcessor>,
    applied_ns_level: i32,
    applied_agc_profile: i32,
}

impl Engine {
    /// Allocate a new engine.
    ///
    /// Returns `None` when the APM backend fails to initialize (Android +
    /// `webrtc` feature), matching C++ `mic_nr_create` → `NULL`.
    pub fn new() -> Option<Self> {
        // WebRTC feature on Android: None if APM init fails (matches C++ mic_nr_create).
        let apm = try_create_default_apm(NS_LEVEL_DEFAULT, AgcParams::tight())?;
        if !apm.is_ready() {
            return None;
        }
        Some(Self {
            beamformer: Beamformer::new(),
            postfilter: CoherencePostfilter::new(),
            voice_enhancer: VoiceEnhancer::new(0.95),
            apm,
            applied_ns_level: NS_LEVEL_DEFAULT,
            applied_agc_profile: AGC_PROFILE_TIGHT,
        })
    }

    /// Process one 10 ms frame: interleaved stereo in → mono out.
    ///
    /// # Requirements
    /// - `stereo_in.len() == STEREO_SAMPLES` (480 × 2)
    /// - `mono_out.len() == FRAME_SAMPLES` (480)
    pub fn process_frame(
        &mut self,
        stereo_in: &[i16],
        mono_out: &mut [i16],
        config: &Config,
    ) -> Result<(), ProcessError> {
        if stereo_in.len() != STEREO_SAMPLES || mono_out.len() != FRAME_SAMPLES {
            return Err(ProcessError::InvalidArg);
        }

        let ns = config.resolve_ns_level();
        let agc_profile = config.resolve_agc_profile();
        if ns != self.applied_ns_level || agc_profile != self.applied_agc_profile {
            self.apm.apply_runtime_config(ApmRuntimeConfig {
                ns_level: ns,
                agc: config.agc_params(),
            });
            self.applied_ns_level = ns;
            self.applied_agc_profile = agc_profile;
        }

        self.beamformer
            .process(stereo_in, mono_out, config.enable_beamforming);

        // Postfilter needs stereo for L/R coherence and BF mono as the carrier.
        self.postfilter
            .process(stereo_in, mono_out, config.enable_postfilter);

        if config.enable_apm {
            self.apm
                .process_capture_frame(mono_out, SAMPLE_RATE_HZ)
                .map_err(|_| ProcessError::ProcessFailed)?;
        }

        self.voice_enhancer.process(
            mono_out,
            config.enable_voice_enhance,
            config.resolve_ve_gain_floor(),
        );

        Ok(())
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new().expect("stub APM is always ready")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_frame_with_bf_averages_stereo() {
        // Beamformer needs a previous hop before DAS; first frame is L/R average.
        let mut engine = Engine::new().unwrap();
        let mut stereo = [0i16; STEREO_SAMPLES];
        for i in 0..FRAME_SAMPLES {
            stereo[i * 2] = 100;
            stereo[i * 2 + 1] = 200;
        }
        let mut mono = [0i16; FRAME_SAMPLES];
        let cfg = Config::natural();
        engine.process_frame(&stereo, &mut mono, &cfg).unwrap();
        assert_eq!(mono[0], 150);
        assert_eq!(mono[FRAME_SAMPLES - 1], 150);
    }

    #[test]
    fn bf_disabled_always_averages() {
        let mut engine = Engine::new().unwrap();
        let mut stereo = [0i16; STEREO_SAMPLES];
        for i in 0..FRAME_SAMPLES {
            stereo[i * 2] = 100;
            stereo[i * 2 + 1] = 200;
        }
        let mut mono = [0i16; FRAME_SAMPLES];
        let mut cfg = Config::natural();
        cfg.enable_beamforming = false;
        engine.process_frame(&stereo, &mut mono, &cfg).unwrap();
        assert_eq!(mono[0], 150);
        engine.process_frame(&stereo, &mut mono, &cfg).unwrap();
        assert_eq!(mono[0], 150);
    }

    #[test]
    fn postfilter_enabled_introduces_one_hop_delay() {
        let mut engine = Engine::new().unwrap();
        let mut stereo = [0i16; STEREO_SAMPLES];
        for i in 0..FRAME_SAMPLES {
            // Valid dual-mic (slight mismatch).
            stereo[i * 2] = 8000;
            stereo[i * 2 + 1] = 7200;
        }
        let mut mono = [0i16; FRAME_SAMPLES];
        let mut cfg = Config::natural();
        cfg.enable_postfilter = true;
        cfg.enable_apm = false;
        engine.process_frame(&stereo, &mut mono, &cfg).unwrap();
        // BF averages first; PF then zeros the first enabled hop.
        assert!(mono.iter().all(|&x| x == 0));
    }

    #[test]
    fn voice_enhance_enabled_introduces_one_hop_delay() {
        let mut engine = Engine::new().unwrap();
        let mut stereo = [0i16; STEREO_SAMPLES];
        for i in 0..FRAME_SAMPLES {
            stereo[i * 2] = 5000;
            stereo[i * 2 + 1] = 5000;
        }
        let mut mono = [0i16; FRAME_SAMPLES];
        let mut cfg = Config::natural();
        cfg.enable_voice_enhance = true;
        cfg.enable_apm = false;
        engine.process_frame(&stereo, &mut mono, &cfg).unwrap();
        assert!(mono.iter().all(|&x| x == 0));
    }

    #[test]
    fn apm_runtime_config_switch_does_not_fail_on_stub() {
        let mut engine = Engine::new().unwrap();
        let mut stereo = [0i16; STEREO_SAMPLES];
        for i in 0..FRAME_SAMPLES {
            stereo[i * 2] = 100;
            stereo[i * 2 + 1] = 120;
        }
        let mut mono = [0i16; FRAME_SAMPLES];
        let mut cfg = Config::natural();
        cfg.ns_level = 0;
        engine.process_frame(&stereo, &mut mono, &cfg).unwrap();
        cfg.ns_level = -1;
        cfg.agc_profile = 0;
        engine.process_frame(&stereo, &mut mono, &cfg).unwrap();
    }

    #[test]
    fn communication_profile_runs() {
        let mut engine = Engine::new().unwrap();
        let mut cfg = Config::natural();
        cfg.apply_profile(crate::config::PROFILE_COMMUNICATION);
        assert!(cfg.enable_postfilter);
        assert_eq!(cfg.ns_level, -1);
        let mut stereo = [0i16; STEREO_SAMPLES];
        for i in 0..FRAME_SAMPLES {
            stereo[i * 2] = 2000;
            stereo[i * 2 + 1] = 1800;
        }
        let mut mono = [0i16; FRAME_SAMPLES];
        // First frame: PF zeros output when enabled.
        engine.process_frame(&stereo, &mut mono, &cfg).unwrap();
        assert!(mono.iter().all(|&x| x == 0));
    }

    #[test]
    fn default_engine_constructs() {
        let mut engine = Engine::default();
        let stereo = [0i16; STEREO_SAMPLES];
        let mut mono = [0i16; FRAME_SAMPLES];
        engine
            .process_frame(&stereo, &mut mono, &Config::natural())
            .unwrap();
    }
}
