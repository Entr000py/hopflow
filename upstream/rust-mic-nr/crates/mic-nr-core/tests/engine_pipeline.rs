//! Crate-level integration tests for the dual-mic engine (host APM stub).

use mic_nr_core::config::PROFILE_COMMUNICATION;
use mic_nr_core::{Config, Engine, ProcessError, FRAME_SAMPLES, STEREO_SAMPLES};

#[test]
fn natural_profile_processes_silence() {
    let mut engine = Engine::new().expect("engine");
    let stereo = [0i16; STEREO_SAMPLES];
    let mut mono = [0i16; FRAME_SAMPLES];
    engine
        .process_frame(&stereo, &mut mono, &Config::natural())
        .expect("ok");
    assert!(mono.iter().all(|&s| s == 0));
}

#[test]
fn beamforming_averages_first_sample_pair() {
    let mut engine = Engine::new().expect("engine");
    let mut stereo = [0i16; STEREO_SAMPLES];
    stereo[0] = 100;
    stereo[1] = 200;
    let mut mono = [0i16; FRAME_SAMPLES];
    let mut cfg = Config::natural();
    cfg.enable_apm = false;
    cfg.enable_postfilter = false;
    cfg.enable_voice_enhance = false;
    engine.process_frame(&stereo, &mut mono, &cfg).expect("ok");
    assert_eq!(mono[0], 150);
}

#[test]
fn rejects_wrong_buffer_lengths() {
    let mut engine = Engine::new().expect("engine");
    let stereo = [0i16; 16];
    let mut mono = [0i16; FRAME_SAMPLES];
    let err = engine
        .process_frame(&stereo, &mut mono, &Config::natural())
        .unwrap_err();
    assert_eq!(err, ProcessError::InvalidArg);
}

#[test]
fn communication_profile_enables_postfilter() {
    let mut cfg = Config::natural();
    cfg.apply_profile(PROFILE_COMMUNICATION);
    assert!(cfg.enable_postfilter);
    assert_eq!(cfg.ns_level, -1);

    let mut engine = Engine::new().expect("engine");
    let stereo = [0i16; STEREO_SAMPLES];
    let mut mono = [0i16; FRAME_SAMPLES];
    engine.process_frame(&stereo, &mut mono, &cfg).expect("ok");
}
