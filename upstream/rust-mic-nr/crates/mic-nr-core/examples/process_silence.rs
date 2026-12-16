//! Process one frame of silence through the dual-mic engine (host APM stub).
//!
//! ```bash
//! cargo run -p mic-nr-core --example process_silence
//! ```

use mic_nr_core::{Config, Engine, FRAME_SAMPLES, STEREO_SAMPLES};

fn main() {
    let mut engine = Engine::new().expect("engine init (stub APM)");
    let stereo = [0i16; STEREO_SAMPLES];
    let mut mono = [0i16; FRAME_SAMPLES];
    let config = Config::natural();

    engine
        .process_frame(&stereo, &mut mono, &config)
        .expect("process_frame");

    let peak = mono
        .iter()
        .copied()
        .map(i16::unsigned_abs)
        .max()
        .unwrap_or(0);
    println!(
        "processed {} stereo samples → {} mono samples; peak={}",
        STEREO_SAMPLES, FRAME_SAMPLES, peak
    );
}
