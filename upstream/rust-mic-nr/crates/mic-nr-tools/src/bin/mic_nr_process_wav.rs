//! WAV processor (CLI compatible with `native-test/process_wav.cpp`).

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use mic_nr_tools::{config_from_process_wav_flags, process_wav, read_wav, write_wav_mono};

fn usage() {
    eprintln!(
        "usage: mic_nr_process_wav input_48k_pcm16.wav output.wav \
         [apm bf ve [ns_level [ve_gain_floor [pf [agc_profile]]]]]\n\
           apm/bf/ve/pf: 0 or 1, default apm=1 bf=1 ve=0 pf=0\n\
           ns_level: -1=NS off (HPF+AGC2), 0=Low..3=VeryHigh; omit → 0\n\
           ve_gain_floor: linear gain floor, default 0.95\n\
           agc_profile: 0=WebRTC stock, 1=tight; omit → 1 (P3-A3)\n\
           Note: host uses APM stub unless built with --features webrtc (Android)"
    );
}

fn run() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 || args.len() > 10 {
        usage();
        return ExitCode::from(2);
    }

    let flag_refs: Vec<&str> = args[3..].iter().map(String::as_str).collect();
    let config = match config_from_process_wav_flags(&flag_refs) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            usage();
            return ExitCode::from(2);
        }
    };

    let input_path = PathBuf::from(&args[1]);
    let output_path = PathBuf::from(&args[2]);
    let input = match read_wav(&input_path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!(
                "failed to read 48k PCM16 wav: {}: {e}",
                input_path.display()
            );
            return ExitCode::FAILURE;
        }
    };

    let output = match process_wav(&input, &config) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(e) = write_wav_mono(&output_path, &output) {
        eprintln!("failed to write wav: {}: {e}", output_path.display());
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    std::thread::Builder::new()
        .name("mic_nr_process_wav".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(run)
        .expect("spawn process_wav thread")
        .join()
        .expect("join process_wav thread")
}
