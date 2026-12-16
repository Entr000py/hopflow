//! Frame-level PCM16 MAE between two WAVs (C++ gold vs Rust, etc.).

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use mic_nr_tools::{check_mae_limits, mae_pcm16, parse_mae_limits, read_wav, to_mono};

fn usage() {
    eprintln!(
        "usage: mic_nr_mae ref.wav hyp.wav [--max-mae <f>] [--max-abs <n>]\n\
         Compare 48k PCM16 WAVs (mono preferred; stereo → L/R average per frame).\n\
         Prints: samples mae max_abs rms differing\n\
         Exit 1 if thresholds exceeded (when given) or lengths differ."
    );
}

fn run() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        usage();
        return ExitCode::from(2);
    }

    let ref_path = PathBuf::from(&args[1]);
    let hyp_path = PathBuf::from(&args[2]);
    let limit_refs: Vec<&str> = args[3..].iter().map(String::as_str).collect();
    let limits = match parse_mae_limits(&limit_refs) {
        Ok(l) => l,
        Err(e) => {
            if e != "help" {
                eprintln!("{e}");
            }
            usage();
            return ExitCode::from(2);
        }
    };

    let ref_wav = match read_wav(&ref_path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("ref: {e}");
            return ExitCode::FAILURE;
        }
    };
    let hyp_wav = match read_wav(&hyp_path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("hyp: {e}");
            return ExitCode::FAILURE;
        }
    };

    let a = to_mono(&ref_wav.samples, ref_wav.channels);
    let b = to_mono(&hyp_wav.samples, hyp_wav.channels);
    if a.len() != b.len() {
        eprintln!("length mismatch: ref={} hyp={}", a.len(), b.len());
        return ExitCode::FAILURE;
    }

    let stats = mae_pcm16(&a, &b);
    println!(
        "samples={} mae={:.6} max_abs={} rms={:.6} differing={}",
        stats.samples, stats.mae, stats.max_abs, stats.rms, stats.differing
    );

    match check_mae_limits(&stats, limits) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    // Keep stack consistent with other host tools (WAV path may grow later).
    std::thread::Builder::new()
        .name("mic_nr_mae".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(run)
        .expect("spawn mae thread")
        .join()
        .expect("join mae thread")
}
