//! Integration tests that exercise the host CLI binaries end-to-end.

use std::path::PathBuf;
use std::process::Command;

use mic_nr_tools::{write_wav_mono, write_wav_stereo};

fn bin(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_mic_nr_smoke")).with_file_name(if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    })
}

#[test]
fn smoke_bin_ok() {
    let out = Command::new(env!("CARGO_BIN_EXE_mic_nr_smoke"))
        .output()
        .expect("run smoke");
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("mic_nr smoke test ok"));
}

#[test]
fn process_wav_and_mae_bins() {
    let dir = std::env::temp_dir();
    let in_path = dir.join("mic_nr_cli_in.wav");
    let out_path = dir.join("mic_nr_cli_out.wav");
    let ref_path = dir.join("mic_nr_cli_ref.wav");

    let samples: Vec<i16> = (0..960).map(|i| ((i % 50) * 20) as i16).collect();
    write_wav_mono(&in_path, &samples).unwrap();
    write_wav_mono(&ref_path, &samples[..480]).unwrap();

    let proc = Command::new(bin("mic_nr_process_wav"))
        .args([
            in_path.to_str().unwrap(),
            out_path.to_str().unwrap(),
            "1",
            "1",
            "0",
            "0",
            "0.95",
            "0",
            "1",
        ])
        .output()
        .expect("process_wav");
    assert!(
        proc.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&proc.stderr)
    );

    let mae = Command::new(bin("mic_nr_mae"))
        .args([
            out_path.to_str().unwrap(),
            out_path.to_str().unwrap(),
            "--max-mae",
            "0.01",
            "--max-abs",
            "1",
        ])
        .output()
        .expect("mae");
    assert!(
        mae.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&mae.stderr)
    );

    // Stereo input path through process_wav.
    let stereo_in = dir.join("mic_nr_cli_stereo.wav");
    let stereo_out = dir.join("mic_nr_cli_stereo_out.wav");
    let mut interleaved = vec![0i16; 960];
    for i in 0..480 {
        interleaved[i * 2] = 100;
        interleaved[i * 2 + 1] = 200;
    }
    write_wav_stereo(&stereo_in, &interleaved).unwrap();
    let proc2 = Command::new(bin("mic_nr_process_wav"))
        .args([stereo_in.to_str().unwrap(), stereo_out.to_str().unwrap()])
        .output()
        .expect("process stereo");
    assert!(proc2.status.success());

    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);
    let _ = std::fs::remove_file(&ref_path);
    let _ = std::fs::remove_file(&stereo_in);
    let _ = std::fs::remove_file(&stereo_out);
}
