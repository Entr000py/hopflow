//! Shared helpers for host smoke / WAV / MAE tools (mirrors `native-test/`).

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use mic_nr_core::config::{AGC_PROFILE_TIGHT, VE_GAIN_FLOOR_DEFAULT};
use mic_nr_core::{Config, Engine, FRAME_SAMPLES, SAMPLE_RATE_HZ, STEREO_SAMPLES};

#[derive(Debug, Clone)]
pub struct Wav {
    pub sample_rate: i32,
    pub channels: u16,
    pub samples: Vec<i16>,
}

#[derive(Debug)]
pub enum WavError {
    Io(std::io::Error),
    Format(&'static str),
}

impl From<std::io::Error> for WavError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl std::fmt::Display for WavError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Format(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for WavError {}

fn read_exact(file: &mut File, buf: &mut [u8]) -> Result<(), WavError> {
    file.read_exact(buf).map_err(WavError::from)
}

fn u32_le(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

fn u16_le(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

pub fn read_wav(path: &Path) -> Result<Wav, WavError> {
    let mut file = File::open(path)?;
    let mut header = [0u8; 12];
    read_exact(&mut file, &mut header)?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err(WavError::Format("not a RIFF/WAVE file"));
    }

    let mut sample_rate = 0i32;
    let mut channels = 0u16;
    let mut audio_format = 0u16;
    let mut bits_per_sample = 0u16;
    let mut pcm_bytes: Option<Vec<u8>> = None;
    let mut saw_fmt = false;

    loop {
        let mut chunk = [0u8; 8];
        match file.read_exact(&mut chunk) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        }
        let chunk_size = u32_le(&chunk[4..8]) as usize;
        let mut payload = vec![0u8; chunk_size];
        read_exact(&mut file, &mut payload)?;
        if chunk_size & 1 != 0 {
            let mut pad = [0u8; 1];
            let _ = file.read_exact(&mut pad);
        }

        if &chunk[0..4] == b"fmt " {
            if payload.len() < 16 {
                return Err(WavError::Format("fmt chunk too small"));
            }
            audio_format = u16_le(&payload[0..2]);
            channels = u16_le(&payload[2..4]);
            sample_rate = u32_le(&payload[4..8]) as i32;
            bits_per_sample = u16_le(&payload[14..16]);
            saw_fmt = true;
        } else if &chunk[0..4] == b"data" {
            pcm_bytes = Some(payload);
            break;
        }
    }

    let pcm_bytes = pcm_bytes.ok_or(WavError::Format("missing data chunk"))?;
    if !saw_fmt
        || audio_format != 1
        || bits_per_sample != 16
        || sample_rate != SAMPLE_RATE_HZ
        || !(1..=2).contains(&channels)
        || pcm_bytes.len() % 2 != 0
    {
        return Err(WavError::Format(
            "need 48kHz PCM16 mono/stereo WAV (audio_format=1)",
        ));
    }

    let mut samples = Vec::with_capacity(pcm_bytes.len() / 2);
    for chunk in pcm_bytes.chunks_exact(2) {
        samples.push(i16::from_le_bytes([chunk[0], chunk[1]]));
    }

    Ok(Wav {
        sample_rate,
        channels,
        samples,
    })
}

pub fn write_wav_mono(path: &Path, samples: &[i16]) -> Result<(), WavError> {
    let mut file = File::create(path)?;
    let data_size = (samples.len() * 2) as u32;
    let riff_size = 36 + data_size;
    let audio_format: u16 = 1;
    let channels: u16 = 1;
    let sample_rate: u32 = SAMPLE_RATE_HZ as u32;
    let bits: u16 = 16;
    let block_align: u16 = channels * bits / 8;
    let byte_rate: u32 = sample_rate * u32::from(block_align);

    file.write_all(b"RIFF")?;
    file.write_all(&riff_size.to_le_bytes())?;
    file.write_all(b"WAVEfmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&audio_format.to_le_bytes())?;
    file.write_all(&channels.to_le_bytes())?;
    file.write_all(&sample_rate.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&block_align.to_le_bytes())?;
    file.write_all(&bits.to_le_bytes())?;
    file.write_all(b"data")?;
    file.write_all(&data_size.to_le_bytes())?;
    for s in samples {
        file.write_all(&s.to_le_bytes())?;
    }
    Ok(())
}

/// Write a 48 kHz PCM16 stereo WAV (for tests / tooling).
pub fn write_wav_stereo(path: &Path, interleaved: &[i16]) -> Result<(), WavError> {
    if interleaved.len() % 2 != 0 {
        return Err(WavError::Format("stereo PCM length must be even"));
    }
    let mut file = File::create(path)?;
    let data_size = (interleaved.len() * 2) as u32;
    let riff_size = 36 + data_size;
    let audio_format: u16 = 1;
    let channels: u16 = 2;
    let sample_rate: u32 = SAMPLE_RATE_HZ as u32;
    let bits: u16 = 16;
    let block_align: u16 = channels * bits / 8;
    let byte_rate: u32 = sample_rate * u32::from(block_align);

    file.write_all(b"RIFF")?;
    file.write_all(&riff_size.to_le_bytes())?;
    file.write_all(b"WAVEfmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&audio_format.to_le_bytes())?;
    file.write_all(&channels.to_le_bytes())?;
    file.write_all(&sample_rate.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&block_align.to_le_bytes())?;
    file.write_all(&bits.to_le_bytes())?;
    file.write_all(b"data")?;
    file.write_all(&data_size.to_le_bytes())?;
    for s in interleaved {
        file.write_all(&s.to_le_bytes())?;
    }
    Ok(())
}

fn mono_at(wav: &Wav, frame: usize) -> i16 {
    let ch = wav.channels as usize;
    if frame * ch >= wav.samples.len() {
        return 0;
    }
    if ch == 1 {
        return wav.samples[frame];
    }
    let left = i32::from(wav.samples[frame * 2]);
    let right = i32::from(wav.samples[frame * 2 + 1]);
    ((left + right) / 2) as i16
}

/// Process a 48 kHz WAV through the Rust engine (same framing as C++ `process_wav`).
pub fn process_wav(input: &Wav, config: &Config) -> Result<Vec<i16>, String> {
    let mut engine = Engine::new().ok_or_else(|| "mic_nr_create failed".to_string())?;
    let frames = input.samples.len() / input.channels as usize;
    let mut output = vec![0i16; frames];
    let mut stereo = [0i16; STEREO_SAMPLES];
    let mut mono = [0i16; FRAME_SAMPLES];

    let mut base = 0usize;
    while base < frames {
        for i in 0..FRAME_SAMPLES {
            let frame = base + i;
            if input.channels == 2 && frame < frames {
                stereo[i * 2] = input.samples[frame * 2];
                stereo[i * 2 + 1] = input.samples[frame * 2 + 1];
            } else {
                let sample = mono_at(input, frame);
                stereo[i * 2] = sample;
                stereo[i * 2 + 1] = sample;
            }
        }
        engine
            .process_frame(&stereo, &mut mono, config)
            .map_err(|e| format!("mic_nr_process_frame failed: {e:?}"))?;
        let count = FRAME_SAMPLES.min(frames - base);
        output[base..base + count].copy_from_slice(&mono[..count]);
        base += FRAME_SAMPLES;
    }
    Ok(output)
}

#[derive(Debug, Clone, Copy)]
pub struct MaeStats {
    pub samples: usize,
    pub mae: f64,
    pub max_abs: i32,
    pub rms: f64,
    pub differing: usize,
}

/// Frame-level PCM16 MAE between two mono (or same-length) buffers.
pub fn mae_pcm16(a: &[i16], b: &[i16]) -> MaeStats {
    let n = a.len().min(b.len());
    if n == 0 {
        return MaeStats {
            samples: 0,
            mae: 0.0,
            max_abs: 0,
            rms: 0.0,
            differing: 0,
        };
    }
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0i32;
    let mut differing = 0usize;
    for i in 0..n {
        let d = i32::from(a[i]) - i32::from(b[i]);
        let ad = d.abs();
        sum_abs += f64::from(ad);
        sum_sq += f64::from(d) * f64::from(d);
        if ad > max_abs {
            max_abs = ad;
        }
        if d != 0 {
            differing += 1;
        }
    }
    MaeStats {
        samples: n,
        mae: sum_abs / n as f64,
        max_abs,
        rms: (sum_sq / n as f64).sqrt(),
        differing,
    }
}

/// Average stereo PCM to mono (L+R)/2; mono input is cloned.
pub fn to_mono(samples: &[i16], channels: u16) -> Vec<i16> {
    if channels == 1 {
        return samples.to_vec();
    }
    let frames = samples.len() / 2;
    let mut out = Vec::with_capacity(frames);
    for i in 0..frames {
        let left = i32::from(samples[i * 2]);
        let right = i32::from(samples[i * 2 + 1]);
        out.push(((left + right) / 2) as i16);
    }
    out
}

/// Host smoke: process a few synthetic frames and require non-zero mono output.
pub fn run_smoke() -> Result<(), String> {
    let mut engine = Engine::new().ok_or_else(|| "mic_nr_create failed".to_string())?;
    let mut stereo_in = [0i16; STEREO_SAMPLES];
    let mut mono_out = [0i16; FRAME_SAMPLES];
    for i in 0..FRAME_SAMPLES {
        stereo_in[i * 2] = ((i % 97) * 100) as i16;
        stereo_in[i * 2 + 1] = (((i + 17) % 89) * 110) as i16;
    }

    let config = Config::natural();
    const FRAMES: usize = 3;
    let mut wrote_output = false;
    for _ in 0..FRAMES {
        engine
            .process_frame(&stereo_in, &mut mono_out, &config)
            .map_err(|err| format!("mic_nr_process_frame failed: {err:?}"))?;
        if mono_out.iter().any(|&s| s != 0) {
            wrote_output = true;
        }
    }

    if !wrote_output {
        return Err("mono output buffer was not written".to_string());
    }
    Ok(())
}

/// Parse `mic_nr_process_wav` flag arguments into a [`Config`].
///
/// `flags` is the optional trailing list after `input output`
/// (`apm bf ve [ns [ve_floor [pf [agc]]]]`).
pub fn config_from_process_wav_flags(flags: &[&str]) -> Result<Config, String> {
    if flags.len() > 7 {
        return Err("too many config flags".to_string());
    }
    let mut enable_apm = true;
    let mut enable_bf = true;
    let mut enable_ve = false;
    let mut enable_pf = false;
    let mut ns_level = 0;
    let mut ve_gain_floor = VE_GAIN_FLOOR_DEFAULT;
    let mut agc_profile = AGC_PROFILE_TIGHT;

    if flags.len() >= 3 {
        enable_apm = flags[0].as_bytes().first().copied() != Some(b'0');
        enable_bf = flags[1].as_bytes().first().copied() != Some(b'0');
        enable_ve = flags[2].as_bytes().first().copied() != Some(b'0');
    } else if !flags.is_empty() {
        return Err("apm/bf/ve require three values together".to_string());
    }
    if flags.len() >= 4 {
        ns_level = flags[3]
            .parse()
            .map_err(|_| format!("bad ns_level: {}", flags[3]))?;
    }
    if flags.len() >= 5 {
        ve_gain_floor = flags[4]
            .parse()
            .map_err(|_| format!("bad ve_gain_floor: {}", flags[4]))?;
    }
    if flags.len() >= 6 {
        enable_pf = flags[5].as_bytes().first().copied() != Some(b'0');
    }
    if flags.len() >= 7 {
        agc_profile = flags[6]
            .parse()
            .map_err(|_| format!("bad agc_profile: {}", flags[6]))?;
    }

    Ok(Config {
        enable_apm,
        enable_beamforming: enable_bf,
        enable_postfilter: enable_pf,
        enable_voice_enhance: enable_ve,
        ns_level,
        ve_gain_floor,
        agc_profile,
    })
}

/// Optional MAE thresholds from CLI.
#[derive(Debug, Clone, Copy, Default)]
pub struct MaeLimits {
    pub max_mae: Option<f64>,
    pub max_abs: Option<i32>,
}

/// Parse `--max-mae` / `--max-abs` style args (after the two WAV paths).
pub fn parse_mae_limits(args: &[&str]) -> Result<MaeLimits, String> {
    let mut limits = MaeLimits::default();
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--max-mae" => {
                i += 1;
                if i >= args.len() {
                    return Err("--max-mae requires a value".to_string());
                }
                limits.max_mae = Some(
                    args[i]
                        .parse()
                        .map_err(|_| format!("bad --max-mae: {}", args[i]))?,
                );
            }
            "--max-abs" => {
                i += 1;
                if i >= args.len() {
                    return Err("--max-abs requires a value".to_string());
                }
                limits.max_abs = Some(
                    args[i]
                        .parse()
                        .map_err(|_| format!("bad --max-abs: {}", args[i]))?,
                );
            }
            "-h" | "--help" => return Err("help".to_string()),
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }
    Ok(limits)
}

/// Compare two mono buffers against optional thresholds.
pub fn check_mae_limits(stats: &MaeStats, limits: MaeLimits) -> Result<(), String> {
    if let Some(limit) = limits.max_mae {
        if stats.mae > limit {
            return Err(format!("MAE {:.6} exceeds --max-mae {limit}", stats.mae));
        }
    }
    if let Some(limit) = limits.max_abs {
        if stats.max_abs > limit {
            return Err(format!(
                "max_abs {} exceeds --max-abs {limit}",
                stats.max_abs
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::temp_dir;
    use std::io::Write;

    #[test]
    fn wav_roundtrip_mono() {
        let path = temp_dir().join("mic_nr_tools_roundtrip.wav");
        let samples: Vec<i16> = (0..480).map(|i| (i * 3) as i16).collect();
        write_wav_mono(&path, &samples).unwrap();
        let wav = read_wav(&path).unwrap();
        assert_eq!(wav.sample_rate, SAMPLE_RATE_HZ);
        assert_eq!(wav.channels, 1);
        assert_eq!(wav.samples, samples);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn wav_roundtrip_stereo() {
        let path = temp_dir().join("mic_nr_tools_stereo.wav");
        let mut interleaved = vec![0i16; 960];
        interleaved[0] = 10;
        interleaved[1] = 30;
        write_wav_stereo(&path, &interleaved).unwrap();
        let wav = read_wav(&path).unwrap();
        assert_eq!(wav.channels, 2);
        assert_eq!(wav.samples[0], 10);
        assert_eq!(wav.samples[1], 30);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn read_wav_rejects_non_wave() {
        let path = temp_dir().join("mic_nr_tools_not_wave.bin");
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(b"NOT_A_WAVE_FILE!!!!").unwrap();
        }
        let err = read_wav(&path).unwrap_err();
        assert!(matches!(err, WavError::Format(_)));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn read_wav_rejects_wrong_rate() {
        let path = temp_dir().join("mic_nr_tools_8k.wav");
        // Minimal RIFF/WAVE PCM16 mono @ 8 kHz.
        let mut f = File::create(&path).unwrap();
        let samples = [1i16, 2, 3, 4];
        let data_size = 8u32;
        let riff_size = 36 + data_size;
        f.write_all(b"RIFF").unwrap();
        f.write_all(&riff_size.to_le_bytes()).unwrap();
        f.write_all(b"WAVEfmt ").unwrap();
        f.write_all(&16u32.to_le_bytes()).unwrap();
        f.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
        f.write_all(&1u16.to_le_bytes()).unwrap(); // mono
        f.write_all(&8000u32.to_le_bytes()).unwrap();
        f.write_all(&(8000u32 * 2).to_le_bytes()).unwrap();
        f.write_all(&2u16.to_le_bytes()).unwrap();
        f.write_all(&16u16.to_le_bytes()).unwrap();
        f.write_all(b"data").unwrap();
        f.write_all(&data_size.to_le_bytes()).unwrap();
        for s in samples {
            f.write_all(&s.to_le_bytes()).unwrap();
        }
        drop(f);
        assert!(matches!(read_wav(&path), Err(WavError::Format(_))));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn wav_error_display() {
        let io = WavError::Io(std::io::Error::other("x"));
        assert!(io.to_string().contains('x'));
        assert_eq!(WavError::Format("bad").to_string(), "bad");
    }

    #[test]
    fn process_wav_mono_and_stereo() {
        let mono = Wav {
            sample_rate: SAMPLE_RATE_HZ,
            channels: 1,
            samples: vec![100i16; 500],
        };
        let out = process_wav(&mono, &Config::natural()).unwrap();
        assert_eq!(out.len(), 500);

        let stereo = Wav {
            sample_rate: SAMPLE_RATE_HZ,
            channels: 2,
            samples: {
                let mut v = vec![0i16; 1000];
                for i in 0..500 {
                    v[i * 2] = 100;
                    v[i * 2 + 1] = 200;
                }
                v
            },
        };
        let out2 = process_wav(&stereo, &Config::natural()).unwrap();
        assert_eq!(out2.len(), 500);
    }

    #[test]
    fn mae_identical_is_zero() {
        let a = [1i16, 2, 3, 4];
        let s = mae_pcm16(&a, &a);
        assert_eq!(s.mae, 0.0);
        assert_eq!(s.max_abs, 0);
        assert_eq!(s.differing, 0);
    }

    #[test]
    fn mae_empty_and_differing() {
        let empty = mae_pcm16(&[], &[1]);
        assert_eq!(empty.samples, 0);
        let a = [1i16, 2, 3];
        let b = [1i16, 4, 3];
        let s = mae_pcm16(&a, &b);
        assert_eq!(s.differing, 1);
        assert_eq!(s.max_abs, 2);
        assert!((s.mae - (2.0 / 3.0)).abs() < 1e-9);
    }

    #[test]
    fn to_mono_averages_stereo() {
        let stereo = [10i16, 30, 4, 6];
        assert_eq!(to_mono(&stereo, 2), vec![20, 5]);
        assert_eq!(to_mono(&[7i16, 8], 1), vec![7, 8]);
    }

    #[test]
    fn run_smoke_ok() {
        run_smoke().unwrap();
    }

    #[test]
    fn process_wav_flags_defaults_and_full() {
        let d = config_from_process_wav_flags(&[]).unwrap();
        assert!(d.enable_apm && d.enable_beamforming);
        assert!(!d.enable_voice_enhance && !d.enable_postfilter);

        let c = config_from_process_wav_flags(&["0", "1", "1", "-1", "0.5", "1", "0"]).unwrap();
        assert!(!c.enable_apm);
        assert!(c.enable_beamforming);
        assert!(c.enable_voice_enhance);
        assert_eq!(c.ns_level, -1);
        assert_eq!(c.ve_gain_floor, 0.5);
        assert!(c.enable_postfilter);
        assert_eq!(c.agc_profile, 0);
    }

    #[test]
    fn mae_limits_parse_and_check() {
        let limits = parse_mae_limits(&["--max-mae", "1.5", "--max-abs", "10"]).unwrap();
        assert_eq!(limits.max_mae, Some(1.5));
        assert_eq!(limits.max_abs, Some(10));

        let stats = MaeStats {
            samples: 2,
            mae: 0.5,
            max_abs: 3,
            rms: 1.0,
            differing: 1,
        };
        check_mae_limits(&stats, limits).unwrap();
        assert!(check_mae_limits(
            &stats,
            MaeLimits {
                max_mae: Some(0.1),
                max_abs: None
            }
        )
        .is_err());
        assert!(check_mae_limits(
            &stats,
            MaeLimits {
                max_mae: None,
                max_abs: Some(2)
            }
        )
        .is_err());
        assert!(parse_mae_limits(&["--help"]).is_err());
        assert!(parse_mae_limits(&["--max-mae"]).is_err());
    }
}
