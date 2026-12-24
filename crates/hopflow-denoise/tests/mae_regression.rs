#[allow(dead_code, clippy::excessive_precision)]
#[path = "../../../upstream/rust-mic-nr/crates/mic-nr-core/src/audio_utils.rs"]
mod audio_utils;

#[allow(
    dead_code,
    clippy::excessive_precision,
    clippy::manual_memcpy,
    clippy::needless_range_loop
)]
#[path = "../../../upstream/rust-mic-nr/crates/mic-nr-core/src/fft.rs"]
mod fft;

#[allow(dead_code, clippy::excessive_precision, clippy::needless_range_loop)]
#[path = "../../../upstream/rust-mic-nr/crates/mic-nr-core/src/voice_enhance.rs"]
mod voice_enhance;

#[allow(
    dead_code,
    clippy::excessive_precision,
    clippy::manual_memcpy,
    clippy::manual_range_contains,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord
)]
#[path = "../../../upstream/rust-mic-nr/crates/mic-nr-core/src/beamformer.rs"]
mod beamformer;

#[allow(dead_code, clippy::excessive_precision, clippy::needless_range_loop)]
#[path = "../../../upstream/rust-mic-nr/crates/mic-nr-core/src/postfilter.rs"]
mod postfilter;

use std::f32::consts::PI;

use hopflow_denoise::audio_utils::{clamp_to_i16, PCM16_INV_SCALE, PCM16_SCALE};
use hopflow_denoise::{
    Beamformer, CoherencePostfilter, DenoiseError, DualMicConfig, EnhancerMode, FrameMetrics,
    MonoWienerConfig, SpeechEnhancer, VoiceEnhancer, NATIVE_HOP_SAMPLES, NATIVE_SAMPLE_RATE_HZ,
    NATIVE_STEREO_SAMPLES,
};

const TOTAL_HOPS: usize = 300;

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_unit_signed(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let bits = ((self.0 >> 32) as u32) as f32 / (u32::MAX as f32);
        bits * 2.0 - 1.0
    }
}

fn voiced_speech_sample(sample_idx: usize) -> f32 {
    let t = sample_idx as f32 / NATIVE_SAMPLE_RATE_HZ as f32;
    let f0 = 155.0 + 18.0 * (2.0 * PI * 2.5 * t).sin();
    let mut sum = 0.0f32;
    for h in 1..=18 {
        let freq = f0 * h as f32;
        if freq > 3300.0 {
            break;
        }
        let weight = 1.0 / (h as f32).powf(0.65);
        sum += weight * (2.0 * PI * freq * t + 0.37 * h as f32).sin();
    }
    sum * 3800.0
}

fn generate_mono_pcm16_hops() -> Vec<[i16; NATIVE_HOP_SAMPLES]> {
    let mut rng = Lcg::new(0x5EED_CAFE_1234_5678);
    let mut hops = Vec::with_capacity(TOTAL_HOPS);
    for hop in 0..TOTAL_HOPS {
        let mut frame = [0i16; NATIVE_HOP_SAMPLES];
        for (i, dst) in frame.iter_mut().enumerate() {
            let idx = hop * NATIVE_HOP_SAMPLES + i;
            let sample = match hop {
                0..30 => 0.0,
                30..110 => rng.next_unit_signed() * 350.0,
                110..210 => voiced_speech_sample(idx) + rng.next_unit_signed() * 350.0,
                210..240 => {
                    let t = idx as f32 / NATIVE_SAMPLE_RATE_HZ as f32;
                    (2.0 * PI * 900.0 * t).sin() * 29_500.0 + rng.next_unit_signed() * 500.0
                }
                240..270 => rng.next_unit_signed() * 350.0,
                _ => 0.0,
            };
            *dst = clamp_to_i16(f64::from(sample));
        }
        hops.push(frame);
    }
    hops
}

fn generate_stereo_pcm16_hops() -> Vec<[i16; NATIVE_STEREO_SAMPLES]> {
    const TDOA_SAMPLES: usize = 8;
    let mut rng_l = Lcg::new(0x1111_2222_3333_4444);
    let mut rng_r = Lcg::new(0x9999_8888_7777_6666);
    let mut hops = Vec::with_capacity(TOTAL_HOPS);

    for hop in 0..TOTAL_HOPS {
        let mut stereo = [0i16; NATIVE_STEREO_SAMPLES];
        for i in 0..NATIVE_HOP_SAMPLES {
            let idx = hop * NATIVE_HOP_SAMPLES + i;
            let (l, r) = match hop {
                0..30 => (0.0, 0.0),
                30..100 => (
                    rng_l.next_unit_signed() * 450.0,
                    rng_r.next_unit_signed() * 450.0,
                ),
                100..210 => {
                    let s_r = voiced_speech_sample(idx);
                    let s_l = if idx >= TDOA_SAMPLES {
                        voiced_speech_sample(idx - TDOA_SAMPLES) * 0.88
                    } else {
                        0.0
                    };
                    (
                        s_l + rng_l.next_unit_signed() * 450.0,
                        s_r + rng_r.next_unit_signed() * 450.0,
                    )
                }
                210..240 => {
                    let t = idx as f32 / NATIVE_SAMPLE_RATE_HZ as f32;
                    let r_peak = (2.0 * PI * 1100.0 * t).sin() * 28_500.0;
                    let t_l =
                        idx.saturating_sub(TDOA_SAMPLES) as f32 / NATIVE_SAMPLE_RATE_HZ as f32;
                    let l_peak = (2.0 * PI * 1100.0 * t_l).sin() * 25_000.0;
                    (
                        l_peak + rng_l.next_unit_signed() * 400.0,
                        r_peak + rng_r.next_unit_signed() * 400.0,
                    )
                }
                240..270 => {
                    let common = voiced_speech_sample(idx) * 0.5;
                    (common, common)
                }
                _ => (0.0, 0.0),
            };
            stereo[i * 2] = clamp_to_i16(f64::from(l));
            stereo[i * 2 + 1] = clamp_to_i16(f64::from(r));
        }
        hops.push(stereo);
    }
    hops
}

fn mae_i16_and_norm(a: &[i16], b: &[i16]) -> (f64, f64, i32) {
    assert_eq!(a.len(), b.len());
    let mut sum_abs = 0.0f64;
    let mut max_abs = 0i32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = (i32::from(x) - i32::from(y)).abs();
        sum_abs += f64::from(diff);
        max_abs = max_abs.max(diff);
    }
    let mae_i16 = sum_abs / a.len() as f64;
    let mae_norm = mae_i16 / f64::from(PCM16_SCALE);
    (mae_i16, mae_norm, max_abs)
}

fn mae_f32_vs_i16(a_norm: &[f32], b_i16: &[i16]) -> (f64, f64) {
    assert_eq!(a_norm.len(), b_i16.len());
    let mut sum_abs = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&x, &y) in a_norm.iter().zip(b_i16.iter()) {
        let diff = (f64::from(x) - f64::from(y) / f64::from(PCM16_SCALE)).abs();
        sum_abs += diff;
        max_abs = max_abs.max(diff);
    }
    (sum_abs / a_norm.len() as f64, max_abs)
}

#[test]
fn parity_voice_enhancer_against_upstream() {
    let hops = generate_mono_pcm16_hops();
    let gain_floor = 0.95;

    let mut up = voice_enhance::VoiceEnhancer::new(gain_floor);
    let mut dut_i16 = VoiceEnhancer::new(gain_floor);
    let mut dut_f32 = VoiceEnhancer::new(gain_floor);

    let mut up_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);
    let mut i16_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);
    let mut f32_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);
    let mut f32_quantized_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);

    for hop in &hops {
        let mut up_buf = *hop;
        up.process(&mut up_buf, true, gain_floor);
        up_out.extend_from_slice(&up_buf);

        let mut i16_buf = *hop;
        dut_i16.process_i16(&mut i16_buf, true, gain_floor);
        i16_out.extend_from_slice(&i16_buf);

        let mut f32_buf = [0.0f32; NATIVE_HOP_SAMPLES];
        for (dst, &src) in f32_buf.iter_mut().zip(hop.iter()) {
            *dst = f32::from(src) * PCM16_INV_SCALE;
        }
        let spp = dut_f32.process_f32(&mut f32_buf).unwrap();
        assert!((0.0..=1.0).contains(&spp));
        assert!((spp - dut_i16.last_speech_prob()).abs() < 1e-6);
        f32_out.extend_from_slice(&f32_buf);
        for &s in &f32_buf {
            f32_quantized_out.push(clamp_to_i16(f64::from(s * PCM16_SCALE)));
        }
    }

    let (mae_i16, mae_norm, max_diff_i16) = mae_i16_and_norm(&i16_out, &up_out);
    let (mae_f32_vs_up, max_f32_vs_up) = mae_f32_vs_i16(&f32_out, &up_out);
    let (mae_f32_q, mae_f32_q_norm, max_f32_q) = mae_i16_and_norm(&f32_quantized_out, &up_out);

    println!(
        "[MAE VoiceEnhancer] i16: mae_i16={mae_i16:.6e}, mae_norm={mae_norm:.6e}, max_diff_i16={max_diff_i16} | \
         f32_unquantized_vs_up: mae_norm={mae_f32_vs_up:.6e}, max_diff_norm={max_f32_vs_up:.6e} | \
         f32_quantized_vs_up: mae_i16={mae_f32_q:.6e}, mae_norm={mae_f32_q_norm:.6e}, max_diff_i16={max_f32_q}"
    );

    assert!(
        mae_norm < 1e-5,
        "VoiceEnhancer i16 MAE too high: {mae_norm}"
    );
    assert!(
        max_diff_i16 <= 1,
        "VoiceEnhancer max i16 diff too high: {max_diff_i16}"
    );
    assert!(
        mae_f32_q_norm < 1e-5,
        "VoiceEnhancer quantized f32 MAE too high: {mae_f32_q_norm}"
    );
    assert!(
        max_f32_q <= 1,
        "VoiceEnhancer quantized f32 max diff too high: {max_f32_q}"
    );
    assert!(
        max_f32_vs_up <= 2.0 / f64::from(PCM16_SCALE),
        "unquantized f32 differed by more than 2 LSB: {max_f32_vs_up}"
    );
}

#[test]
fn parity_beamformer_against_upstream() {
    let hops = generate_stereo_pcm16_hops();

    let mut up = beamformer::Beamformer::new();
    let mut dut_i16 = Beamformer::new();
    let mut dut_f32 = Beamformer::new();

    let mut up_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);
    let mut i16_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);
    let mut f32_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);
    let mut f32_quantized_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);

    for stereo in &hops {
        let mut up_mono = [0i16; NATIVE_HOP_SAMPLES];
        up.process(stereo, &mut up_mono, true);
        up_out.extend_from_slice(&up_mono);

        let mut i16_mono = [0i16; NATIVE_HOP_SAMPLES];
        dut_i16.process_i16(stereo, &mut i16_mono, true);
        i16_out.extend_from_slice(&i16_mono);

        let mut stereo_f32 = [0.0f32; NATIVE_STEREO_SAMPLES];
        for (dst, &src) in stereo_f32.iter_mut().zip(stereo.iter()) {
            *dst = f32::from(src) * PCM16_INV_SCALE;
        }
        let mut mono_f32 = [0.0f32; NATIVE_HOP_SAMPLES];
        dut_f32
            .process_f32(&stereo_f32, &mut mono_f32, true)
            .unwrap();
        f32_out.extend_from_slice(&mono_f32);
        for &s in &mono_f32 {
            f32_quantized_out.push(clamp_to_i16(f64::from(s * PCM16_SCALE)));
        }
    }

    let (mae_i16, mae_norm, max_diff_i16) = mae_i16_and_norm(&i16_out, &up_out);
    let (mae_f32_vs_up, max_f32_vs_up) = mae_f32_vs_i16(&f32_out, &up_out);
    let (mae_f32_q, mae_f32_q_norm, max_f32_q) = mae_i16_and_norm(&f32_quantized_out, &up_out);

    println!(
        "[MAE Beamformer] i16: mae_i16={mae_i16:.6e}, mae_norm={mae_norm:.6e}, max_diff_i16={max_diff_i16} | \
         f32_unquantized_vs_up: mae_norm={mae_f32_vs_up:.6e}, max_diff_norm={max_f32_vs_up:.6e} | \
         f32_quantized_vs_up: mae_i16={mae_f32_q:.6e}, mae_norm={mae_f32_q_norm:.6e}, max_diff_i16={max_f32_q}"
    );

    assert!(mae_norm < 1e-5, "Beamformer i16 MAE too high: {mae_norm}");
    assert!(
        max_diff_i16 <= 1,
        "Beamformer max i16 diff too high: {max_diff_i16}"
    );
    assert!(mae_f32_q_norm < 1e-5);
    assert!(max_f32_q <= 1);
    assert!(max_f32_vs_up <= 2.0 / f64::from(PCM16_SCALE));
}

#[test]
fn parity_beamformer_plus_postfilter_against_upstream() {
    let hops = generate_stereo_pcm16_hops();

    let mut up_bf = beamformer::Beamformer::new();
    let mut up_pf = postfilter::CoherencePostfilter::new();
    let mut dut_bf = Beamformer::new();
    let mut dut_pf = CoherencePostfilter::new();
    let mut dut_enh =
        SpeechEnhancer::new(EnhancerMode::DualMic(DualMicConfig::communication())).unwrap();

    let mut up_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);
    let mut i16_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);
    let mut f32_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);

    for stereo in &hops {
        let mut up_mono = [0i16; NATIVE_HOP_SAMPLES];
        up_bf.process(stereo, &mut up_mono, true);
        up_pf.process(stereo, &mut up_mono, true);
        up_out.extend_from_slice(&up_mono);

        let mut i16_mono = [0i16; NATIVE_HOP_SAMPLES];
        dut_bf.process_i16(stereo, &mut i16_mono, true);
        dut_pf.process_i16(stereo, &mut i16_mono, true);
        i16_out.extend_from_slice(&i16_mono);

        let mut stereo_f32 = [0.0f32; NATIVE_STEREO_SAMPLES];
        for (dst, &src) in stereo_f32.iter_mut().zip(stereo.iter()) {
            *dst = f32::from(src) * PCM16_INV_SCALE;
        }
        let mut mono_f32 = [0.0f32; NATIVE_HOP_SAMPLES];
        let metrics = dut_enh
            .process_stereo_f32(&stereo_f32, &mut mono_f32)
            .unwrap();
        assert_eq!(metrics.speech_prob, None);
        f32_out.extend_from_slice(&mono_f32);
    }

    let (mae_i16, mae_norm, max_diff_i16) = mae_i16_and_norm(&i16_out, &up_out);
    let (mae_f32_vs_up, max_f32_vs_up) = mae_f32_vs_i16(&f32_out, &up_out);

    println!(
        "[MAE BF+PF] i16: mae_i16={mae_i16:.6e}, mae_norm={mae_norm:.6e}, max_diff_i16={max_diff_i16} | \
         SpeechEnhancer f32_vs_up: mae_norm={mae_f32_vs_up:.6e}, max_diff_norm={max_f32_vs_up:.6e}"
    );

    assert!(mae_norm < 1e-5, "BF+PF i16 MAE too high: {mae_norm}");
    assert!(
        max_diff_i16 <= 2,
        "BF+PF max i16 diff too high: {max_diff_i16}"
    );
    assert!(
        mae_f32_vs_up < 5e-5,
        "BF+PF unquantized f32 MAE unexpectedly high: {mae_f32_vs_up}"
    );
}

#[test]
fn parity_full_chain_bf_pf_ve_against_upstream() {
    let hops = generate_stereo_pcm16_hops();
    let gain_floor = 0.95;

    let mut up_bf = beamformer::Beamformer::new();
    let mut up_pf = postfilter::CoherencePostfilter::new();
    let mut up_ve = voice_enhance::VoiceEnhancer::new(gain_floor);

    let mut dut_bf = Beamformer::new();
    let mut dut_pf = CoherencePostfilter::new();
    let mut dut_ve = VoiceEnhancer::new(gain_floor);

    let mut dut_enh =
        SpeechEnhancer::new(EnhancerMode::DualMic(DualMicConfig::with_voice_enhance())).unwrap();

    let mut up_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);
    let mut i16_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);
    let mut f32_out = Vec::with_capacity(TOTAL_HOPS * NATIVE_HOP_SAMPLES);

    for stereo in &hops {
        let mut up_mono = [0i16; NATIVE_HOP_SAMPLES];
        up_bf.process(stereo, &mut up_mono, true);
        up_pf.process(stereo, &mut up_mono, true);
        up_ve.process(&mut up_mono, true, gain_floor);
        up_out.extend_from_slice(&up_mono);

        let mut i16_mono = [0i16; NATIVE_HOP_SAMPLES];
        dut_bf.process_i16(stereo, &mut i16_mono, true);
        dut_pf.process_i16(stereo, &mut i16_mono, true);
        dut_ve.process_i16(&mut i16_mono, true, gain_floor);
        i16_out.extend_from_slice(&i16_mono);

        let mut stereo_f32 = [0.0f32; NATIVE_STEREO_SAMPLES];
        for (dst, &src) in stereo_f32.iter_mut().zip(stereo.iter()) {
            *dst = f32::from(src) * PCM16_INV_SCALE;
        }
        let mut mono_f32 = [0.0f32; NATIVE_HOP_SAMPLES];
        let metrics = dut_enh
            .process_stereo_f32(&stereo_f32, &mut mono_f32)
            .unwrap();
        assert!(metrics.speech_prob.is_some());
        f32_out.extend_from_slice(&mono_f32);
    }

    let (mae_i16, mae_norm, max_diff_i16) = mae_i16_and_norm(&i16_out, &up_out);
    let (mae_f32_vs_up, max_f32_vs_up) = mae_f32_vs_i16(&f32_out, &up_out);

    println!(
        "[MAE BF+PF+VE] i16: mae_i16={mae_i16:.6e}, mae_norm={mae_norm:.6e}, max_diff_i16={max_diff_i16} | \
         SpeechEnhancer f32_vs_up: mae_norm={mae_f32_vs_up:.6e}, max_diff_norm={max_f32_vs_up:.6e}"
    );

    assert!(mae_norm < 1e-5, "BF+PF+VE i16 MAE too high: {mae_norm}");
    assert!(
        max_diff_i16 <= 2,
        "BF+PF+VE max i16 diff too high: {max_diff_i16}"
    );
    assert!(
        mae_f32_vs_up < 5e-5,
        "BF+PF+VE unquantized f32 MAE unexpectedly high: {mae_f32_vs_up}"
    );
}

#[test]
fn speech_prob_separates_noise_from_speech() {
    let mut rng = Lcg::new(0xA11C_E55E_0000_0001);
    let mut enhancer =
        SpeechEnhancer::new(EnhancerMode::MonoWiener(MonoWienerConfig::default())).unwrap();

    let mut noise_spps = Vec::new();
    let mut speech_spps = Vec::new();
    let mut silence_spps = Vec::new();

    for hop_idx in 0..240 {
        let mut buf = [0.0f32; NATIVE_HOP_SAMPLES];
        for (i, dst) in buf.iter_mut().enumerate() {
            let idx = hop_idx * NATIVE_HOP_SAMPLES + i;
            let sample = match hop_idx {
                0..100 => rng.next_unit_signed() * 350.0,
                100..150 => voiced_speech_sample(idx) + rng.next_unit_signed() * 350.0,
                150..210 => rng.next_unit_signed() * 350.0,
                _ => 0.0,
            };
            *dst = clamp_to_i16(f64::from(sample)) as f32 * PCM16_INV_SCALE;
        }
        let metrics = enhancer.process_mono_f32(&mut buf).unwrap();
        let spp = metrics
            .speech_prob
            .expect("MonoWiener must emit speech_prob");
        assert!((0.0..=1.0).contains(&spp));

        if (40..100).contains(&hop_idx) {
            noise_spps.push(spp);
        } else if (105..145).contains(&hop_idx) {
            speech_spps.push(spp);
        } else if (215..240).contains(&hop_idx) {
            silence_spps.push(spp);
        }
    }

    let mean = |xs: &[f32]| xs.iter().copied().sum::<f32>() / xs.len() as f32;
    let noise_mean = mean(&noise_spps);
    let speech_mean = mean(&speech_spps);
    let silence_mean = mean(&silence_spps);

    println!(
        "[SPP separation (adapted)] noise_mean={noise_mean:.4}, speech_mean={speech_mean:.4}, silence_mean={silence_mean:.4}"
    );

    assert!(
        speech_mean > 0.95,
        "expected high speech_prob during voiced speech, got {speech_mean}"
    );
    assert!(
        noise_mean < 0.88,
        "expected lower speech_prob during adapted stationary noise, got {noise_mean}"
    );
    assert!(
        speech_mean - noise_mean > 0.10,
        "expected clear separation between speech ({speech_mean}) and stationary noise ({noise_mean})"
    );
    assert!(
        silence_mean < 1e-6,
        "expected zero speech_prob during silence, got {silence_mean}"
    );
}

#[test]
fn speech_enhancer_off_mode_and_channel_checks() {
    let mut off = SpeechEnhancer::new(EnhancerMode::Off).unwrap();
    assert_eq!(off.delay_samples(), 0);
    assert_eq!(off.required_channels(), 1);

    let mut arbitrary = vec![0.125f32, -0.5, 0.75, 0.0, -0.25];
    let expected = arbitrary.clone();
    let metrics = off.process_mono_f32(&mut arbitrary).unwrap();
    assert_eq!(metrics, FrameMetrics { speech_prob: None });
    assert_eq!(arbitrary, expected);

    let stereo = [0.0f32; NATIVE_STEREO_SAMPLES];
    let mut mono = [0.0f32; NATIVE_HOP_SAMPLES];
    assert_eq!(
        off.process_stereo_f32(&stereo, &mut mono).unwrap_err(),
        DenoiseError::ChannelMismatch {
            expected_channels: 1,
            actual_channels: 2,
        }
    );

    let mut mono_enh =
        SpeechEnhancer::new(EnhancerMode::MonoWiener(MonoWienerConfig::default())).unwrap();
    assert_eq!(
        mono_enh.process_stereo_f32(&stereo, &mut mono).unwrap_err(),
        DenoiseError::ChannelMismatch {
            expected_channels: 1,
            actual_channels: 2,
        }
    );

    let mut dual = SpeechEnhancer::new(EnhancerMode::DualMic(DualMicConfig::default())).unwrap();
    assert_eq!(
        dual.process_mono_f32(&mut mono).unwrap_err(),
        DenoiseError::ChannelMismatch {
            expected_channels: 2,
            actual_channels: 1,
        }
    );
}

#[test]
fn speech_enhancer_reset_produces_identical_output() {
    let mono_hops = generate_mono_pcm16_hops();
    let mut mono_enh =
        SpeechEnhancer::new(EnhancerMode::MonoWiener(MonoWienerConfig::default())).unwrap();

    let run_mono = |enh: &mut SpeechEnhancer| -> (Vec<f32>, Vec<f32>) {
        let mut pcm = Vec::new();
        let mut spps = Vec::new();
        for hop in mono_hops.iter().take(60) {
            let mut buf = [0.0f32; NATIVE_HOP_SAMPLES];
            for (dst, &src) in buf.iter_mut().zip(hop.iter()) {
                *dst = f32::from(src) * PCM16_INV_SCALE;
            }
            let m = enh.process_mono_f32(&mut buf).unwrap();
            pcm.extend_from_slice(&buf);
            spps.push(m.speech_prob.unwrap());
        }
        (pcm, spps)
    };

    let (pcm1, spp1) = run_mono(&mut mono_enh);
    mono_enh.reset();
    let (pcm2, spp2) = run_mono(&mut mono_enh);
    assert_eq!(pcm1, pcm2);
    assert_eq!(spp1, spp2);

    let stereo_hops = generate_stereo_pcm16_hops();
    let mut dual_enh =
        SpeechEnhancer::new(EnhancerMode::DualMic(DualMicConfig::with_voice_enhance())).unwrap();

    let run_dual = |enh: &mut SpeechEnhancer| -> (Vec<f32>, Vec<f32>) {
        let mut pcm = Vec::new();
        let mut spps = Vec::new();
        for stereo in stereo_hops.iter().take(60) {
            let mut s_f32 = [0.0f32; NATIVE_STEREO_SAMPLES];
            for (dst, &src) in s_f32.iter_mut().zip(stereo.iter()) {
                *dst = f32::from(src) * PCM16_INV_SCALE;
            }
            let mut out = [0.0f32; NATIVE_HOP_SAMPLES];
            let m = enh.process_stereo_f32(&s_f32, &mut out).unwrap();
            pcm.extend_from_slice(&out);
            spps.push(m.speech_prob.unwrap());
        }
        (pcm, spps)
    };

    let (d_pcm1, d_spp1) = run_dual(&mut dual_enh);
    dual_enh.reset();
    let (d_pcm2, d_spp2) = run_dual(&mut dual_enh);
    assert_eq!(d_pcm1, d_pcm2);
    assert_eq!(d_spp1, d_spp2);
}
