use std::f32::consts::TAU;

use hopflow_core::{
    Channels, DualMicConfig, EnhancerMode, HopflowError, IngressConfig, IngressPipeline,
    IngressSegment, MonoWienerConfig, SampleRate, VadConfig,
};

struct Xorshift64(u64);

impl Xorshift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_unit_signed(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        let unit = (x >> 40) as f32 / ((1u64 << 24) as f32);
        unit * 2.0 - 1.0
    }

    fn noise_samples(&mut self, len: usize, target_rms: f32) -> Vec<f32> {
        let scale = target_rms * 3.0f32.sqrt();
        (0..len).map(|_| self.next_unit_signed() * scale).collect()
    }
}

fn voiced_speech_sample(t: f32, amp: f32) -> f32 {
    let f0 = 155.0 + 18.0 * (TAU * 2.5 * t).sin();
    let mut sum = 0.0f32;
    for h in 1..=18 {
        let freq = f0 * h as f32;
        if freq > 3_300.0 {
            break;
        }
        let weight = 1.0 / (h as f32).powf(0.65);
        sum += weight * (TAU * freq * t + 0.37 * h as f32).sin();
    }
    sum * amp
}

fn build_mono_speech_with_marker(
    rate: SampleRate,
    noise_rms: f32,
    speech_start_ms: usize,
    speech_end_ms: usize,
    total_ms: usize,
    marker_ms: Option<usize>,
    seed: u64,
) -> Vec<f32> {
    let sr = rate.as_hz() as usize;
    let total_samples = sr * total_ms / 1_000;
    let speech_start = sr * speech_start_ms / 1_000;
    let speech_end = sr * speech_end_ms / 1_000;
    let marker_center = marker_ms.map(|ms| sr * ms / 1_000);
    let marker_half_width = (sr / 16_000).max(1);

    let mut rng = Xorshift64::new(seed);
    let mut pcm = rng.noise_samples(total_samples, noise_rms);

    for (idx, sample) in pcm
        .iter_mut()
        .enumerate()
        .take(speech_end)
        .skip(speech_start)
    {
        let t = idx as f32 / sr as f32;
        *sample += voiced_speech_sample(t, 0.09);
    }

    if let Some(center) = marker_center {
        let gap_half = sr * 15 / 1_000;
        let gap_start = center.saturating_sub(gap_half);
        let gap_end = (center + gap_half).min(total_samples);
        for sample in &mut pcm[gap_start..gap_end] {
            *sample *= 0.1;
        }
        let pulse_start = center.saturating_sub(marker_half_width);
        let pulse_end = (center + marker_half_width + 1).min(total_samples);
        for sample in &mut pcm[pulse_start..pulse_end] {
            *sample = 0.85;
        }
    }

    pcm
}

fn feed_irregular_chunks(
    pipeline: &mut IngressPipeline,
    pcm: &[f32],
    chunk_frames: &[usize],
) -> Vec<IngressSegment> {
    let ch = pipeline.config().channels.as_usize();
    let mut segments = Vec::new();
    let mut cursor = 0usize;
    let mut idx = 0usize;

    while cursor < pcm.len() {
        let frames = chunk_frames[idx % chunk_frames.len()];
        let len = (frames * ch).min(pcm.len() - cursor);
        segments.extend(pipeline.push(&pcm[cursor..cursor + len]).unwrap());
        cursor += len;
        idx += 1;
    }

    segments.extend(pipeline.flush().unwrap());
    segments
}

fn measure_peak_time_ms(
    seg: &IngressSegment,
    out_rate: SampleRate,
    window_start_ms: f64,
    window_end_ms: f64,
) -> f64 {
    let sr = f64::from(out_rate.as_hz());
    let mut best_sample = seg.start_sample;
    let mut best_mag = -1.0f32;

    for (offset, &sample) in seg.pcm.iter().enumerate() {
        let global_sample = seg.start_sample + offset as u64;
        let t_ms = (global_sample as f64) * 1_000.0 / sr;
        if t_ms >= window_start_ms && t_ms <= window_end_ms {
            let mag = sample.abs();
            if mag > best_mag {
                best_mag = mag;
                best_sample = global_sample;
            }
        }
    }

    (best_sample as f64) * 1_000.0 / sr
}

#[test]
fn rejects_invalid_configs_and_unaligned_boundary_inputs() {
    for (enhancer, channels) in [
        (EnhancerMode::Off, Channels::Stereo),
        (
            EnhancerMode::MonoWiener(MonoWienerConfig::default()),
            Channels::Stereo,
        ),
        (
            EnhancerMode::DualMic(DualMicConfig::default()),
            Channels::Mono,
        ),
    ] {
        let err = IngressPipeline::new(IngressConfig {
            enhancer,
            channels,
            ..IngressConfig::default()
        })
        .err()
        .unwrap();
        assert!(matches!(err, HopflowError::InvalidIngressConfig(_)));
    }

    let mut stereo = IngressPipeline::new(IngressConfig {
        channels: Channels::Stereo,
        enhancer: EnhancerMode::DualMic(DualMicConfig::default()),
        ..IngressConfig::default()
    })
    .unwrap();

    assert_eq!(
        stereo.push(&[0.0, 0.1, 0.2]).unwrap_err(),
        HopflowError::UnalignedInterleavedLength {
            len: 3,
            channels: 2,
        }
    );
    assert_eq!(
        stereo.push_i16(&[0, 1, 2, 3, 4]).unwrap_err(),
        HopflowError::UnalignedInterleavedLength {
            len: 5,
            channels: 2,
        }
    );
    assert_eq!(
        stereo.push_i16_le_bytes(&[0u8, 1, 2]).unwrap_err(),
        HopflowError::InvalidPcmBytesLength(3)
    );
    assert_eq!(
        stereo.push_i16_le_bytes(&[0u8, 1, 2, 3, 4, 5]).unwrap_err(),
        HopflowError::UnalignedInterleavedLength {
            len: 3,
            channels: 2,
        }
    );
    assert_eq!(stereo.clock().raw_samples(), 0);
}

#[test]
fn sixty_seconds_silence_and_low_noise_produce_zero_segments() {
    let total_samples = 60 * SampleRate::Hz48000.as_hz() as usize;
    let low_noise_rms = 10.0f32.powf(-48.0 / 20.0);
    let chunks = [960usize, 509, 137, 1_920, 313];

    let silence = vec![0.0f32; total_samples];
    let mut rng = Xorshift64::new(0x1357_9bdf_2468_ace0);
    let low_noise = rng.noise_samples(total_samples, low_noise_rms);

    let mut mono_wiener_silence = IngressPipeline::new(IngressConfig::default()).unwrap();
    let wiener_silence_segs = feed_irregular_chunks(&mut mono_wiener_silence, &silence, &chunks);

    let mut mono_wiener_noise = IngressPipeline::new(IngressConfig::default()).unwrap();
    let wiener_noise_segs = feed_irregular_chunks(&mut mono_wiener_noise, &low_noise, &chunks);

    let off_cfg = IngressConfig {
        enhancer: EnhancerMode::Off,
        ..IngressConfig::default()
    };
    let mut off_silence = IngressPipeline::new(off_cfg).unwrap();
    let off_silence_segs = feed_irregular_chunks(&mut off_silence, &silence, &chunks);

    let mut off_noise = IngressPipeline::new(off_cfg).unwrap();
    let off_noise_segs = feed_irregular_chunks(&mut off_noise, &low_noise, &chunks);

    println!(
        "ingress_60s_rejection wiener_silence={} wiener_noise={} off_silence={} off_noise={}",
        wiener_silence_segs.len(),
        wiener_noise_segs.len(),
        off_silence_segs.len(),
        off_noise_segs.len()
    );

    assert_eq!(wiener_silence_segs.len(), 0);
    assert_eq!(wiener_noise_segs.len(), 0);
    assert_eq!(off_silence_segs.len(), 0);
    assert_eq!(off_noise_segs.len(), 0);
}

#[test]
fn mono_wiener_48khz_to_16khz_segments_speech_with_exact_timestamp_and_waveform_alignment() {
    let mut pipeline = IngressPipeline::new(IngressConfig::default()).unwrap();
    assert_eq!(pipeline.total_delay_samples(), 240);
    assert!((pipeline.total_delay_ms() - 15.0).abs() < 1e-9);

    let noise_rms = 10.0f32.powf(-48.0 / 20.0);
    let pcm = build_mono_speech_with_marker(
        SampleRate::Hz48000,
        noise_rms,
        1_000,
        2_200,
        3_200,
        Some(1_500),
        0xabcd_1234_5678_9ef0,
    );
    let segments = feed_irregular_chunks(&mut pipeline, &pcm, &[960, 313, 509, 137]);

    assert_eq!(segments.len(), 1);
    let seg = &segments[0];
    let peak_ms = measure_peak_time_ms(seg, SampleRate::Hz16000, 1_480.0, 1_520.0);
    let peak_err_ms = (peak_ms - 1_500.0).abs();

    println!(
        "mono_wiener_48k_to_16k delay_samples={} delay_ms={:.3} start_ms={:.2} end_ms={:.2} peak_ms={:.3} peak_err_ms={:.4} speech_prob={:.4}",
        pipeline.total_delay_samples(),
        pipeline.total_delay_ms(),
        seg.start_ms,
        seg.end_ms,
        peak_ms,
        peak_err_ms,
        seg.speech_prob
    );

    assert!(seg.is_final);
    assert!(seg.speech_prob > 0.6);
    assert_eq!(seg.end_sample - seg.start_sample, seg.pcm.len() as u64);
    assert!(
        (seg.start_ms - 750.0).abs() <= 20.0,
        "start_ms={} expected ~750.0",
        seg.start_ms
    );
    assert!(
        (seg.end_ms - 2_700.0).abs() <= 30.0,
        "end_ms={} expected ~2700.0",
        seg.end_ms
    );
    assert!(
        peak_err_ms <= 1.0,
        "waveform peak at {peak_ms:.3} ms differed by {peak_err_ms:.4} ms from 1500.0 ms"
    );
}

#[test]
fn mono_wiener_44100hz_to_16khz_auto_orchestration_and_alignment() {
    let cfg = IngressConfig {
        in_rate: SampleRate::Hz44100,
        out_rate: SampleRate::Hz16000,
        channels: Channels::Mono,
        enhancer: EnhancerMode::MonoWiener(MonoWienerConfig::default()),
        vad: VadConfig::default(),
    };
    let mut pipeline = IngressPipeline::new(cfg).unwrap();
    assert!(
        pipeline.total_delay_samples() > 240,
        "expected pre_resampler + 160 OLA + 80 post_resampler delay, got {}",
        pipeline.total_delay_samples()
    );

    let noise_rms = 10.0f32.powf(-48.0 / 20.0);
    let pcm = build_mono_speech_with_marker(
        SampleRate::Hz44100,
        noise_rms,
        1_000,
        2_200,
        3_200,
        Some(1_500),
        0x55aa_1122_3344_7788,
    );
    let segments = feed_irregular_chunks(&mut pipeline, &pcm, &[882, 257, 441, 173]);

    assert_eq!(segments.len(), 1);
    let seg = &segments[0];
    let peak_ms = measure_peak_time_ms(seg, SampleRate::Hz16000, 1_480.0, 1_520.0);
    let peak_err_ms = (peak_ms - 1_500.0).abs();

    println!(
        "mono_wiener_44100_to_16k delay_samples={} delay_ms={:.3} start_ms={:.2} end_ms={:.2} peak_ms={:.3} peak_err_ms={:.4} speech_prob={:.4}",
        pipeline.total_delay_samples(),
        pipeline.total_delay_ms(),
        seg.start_ms,
        seg.end_ms,
        peak_ms,
        peak_err_ms,
        seg.speech_prob
    );

    assert!(seg.is_final);
    assert!(seg.speech_prob > 0.6);
    assert_eq!(seg.end_sample - seg.start_sample, seg.pcm.len() as u64);
    assert!(
        (seg.start_ms - 750.0).abs() <= 20.0,
        "start_ms={} expected ~750.0",
        seg.start_ms
    );
    assert!(
        (seg.end_ms - 2_700.0).abs() <= 30.0,
        "end_ms={} expected ~2700.0",
        seg.end_ms
    );
    assert!(
        peak_err_ms <= 1.0,
        "waveform peak at {peak_ms:.3} ms differed by {peak_err_ms:.4} ms from 1500.0 ms"
    );
}

#[test]
fn dual_mic_modes_48khz_stereo_to_16khz_mono_delays_and_segmentation() {
    let sr = SampleRate::Hz48000.as_hz() as usize;
    let total_frames = sr * 3_000 / 1_000;
    let speech_start = sr * 1_000 / 1_000;
    let speech_end = sr * 2_400 / 1_000;
    let tdoa_samples = 8usize;
    let noise_rms = 10.0f32.powf(-48.0 / 20.0);

    let mut rng_l = Xorshift64::new(0x1111_2222_3333_4444);
    let mut rng_r = Xorshift64::new(0x9999_8888_7777_6666);
    let noise_l = rng_l.noise_samples(total_frames, noise_rms);
    let noise_r = rng_r.noise_samples(total_frames, noise_rms);

    let mut mono_speech = vec![0.0f32; total_frames];
    for (i, sample) in mono_speech
        .iter_mut()
        .enumerate()
        .take(speech_end)
        .skip(speech_start)
    {
        let t = i as f32 / sr as f32;
        *sample = voiced_speech_sample(t, 0.10);
    }

    let mut stereo_with_silence = Vec::with_capacity(total_frames * 2);
    for i in 0..total_frames {
        let left = mono_speech[i] + noise_l[i];
        let delayed_speech = if i >= tdoa_samples {
            mono_speech[i - tdoa_samples]
        } else {
            0.0
        };
        let right = delayed_speech + noise_r[i];
        stereo_with_silence.push(left);
        stereo_with_silence.push(right);
    }

    let stereo_mid_speech = &stereo_with_silence[..speech_end * 2];

    let cases = [
        ("natural", DualMicConfig::default(), 80u64),
        ("communication", DualMicConfig::communication(), 240u64),
        (
            "with_voice_enhance",
            DualMicConfig::with_voice_enhance(),
            400u64,
        ),
    ];

    for (name, dual_cfg, expected_delay) in cases {
        let cfg = IngressConfig {
            in_rate: SampleRate::Hz48000,
            out_rate: SampleRate::Hz16000,
            channels: Channels::Stereo,
            enhancer: EnhancerMode::DualMic(dual_cfg),
            vad: VadConfig::default(),
        };

        let mut pipeline = IngressPipeline::new(cfg).unwrap();
        assert_eq!(pipeline.total_delay_samples(), expected_delay);

        let segments =
            feed_irregular_chunks(&mut pipeline, &stereo_with_silence, &[960, 277, 509, 131]);
        assert_eq!(segments.len(), 1, "dual_mic {name} expected 1 segment");
        let seg = &segments[0];
        println!(
            "dual_mic_{name} delay_samples={} delay_ms={:.3} start_ms={:.2} end_ms={:.2} speech_prob={:.4}",
            pipeline.total_delay_samples(),
            pipeline.total_delay_ms(),
            seg.start_ms,
            seg.end_ms,
            seg.speech_prob
        );
        assert!(seg.is_final);
        assert!(seg.speech_prob > 0.6);
        assert!(
            (seg.start_ms - 750.0).abs() <= 20.0,
            "dual_mic {name} start_ms={} expected ~750.0",
            seg.start_ms
        );
        assert!(
            (seg.end_ms - 2_900.0).abs() <= 30.0,
            "dual_mic {name} end_ms={} expected ~2900.0",
            seg.end_ms
        );

        pipeline.reset();
        let mut mid_segments = Vec::new();
        for chunk in stereo_mid_speech.chunks(960 * 2) {
            mid_segments.extend(pipeline.push(chunk).unwrap());
        }
        assert!(mid_segments.is_empty());
        assert!(pipeline.is_in_speech());
        let flushed = pipeline.flush().unwrap();
        assert_eq!(flushed.len(), 1);
        assert!(flushed[0].is_final);
        assert!(flushed[0].end_ms >= 2_390.0);
    }
}

#[test]
fn off_mode_48khz_to_16khz_delay_and_segmentation() {
    let cfg = IngressConfig {
        in_rate: SampleRate::Hz48000,
        out_rate: SampleRate::Hz16000,
        channels: Channels::Mono,
        enhancer: EnhancerMode::Off,
        vad: VadConfig::default(),
    };
    let mut pipeline = IngressPipeline::new(cfg).unwrap();
    assert_eq!(pipeline.total_delay_samples(), 80);
    assert!((pipeline.total_delay_ms() - 5.0).abs() < 1e-9);

    let noise_rms = 10.0f32.powf(-48.0 / 20.0);
    let pcm = build_mono_speech_with_marker(
        SampleRate::Hz48000,
        noise_rms,
        1_000,
        2_200,
        3_200,
        Some(1_500),
        0xface_b00c_dead_beef,
    );
    let segments = feed_irregular_chunks(&mut pipeline, &pcm, &[960, 401, 211]);

    assert_eq!(segments.len(), 1);
    let seg = &segments[0];
    let peak_ms = measure_peak_time_ms(seg, SampleRate::Hz16000, 1_480.0, 1_520.0);
    let peak_err_ms = (peak_ms - 1_500.0).abs();

    println!(
        "off_48k_to_16k delay_samples={} delay_ms={:.3} start_ms={:.2} end_ms={:.2} peak_ms={:.3} peak_err_ms={:.4} speech_prob={:.4}",
        pipeline.total_delay_samples(),
        pipeline.total_delay_ms(),
        seg.start_ms,
        seg.end_ms,
        peak_ms,
        peak_err_ms,
        seg.speech_prob
    );

    assert!(seg.is_final);
    assert!(seg.speech_prob > 0.6);
    assert!((seg.start_ms - 750.0).abs() <= 20.0);
    assert!((seg.end_ms - 2_700.0).abs() <= 30.0);
    assert!(peak_err_ms <= 1.0);
}

#[test]
fn boundary_format_parity_f32_i16_and_le_bytes() {
    let noise_rms = 10.0f32.powf(-48.0 / 20.0);
    let raw_f32 = build_mono_speech_with_marker(
        SampleRate::Hz48000,
        noise_rms,
        1_000,
        2_000,
        2_800,
        None,
        0x0123_4567_89ab_cdef,
    );

    let pcm_i16: Vec<i16> = raw_f32
        .iter()
        .map(|&s| {
            (s * 32_768.0)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
        })
        .collect();
    let pcm_f32: Vec<f32> = pcm_i16.iter().map(|&s| f32::from(s) / 32_768.0).collect();
    let mut pcm_bytes = Vec::with_capacity(pcm_i16.len() * 2);
    for &s in &pcm_i16 {
        pcm_bytes.extend_from_slice(&s.to_le_bytes());
    }

    let chunks = [960usize, 313, 509, 137];

    let mut pipe_f32 = IngressPipeline::new(IngressConfig::default()).unwrap();
    let segs_f32 = feed_irregular_chunks(&mut pipe_f32, &pcm_f32, &chunks);

    let mut pipe_i16 = IngressPipeline::new(IngressConfig::default()).unwrap();
    let mut segs_i16 = Vec::new();
    let mut cursor = 0usize;
    let mut idx = 0usize;
    while cursor < pcm_i16.len() {
        let len = chunks[idx % chunks.len()].min(pcm_i16.len() - cursor);
        segs_i16.extend(pipe_i16.push_i16(&pcm_i16[cursor..cursor + len]).unwrap());
        cursor += len;
        idx += 1;
    }
    segs_i16.extend(pipe_i16.flush().unwrap());

    let mut pipe_bytes = IngressPipeline::new(IngressConfig::default()).unwrap();
    let mut segs_bytes = Vec::new();
    let mut cursor = 0usize;
    let mut idx = 0usize;
    while cursor < pcm_i16.len() {
        let len = chunks[idx % chunks.len()].min(pcm_i16.len() - cursor);
        let byte_start = cursor * 2;
        let byte_end = (cursor + len) * 2;
        segs_bytes.extend(
            pipe_bytes
                .push_i16_le_bytes(&pcm_bytes[byte_start..byte_end])
                .unwrap(),
        );
        cursor += len;
        idx += 1;
    }
    segs_bytes.extend(pipe_bytes.flush().unwrap());

    assert_eq!(segs_f32.len(), 1);
    assert_eq!(segs_f32, segs_i16);
    assert_eq!(segs_f32, segs_bytes);
}

#[test]
fn flush_preserves_mid_speech_tail_is_idempotent_and_reset_is_deterministic() {
    let noise_rms = 10.0f32.powf(-48.0 / 20.0);
    let pcm = build_mono_speech_with_marker(
        SampleRate::Hz48000,
        noise_rms,
        600,
        1_400,
        1_400,
        None,
        0x7777_6666_5555_4444,
    );

    let mut pipeline = IngressPipeline::new(IngressConfig::default()).unwrap();

    let mut run1_push = Vec::new();
    for chunk in pcm.chunks(731) {
        run1_push.extend(pipeline.push(chunk).unwrap());
    }
    assert!(run1_push.is_empty());
    assert!(pipeline.is_in_speech());

    let run1_flush = pipeline.flush().unwrap();
    assert_eq!(run1_flush.len(), 1);
    assert!(run1_flush[0].is_final);
    assert!(!pipeline.is_in_speech());
    assert!(
        run1_flush[0].end_ms >= 1_390.0,
        "expected tail preserved near 1400 ms, got {} ms",
        run1_flush[0].end_ms
    );

    let second_flush = pipeline.flush().unwrap();
    assert!(second_flush.is_empty());

    pipeline.reset();
    assert_eq!(pipeline.clock().raw_samples(), 0);
    assert!(!pipeline.is_in_speech());
    assert!(pipeline.flush().unwrap().is_empty());

    let mut run2 = Vec::new();
    for chunk in pcm.chunks(731) {
        run2.extend(pipeline.push(chunk).unwrap());
    }
    run2.extend(pipeline.flush().unwrap());

    assert_eq!(run1_flush, run2);
}

#[test]
fn mono_wiener_does_not_fragment_noisy_8db_sentence_on_short_inter_word_pauses() {
    let sr = SampleRate::Hz48000.as_hz() as usize;
    let mut rng = Xorshift64::new(0x08DB_1234_5678_9ABC);

    let mut clean = vec![0.0f32; sr * 35 / 100];
    let word_scales = [0.50f32, 1.0, 0.38, 1.05, 0.42, 0.85];
    let word_len = sr * 35 / 100;
    let pause_len = sr * 25 / 100;
    for &scale in &word_scales {
        let mut word = vec![0.0f32; word_len];
        let mut lp = 0.0f32;
        let mut hp_prev_x = 0.0f32;
        let mut hp_prev_y = 0.0f32;
        for (i, dst) in word.iter_mut().enumerate() {
            let x = rng.next_unit_signed();
            lp = 0.82 * lp + 0.18 * x;
            let hp = 0.96 * (hp_prev_y + lp - hp_prev_x);
            hp_prev_x = lp;
            hp_prev_y = hp;
            let win = 0.5 * (1.0 - (TAU * i as f32 / word_len as f32).cos());
            *dst = hp * win * scale;
        }
        clean.extend_from_slice(&word);
        clean.resize(clean.len() + pause_len, 0.0);
    }

    let clean_rms = (clean.iter().map(|&s| s * s).sum::<f32>() / clean.len() as f32).sqrt();
    let target_speech_rms = 0.05f32;
    for s in &mut clean {
        *s *= target_speech_rms / clean_rms;
    }

    let target_noise_rms = target_speech_rms / 10.0f32.powf(8.0 / 20.0);
    let raw_noise = rng.noise_samples(clean.len(), 1.0);
    let mut colored = vec![0.0f32; clean.len()];
    let mut prev = 0.0f32;
    for (dst, &n) in colored.iter_mut().zip(raw_noise.iter()) {
        prev = 0.65 * prev + 0.35 * n;
        *dst = prev;
    }
    let colored_rms = (colored.iter().map(|&s| s * s).sum::<f32>() / colored.len() as f32).sqrt();
    let pcm: Vec<f32> = clean
        .iter()
        .zip(colored.iter())
        .map(|(&s, &n)| (s + n * (target_noise_rms / colored_rms)).clamp(-0.98, 0.98))
        .collect();

    let mut pipe_off = IngressPipeline::new(IngressConfig {
        enhancer: EnhancerMode::Off,
        ..IngressConfig::default()
    })
    .unwrap();
    let mut pipe_wiener = IngressPipeline::new(IngressConfig::default()).unwrap();

    let segs_off = feed_irregular_chunks(&mut pipe_off, &pcm, &[960]);
    let segs_wiener = feed_irregular_chunks(&mut pipe_wiener, &pcm, &[960]);

    let samples_off: usize = segs_off.iter().map(|s| s.pcm.len()).sum();
    let samples_wiener: usize = segs_wiener.iter().map(|s| s.pcm.len()).sum();
    let coverage_ratio = samples_wiener as f64 / samples_off.max(1) as f64;
    println!(
        "8dB noisy sentence: off={} segs ({} samples), mono_wiener={} segs ({} samples), ratio={:.3}",
        segs_off.len(),
        samples_off,
        segs_wiener.len(),
        samples_wiener,
        coverage_ratio
    );

    assert_eq!(
        segs_wiener.len(),
        1,
        "mono_wiener fragmented a single sentence with 250ms inter-word pauses into {} segments",
        segs_wiener.len()
    );
    assert!(
        coverage_ratio >= 0.90,
        "mono_wiener dropped noisy 8dB speech: ratio={coverage_ratio:.3}"
    );
}
