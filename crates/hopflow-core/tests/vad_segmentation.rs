use std::f32::consts::TAU;

use hopflow_core::{IngressSegment, SampleRate, VadConfig, VadSegmenter};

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

    fn noise_frame(&mut self, len: usize, target_rms: f32) -> Vec<f32> {
        let mut frame: Vec<f32> = (0..len).map(|_| self.next_unit_signed()).collect();
        let current_rms = (frame.iter().map(|&s| s * s).sum::<f32>() / len as f32).sqrt();
        if current_rms > 0.0 {
            let scale = target_rms / current_rms;
            for s in &mut frame {
                *s *= scale;
            }
        }
        frame
    }
}

fn speech_frame(sample_rate: SampleRate, frame_idx: usize, amp: f32) -> Vec<f32> {
    let sr = sample_rate.as_hz() as f32;
    let len = sample_rate.samples_per_10ms();
    let base = frame_idx * len;
    (0..len)
        .map(|i| {
            let t = (base + i) as f32 / sr;
            amp * (0.65 * (TAU * 220.0 * t).sin()
                + 0.25 * (TAU * 660.0 * t).sin()
                + 0.10 * (TAU * 1_320.0 * t).sin())
        })
        .collect()
}

#[test]
fn sixty_seconds_silence_and_stationary_noise_produce_zero_segments() {
    let total_frames = 6_000usize;
    let frame_samples = SampleRate::Hz16000.samples_per_10ms();

    let mut vad_digital = VadSegmenter::new(VadConfig::default()).unwrap();
    let digital_silence = vec![0.0f32; frame_samples];
    let mut digital_triggers = 0usize;
    for idx in 0..total_frames {
        if vad_digital
            .push_frame(&digital_silence, (idx * frame_samples) as u64, None)
            .unwrap()
            .is_some()
        {
            digital_triggers += 1;
        }
    }
    if vad_digital.flush().is_some() {
        digital_triggers += 1;
    }

    let mut rng_low = Xorshift64::new(0x1234_5678_9abc_def0);
    let low_noise_rms = 10.0f32.powf(-48.0 / 20.0);
    let mut vad_low_noise = VadSegmenter::new(VadConfig::default()).unwrap();
    let mut low_noise_triggers = 0usize;
    for idx in 0..total_frames {
        let frame = rng_low.noise_frame(frame_samples, low_noise_rms);
        if vad_low_noise
            .push_frame(&frame, (idx * frame_samples) as u64, None)
            .unwrap()
            .is_some()
        {
            low_noise_triggers += 1;
        }
    }
    if vad_low_noise.flush().is_some() {
        low_noise_triggers += 1;
    }

    let mut rng_spp = Xorshift64::new(0xfedc_ba98_7654_3210);
    let mut vad_spp_noise = VadSegmenter::new(VadConfig::default()).unwrap();
    let mut spp_noise_triggers = 0usize;
    for idx in 0..total_frames {
        let frame = rng_spp.noise_frame(frame_samples, 0.015);
        if vad_spp_noise
            .push_frame(&frame, (idx * frame_samples) as u64, Some(0.835))
            .unwrap()
            .is_some()
        {
            spp_noise_triggers += 1;
        }
    }
    if vad_spp_noise.flush().is_some() {
        spp_noise_triggers += 1;
    }

    println!(
        "60s_rejection digital_triggers={digital_triggers} low_noise_triggers={low_noise_triggers} spp_noise_triggers={spp_noise_triggers}"
    );
    assert_eq!(digital_triggers, 0);
    assert_eq!(low_noise_triggers, 0);
    assert_eq!(spp_noise_triggers, 0);
}

#[test]
fn pre_roll_preserves_quiet_leading_consonant_exact_waveform_and_start_sample() {
    let frame_samples = SampleRate::Hz16000.samples_per_10ms();
    let mut vad = VadSegmenter::new(VadConfig::default()).unwrap();

    let speech_onset_frame = 100usize;
    let consonant_start_frame = speech_onset_frame - 15;
    let consonant_end_frame = consonant_start_frame + 5;
    let speech_end_frame = speech_onset_frame + 80;
    let total_frames = speech_end_frame + 60;

    let consonant_amp = 10.0f32.powf(-32.0 / 20.0) * 2.0f32.sqrt();
    let voiced_amp = 10.0f32.powf(-14.0 / 20.0) * 2.0f32.sqrt();

    let mut consonant_reference = Vec::new();
    let mut segments = Vec::new();

    for idx in 0..total_frames {
        let (frame, spp) = if (consonant_start_frame..consonant_end_frame).contains(&idx) {
            let f = speech_frame(SampleRate::Hz16000, idx, consonant_amp);
            consonant_reference.extend_from_slice(&f);
            (f, Some(0.84))
        } else if (speech_onset_frame..speech_end_frame).contains(&idx) {
            (
                speech_frame(SampleRate::Hz16000, idx, voiced_amp),
                Some(0.96),
            )
        } else {
            (vec![0.0f32; frame_samples], Some(0.75))
        };

        if let Some(seg) = vad
            .push_frame(&frame, (idx * frame_samples) as u64, spp)
            .unwrap()
        {
            segments.push(seg);
        }
    }
    if let Some(seg) = vad.flush() {
        segments.push(seg);
    }

    assert_eq!(segments.len(), 1);
    let seg = &segments[0];
    let expected_start_frame = speech_onset_frame - 25;
    let expected_start_sample = (expected_start_frame * frame_samples) as u64;

    println!(
        "pre_roll start_sample={} expected={} start_ms={:.2} end_ms={:.2} speech_prob={:.4}",
        seg.start_sample, expected_start_sample, seg.start_ms, seg.end_ms, seg.speech_prob
    );

    assert_eq!(seg.start_sample, expected_start_sample);
    assert!((seg.start_ms - 750.0).abs() < 1e-6);
    assert!(seg.is_final);

    let consonant_offset = (consonant_start_frame - expected_start_frame) * frame_samples;
    let extracted_consonant =
        &seg.pcm[consonant_offset..consonant_offset + consonant_reference.len()];
    assert_eq!(extracted_consonant, consonant_reference.as_slice());
}

#[test]
fn calibrated_spp_and_energy_only_modes_segment_speech_cleanly() {
    let frame_samples = SampleRate::Hz16000.samples_per_10ms();
    let mut rng = Xorshift64::new(0x0102_0304_0506_0708);

    let mut vad_spp = VadSegmenter::new(VadConfig::default()).unwrap();
    let mut vad_energy = VadSegmenter::new(VadConfig::default()).unwrap();
    let mut spp_segments = Vec::new();
    let mut energy_segments = Vec::new();

    for idx in 0..320usize {
        let (frame, spp) = if (100..220).contains(&idx) {
            let mut f = speech_frame(SampleRate::Hz16000, idx, 0.22);
            let n = rng.noise_frame(frame_samples, 0.015);
            for (s, ns) in f.iter_mut().zip(n.iter()) {
                *s += *ns;
            }
            (f, Some(0.96))
        } else {
            (rng.noise_frame(frame_samples, 0.015), Some(0.835))
        };

        let start_sample = (idx * frame_samples) as u64;
        if let Some(seg) = vad_spp.push_frame(&frame, start_sample, spp).unwrap() {
            spp_segments.push(seg);
        }
        if let Some(seg) = vad_energy.push_frame(&frame, start_sample, None).unwrap() {
            energy_segments.push(seg);
        }
    }
    if let Some(seg) = vad_spp.flush() {
        spp_segments.push(seg);
    }
    if let Some(seg) = vad_energy.flush() {
        energy_segments.push(seg);
    }

    assert_eq!(spp_segments.len(), 1);
    assert_eq!(energy_segments.len(), 1);

    let spp_seg = &spp_segments[0];
    let energy_seg = &energy_segments[0];
    println!(
        "spp_mode start_ms={:.1} end_ms={:.1} speech_prob={:.4} | energy_mode start_ms={:.1} end_ms={:.1} speech_prob={:.4}",
        spp_seg.start_ms,
        spp_seg.end_ms,
        spp_seg.speech_prob,
        energy_seg.start_ms,
        energy_seg.end_ms,
        energy_seg.speech_prob
    );

    assert!(spp_seg.is_final);
    assert!(energy_seg.is_final);
    assert_eq!(spp_seg.start_sample, 75 * frame_samples as u64);
    assert_eq!(energy_seg.start_sample, 75 * frame_samples as u64);
    assert_eq!(spp_seg.end_sample, 270 * frame_samples as u64);
    assert_eq!(energy_seg.end_sample, 270 * frame_samples as u64);
    assert!(spp_seg.speech_prob > 0.65);
    assert!(energy_seg.speech_prob > 0.65);
}

#[test]
fn max_segment_sec_splits_at_low_energy_dip_without_gap_or_overlap() {
    let frame_samples = SampleRate::Hz16000.samples_per_10ms();
    let mut vad = VadSegmenter::new(VadConfig::default()).unwrap();

    let total_frames = 4_000usize;
    let dip_frame = 2_720usize;
    let mut segments: Vec<IngressSegment> = Vec::new();

    for idx in 0..total_frames {
        let amp = if idx == dip_frame {
            0.018
        } else if idx.abs_diff(dip_frame) <= 2 {
            0.035
        } else {
            0.25
        };
        let frame = speech_frame(SampleRate::Hz16000, idx, amp);
        if let Some(seg) = vad
            .push_frame(&frame, (idx * frame_samples) as u64, Some(0.95))
            .unwrap()
        {
            segments.push(seg);
        }
    }
    if let Some(seg) = vad.flush() {
        segments.push(seg);
    }

    assert_eq!(segments.len(), 2);
    let first = &segments[0];
    let second = &segments[1];

    println!(
        "low_energy_split first=[{:.1}ms, {:.1}ms] is_final={} prob={:.4} | second=[{:.1}ms, {:.1}ms] is_final={} prob={:.4}",
        first.start_ms,
        first.end_ms,
        first.is_final,
        first.speech_prob,
        second.start_ms,
        second.end_ms,
        second.is_final,
        second.speech_prob
    );

    assert!(!first.is_final);
    assert!(second.is_final);
    assert_eq!(first.start_sample, 0);
    assert_eq!(first.end_sample, ((dip_frame + 1) * frame_samples) as u64);
    assert!((first.end_ms - 27_210.0).abs() < 1e-6);
    assert!(first.end_ms - first.start_ms <= 28_000.0);
    assert_eq!(second.start_sample, first.end_sample);
    assert_eq!(second.end_sample, (total_frames * frame_samples) as u64);
    assert_eq!(
        first.pcm.len() + second.pcm.len(),
        total_frames * frame_samples
    );
}

#[test]
fn sixty_seconds_uninterrupted_uniform_speech_never_exceeds_max_segment_sec() {
    let frame_samples = SampleRate::Hz16000.samples_per_10ms();
    let mut vad = VadSegmenter::new(VadConfig::default()).unwrap();

    let total_frames = 6_000usize;
    let mut segments = Vec::new();
    for idx in 0..total_frames {
        let frame = speech_frame(SampleRate::Hz16000, idx, 0.25);
        if let Some(seg) = vad
            .push_frame(&frame, (idx * frame_samples) as u64, Some(0.96))
            .unwrap()
        {
            segments.push(seg);
        }
    }
    if let Some(seg) = vad.flush() {
        segments.push(seg);
    }

    assert_eq!(segments.len(), 3);
    let mut expected_start = 0u64;
    for (idx, seg) in segments.iter().enumerate() {
        let duration_ms = seg.end_ms - seg.start_ms;
        assert!(
            duration_ms <= 28_000.0 + 1e-9,
            "segment {idx} exceeded 28s: {duration_ms} ms"
        );
        assert_eq!(seg.start_sample, expected_start);
        assert_eq!(seg.end_sample - seg.start_sample, seg.pcm.len() as u64);
        assert_eq!(seg.is_final, idx == segments.len() - 1);
        expected_start = seg.end_sample;
    }
    assert_eq!(expected_start, (total_frames * frame_samples) as u64);
}

#[test]
fn reset_produces_bit_for_bit_identical_segments() {
    let frame_samples = SampleRate::Hz16000.samples_per_10ms();
    let mut vad = VadSegmenter::new(VadConfig::default()).unwrap();

    let run_stream = |vad: &mut VadSegmenter| -> Vec<IngressSegment> {
        let mut rng = Xorshift64::new(0xdead_beef_cafe_babe);
        let mut out = Vec::new();
        for idx in 0..400usize {
            let (frame, spp) = if (60..140).contains(&idx) || (240..330).contains(&idx) {
                (speech_frame(SampleRate::Hz16000, idx, 0.2), Some(0.95))
            } else {
                (rng.noise_frame(frame_samples, 0.012), Some(0.83))
            };
            if let Some(seg) = vad
                .push_frame(&frame, (idx * frame_samples) as u64, spp)
                .unwrap()
            {
                out.push(seg);
            }
        }
        if let Some(seg) = vad.flush() {
            out.push(seg);
        }
        out
    };

    let run1 = run_stream(&mut vad);
    assert_eq!(run1.len(), 2);

    vad.reset();
    assert!(!vad.is_in_speech());
    assert!(vad.flush().is_none());

    let run2 = run_stream(&mut vad);
    assert_eq!(run1, run2);
}
