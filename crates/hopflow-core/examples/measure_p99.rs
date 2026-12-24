#![forbid(unsafe_code)]

use std::f32::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

use hopflow_core::{
    Channels, CrossfadeWindow, EgressConfig, EgressPipeline, IngressConfig, IngressPipeline,
    SampleRate, StreamingResampler, VadConfig, VadSegmenter,
};
use hopflow_denoise::VoiceEnhancer;

const TRIALS: usize = 5;
const WARMUP_FRAMES: usize = 500;
const MEASURED_FRAMES: usize = 5_000;
const INGRESS_RING_FRAMES: usize = 200;
const SPEECH_FRAMES: usize = 80;
const FRAME_48K: usize = 480;
const FRAME_16K: usize = 160;
const FRAME_24K_20MS: usize = 480;
const EGRESS_RING_CHUNKS: usize = 64;

const INGRESS_P99_LIMIT_MS: f64 = 1.0;
const INGRESS_RTF_LIMIT: f64 = 0.1;
const EGRESS_P99_LIMIT_MS: f64 = 0.1;

struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_unit_signed(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (self.state >> 40) as u32;
        (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

fn voiced_speech_sample(sample_idx: usize, rate_hz: f32) -> f32 {
    let t = sample_idx as f32 / rate_hz;
    let f0 = 180.0 + 18.0 * (TAU * 3.0 * t).sin();
    let env = 0.65 + 0.35 * (TAU * 4.5 * t).sin();
    let h1 = 0.50 * (TAU * f0 * t).sin();
    let h2 = 0.28 * (TAU * 2.0 * f0 * t + 0.4).sin();
    let h3 = 0.16 * (TAU * 3.0 * f0 * t + 1.1).sin();
    let h4 = 0.10 * (TAU * 5.0 * f0 * t + 0.7).sin();
    let h5 = 0.06 * (TAU * 8.0 * f0 * t + 2.0).sin();
    let h6 = 0.04 * (TAU * 12.0 * f0 * t + 1.5).sin();
    0.34 * env * (h1 + h2 + h3 + h4 + h5 + h6)
}

fn build_mono_ingress_ring(rate_hz: f32, frame_len: usize) -> Vec<Vec<f32>> {
    let mut rng = Lcg::new(0x9E37_79B9_7F4A_7C15);
    let mut frames = Vec::with_capacity(INGRESS_RING_FRAMES);
    for f in 0..INGRESS_RING_FRAMES {
        let is_speech = f < SPEECH_FRAMES;
        let mut frame = Vec::with_capacity(frame_len);
        for i in 0..frame_len {
            let idx = f * frame_len + i;
            let noise = 0.006 * rng.next_unit_signed();
            let speech = if is_speech {
                voiced_speech_sample(idx, rate_hz)
            } else {
                0.0
            };
            frame.push((speech + noise).clamp(-0.98, 0.98));
        }
        frames.push(frame);
    }
    frames
}

fn build_egress_ring() -> Vec<Vec<f32>> {
    let mut rng = Lcg::new(0x243F_6A88_85A3_08D3);
    let mut chunks = Vec::with_capacity(EGRESS_RING_CHUNKS);
    for c in 0..EGRESS_RING_CHUNKS {
        let phase_jump = (c as f32) * 1.17;
        let dc_bias = if c % 2 == 0 { 0.04 } else { -0.03 };
        let mut chunk = Vec::with_capacity(FRAME_24K_20MS);
        for i in 0..FRAME_24K_20MS {
            let t = (c * FRAME_24K_20MS + i) as f32 / 24_000.0;
            let s = 0.56 * (TAU * 220.0 * t + phase_jump).sin()
                + 0.24 * (TAU * 440.0 * t + phase_jump * 0.7).sin()
                + 0.14 * (TAU * 880.0 * t + 0.5).cos()
                + 0.05 * (TAU * 1760.0 * t).sin()
                + 0.02 * rng.next_unit_signed()
                + dc_bias;
            chunk.push(s.clamp(-0.96, 0.96));
        }
        chunks.push(chunk);
    }
    chunks
}

#[derive(Debug, Clone, Copy)]
struct TrialStats {
    p50_ns: u64,
    p95_ns: u64,
    p99_ns: u64,
    max_ns: u64,
    errors: usize,
    segments_emitted: usize,
    samples_emitted: usize,
    checksum: f64,
}

fn percentile_ns(sorted_ns: &[u64], num: usize, den: usize) -> u64 {
    let idx = (sorted_ns.len() * num)
        .div_ceil(den)
        .saturating_sub(1)
        .min(sorted_ns.len() - 1);
    sorted_ns[idx]
}

fn summarize_trial(
    timings_ns: &mut [u64],
    errors: usize,
    segments_emitted: usize,
    samples_emitted: usize,
    checksum: f64,
) -> TrialStats {
    timings_ns.sort_unstable();
    TrialStats {
        p50_ns: percentile_ns(timings_ns, 50, 100),
        p95_ns: percentile_ns(timings_ns, 95, 100),
        p99_ns: percentile_ns(timings_ns, 99, 100),
        max_ns: *timings_ns.last().expect("non-empty timings"),
        errors,
        segments_emitted,
        samples_emitted,
        checksum,
    }
}

fn run_ingress_mono_wiener(frames: &[Vec<f32>], timings_ns: &mut Vec<u64>) -> TrialStats {
    let mut pipeline = IngressPipeline::new(IngressConfig::default()).expect("ingress init");
    for i in 0..WARMUP_FRAMES {
        let _ = pipeline
            .push(&frames[i % frames.len()])
            .expect("warmup push");
    }

    timings_ns.clear();
    let mut errors = 0usize;
    let mut segments_emitted = 0usize;
    let mut samples_emitted = 0usize;
    let mut checksum = 0.0f64;

    for i in 0..MEASURED_FRAMES {
        let frame = &frames[(WARMUP_FRAMES + i) % frames.len()];
        let t0 = Instant::now();
        let res = pipeline.push(black_box(frame));
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        timings_ns.push(elapsed_ns);

        match res {
            Ok(segs) => {
                for seg in segs {
                    segments_emitted += 1;
                    samples_emitted += seg.pcm.len();
                    let head = seg.pcm.first().copied().unwrap_or(0.0);
                    let tail = seg.pcm.last().copied().unwrap_or(0.0);
                    checksum += f64::from(head.abs() + tail.abs() + seg.speech_prob);
                }
            }
            Err(_) => {
                errors += 1;
            }
        }
    }

    checksum = black_box(checksum);
    summarize_trial(
        timings_ns,
        errors,
        segments_emitted,
        samples_emitted,
        checksum,
    )
}

fn run_egress_hann(chunks: &[Vec<f32>], timings_ns: &mut Vec<u64>) -> TrialStats {
    let cfg = EgressConfig {
        sample_rate: SampleRate::Hz24000,
        crossfade_ms: 10.0,
        window: CrossfadeWindow::Hann,
        soft_limit: true,
        dc_block: true,
        frame_ms: Some(20.0),
        ..EgressConfig::default()
    };
    let mut pipeline = EgressPipeline::new(cfg).expect("egress init");
    for i in 0..WARMUP_FRAMES {
        let _ = pipeline.push(&chunks[i % chunks.len()]);
    }

    timings_ns.clear();
    let errors = 0usize;
    let mut samples_emitted = 0usize;
    let mut checksum = 0.0f64;

    for i in 0..MEASURED_FRAMES {
        let chunk = &chunks[(WARMUP_FRAMES + i) % chunks.len()];
        let t0 = Instant::now();
        let out = pipeline.push(black_box(chunk));
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        timings_ns.push(elapsed_ns);

        samples_emitted += out.len();
        if let Some(&first) = out.first() {
            let last = out[out.len() - 1];
            checksum += f64::from(first.abs() + last.abs());
        }
    }

    checksum = black_box(checksum);
    summarize_trial(timings_ns, errors, 0, samples_emitted, checksum)
}

fn run_egress_v02_full(chunks: &[Vec<f32>], timings_ns: &mut Vec<u64>) -> TrialStats {
    let cfg = EgressConfig {
        sample_rate: SampleRate::Hz24000,
        crossfade_ms: 10.0,
        window: CrossfadeWindow::Hann,
        soft_limit: true,
        dc_block: true,
        frame_ms: Some(20.0),
        trim_leading_silence: true,
        target_lufs: Some(-18.0),
        ..EgressConfig::default()
    };
    let mut pipeline = EgressPipeline::new(cfg).expect("egress v02 init");
    for i in 0..WARMUP_FRAMES {
        let _ = pipeline.push(&chunks[i % chunks.len()]);
    }

    timings_ns.clear();
    let errors = usize::from(pipeline.estimated_lufs().is_none());
    let mut samples_emitted = 0usize;
    let mut checksum = 0.0f64;

    for i in 0..MEASURED_FRAMES {
        let chunk = &chunks[(WARMUP_FRAMES + i) % chunks.len()];
        let t0 = Instant::now();
        let out = pipeline.push(black_box(chunk));
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        timings_ns.push(elapsed_ns);

        samples_emitted += out.len();
        if let Some(&first) = out.first() {
            let last = out[out.len() - 1];
            checksum += f64::from(first.abs() + last.abs());
        }
    }

    checksum = black_box(checksum);
    summarize_trial(timings_ns, errors, 0, samples_emitted, checksum)
}

fn run_voice_enhancer(frames: &[Vec<f32>], timings_ns: &mut Vec<u64>) -> TrialStats {
    let mut enhancer = VoiceEnhancer::default();
    let mut scratch = [0.0f32; FRAME_48K];
    for i in 0..WARMUP_FRAMES {
        scratch.copy_from_slice(&frames[i % frames.len()]);
        let _ = enhancer.process_f32(&mut scratch).expect("warmup enhance");
    }

    timings_ns.clear();
    let mut errors = 0usize;
    let mut samples_emitted = 0usize;
    let mut checksum = 0.0f64;

    for i in 0..MEASURED_FRAMES {
        let frame = &frames[(WARMUP_FRAMES + i) % frames.len()];
        let t0 = Instant::now();
        scratch.copy_from_slice(black_box(frame));
        let res = enhancer.process_f32(&mut scratch);
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        timings_ns.push(elapsed_ns);

        match res {
            Ok(spp) => {
                samples_emitted += scratch.len();
                checksum += f64::from(spp + scratch[0].abs() + scratch[FRAME_48K - 1].abs());
            }
            Err(_) => {
                errors += 1;
            }
        }
    }

    checksum = black_box(checksum);
    summarize_trial(timings_ns, errors, 0, samples_emitted, checksum)
}

fn run_resampler(frames: &[Vec<f32>], timings_ns: &mut Vec<u64>) -> TrialStats {
    let mut resampler =
        StreamingResampler::new(SampleRate::Hz48000, SampleRate::Hz16000, Channels::Mono)
            .expect("resampler init");
    for i in 0..WARMUP_FRAMES {
        let _ = resampler
            .push(&frames[i % frames.len()])
            .expect("warmup resample");
    }

    timings_ns.clear();
    let mut errors = 0usize;
    let mut samples_emitted = 0usize;
    let mut checksum = 0.0f64;

    for i in 0..MEASURED_FRAMES {
        let frame = &frames[(WARMUP_FRAMES + i) % frames.len()];
        let t0 = Instant::now();
        let res = resampler.push(black_box(frame));
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        timings_ns.push(elapsed_ns);

        match res {
            Ok(out) => {
                samples_emitted += out.len();
                if let Some(&first) = out.first() {
                    checksum += f64::from(first.abs() + out[out.len() - 1].abs());
                }
            }
            Err(_) => {
                errors += 1;
            }
        }
    }

    checksum = black_box(checksum);
    summarize_trial(timings_ns, errors, 0, samples_emitted, checksum)
}

fn run_vad(frames_16k: &[Vec<f32>], timings_ns: &mut Vec<u64>) -> TrialStats {
    let mut vad = VadSegmenter::new(VadConfig::default()).expect("vad init");
    let mut sample_pos = 0u64;
    for i in 0..WARMUP_FRAMES {
        let ring_i = i % frames_16k.len();
        let spp = if ring_i < SPEECH_FRAMES {
            Some(0.95)
        } else {
            Some(0.83)
        };
        let _ = vad
            .push_frame(&frames_16k[ring_i], sample_pos, spp)
            .expect("warmup vad");
        sample_pos += FRAME_16K as u64;
    }

    timings_ns.clear();
    let mut errors = 0usize;
    let mut segments_emitted = 0usize;
    let mut samples_emitted = 0usize;
    let mut checksum = 0.0f64;

    for i in 0..MEASURED_FRAMES {
        let ring_i = (WARMUP_FRAMES + i) % frames_16k.len();
        let frame = &frames_16k[ring_i];
        let spp = if ring_i < SPEECH_FRAMES {
            Some(0.95)
        } else {
            Some(0.83)
        };
        let pos = sample_pos;
        sample_pos += FRAME_16K as u64;

        let t0 = Instant::now();
        let res = vad.push_frame(black_box(frame), black_box(pos), black_box(spp));
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        timings_ns.push(elapsed_ns);

        match res {
            Ok(Some(seg)) => {
                segments_emitted += 1;
                samples_emitted += seg.pcm.len();
                let head = seg.pcm.first().copied().unwrap_or(0.0);
                let tail = seg.pcm.last().copied().unwrap_or(0.0);
                checksum += f64::from(head.abs() + tail.abs() + seg.speech_prob);
            }
            Ok(None) => {}
            Err(_) => {
                errors += 1;
            }
        }
    }

    checksum = black_box(checksum);
    summarize_trial(
        timings_ns,
        errors,
        segments_emitted,
        samples_emitted,
        checksum,
    )
}

struct AggregateSummary {
    median_p50_ns: u64,
    median_p99_ns: u64,
    min_p99_ns: u64,
    max_p99_ns: u64,
}

fn aggregate_and_print(name: &str, budget_ms: f64, trials: &[TrialStats]) -> AggregateSummary {
    println!("=== {name} (budget = {budget_ms:.1} ms/frame, {MEASURED_FRAMES} frames/trial) ===");
    let mut p50s = Vec::with_capacity(trials.len());
    let mut p99s = Vec::with_capacity(trials.len());

    for (idx, t) in trials.iter().enumerate() {
        p50s.push(t.p50_ns);
        p99s.push(t.p99_ns);
        let p50_us = t.p50_ns as f64 / 1_000.0;
        let p95_us = t.p95_ns as f64 / 1_000.0;
        let p99_us = t.p99_ns as f64 / 1_000.0;
        let max_us = t.max_ns as f64 / 1_000.0;
        let p50_ms = p50_us / 1_000.0;
        let p99_ms = p99_us / 1_000.0;
        let rtf_p50 = p50_ms / budget_ms;
        let rtf_p99 = p99_ms / budget_ms;
        println!(
            "  trial {}: P50={:.2} us ({:.4} ms, RTF={:.5}) | P95={:.2} us | P99={:.2} us ({:.4} ms, RTF={:.5}) | max={:.2} us | errors={} | segments={} | samples={} | checksum={:.3}",
            idx + 1,
            p50_us,
            p50_ms,
            rtf_p50,
            p95_us,
            p99_us,
            p99_ms,
            rtf_p99,
            max_us,
            t.errors,
            t.segments_emitted,
            t.samples_emitted,
            t.checksum
        );
    }

    p50s.sort_unstable();
    p99s.sort_unstable();
    let mid = trials.len() / 2;
    let median_p50_ns = p50s[mid];
    let median_p99_ns = p99s[mid];
    let min_p99_ns = p99s[0];
    let max_p99_ns = p99s[p99s.len() - 1];

    let med_p50_us = median_p50_ns as f64 / 1_000.0;
    let med_p99_us = median_p99_ns as f64 / 1_000.0;
    let med_p99_ms = med_p99_us / 1_000.0;
    let min_p99_us = min_p99_ns as f64 / 1_000.0;
    let max_p99_us = max_p99_ns as f64 / 1_000.0;

    println!(
        "  5-trial summary: median P50={:.2} us ({:.4} ms) | median P99={:.2} us ({:.4} ms, RTF={:.5}) | P99 range={:.2}..{:.2} us",
        med_p50_us,
        med_p50_us / 1_000.0,
        med_p99_us,
        med_p99_ms,
        med_p99_ms / budget_ms,
        min_p99_us,
        max_p99_us
    );
    println!();

    AggregateSummary {
        median_p50_ns,
        median_p99_ns,
        min_p99_ns,
        max_p99_ns,
    }
}

fn main() {
    let mono_48k = build_mono_ingress_ring(48_000.0, FRAME_48K);
    let mono_16k = build_mono_ingress_ring(16_000.0, FRAME_16K);
    let egress_24k = build_egress_ring();

    let mut timings_ns = Vec::with_capacity(MEASURED_FRAMES);
    let mut ingress_trials = Vec::with_capacity(TRIALS);
    let mut egress_trials = Vec::with_capacity(TRIALS);
    let mut egress_v02_trials = Vec::with_capacity(TRIALS);
    let mut enhancer_trials = Vec::with_capacity(TRIALS);
    let mut resampler_trials = Vec::with_capacity(TRIALS);
    let mut vad_trials = Vec::with_capacity(TRIALS);

    for _ in 0..TRIALS {
        ingress_trials.push(run_ingress_mono_wiener(&mono_48k, &mut timings_ns));
        egress_trials.push(run_egress_hann(&egress_24k, &mut timings_ns));
        egress_v02_trials.push(run_egress_v02_full(&egress_24k, &mut timings_ns));
        enhancer_trials.push(run_voice_enhancer(&mono_48k, &mut timings_ns));
        resampler_trials.push(run_resampler(&mono_48k, &mut timings_ns));
        vad_trials.push(run_vad(&mono_16k, &mut timings_ns));
    }

    let ingress_sum =
        aggregate_and_print("ingress_mono_wiener_48k_to_16k_10ms", 10.0, &ingress_trials);
    let egress_sum = aggregate_and_print("egress_hann_soft_limit_24k_20ms", 20.0, &egress_trials);
    let egress_v02_sum = aggregate_and_print("egress_v02_full_24k_20ms", 20.0, &egress_v02_trials);
    let enhancer_sum = aggregate_and_print("stage_voice_enhancer_48k_10ms", 10.0, &enhancer_trials);
    let resampler_sum =
        aggregate_and_print("stage_resampler_48k_to_16k_10ms", 10.0, &resampler_trials);
    let vad_sum = aggregate_and_print("stage_vad_16k_10ms", 10.0, &vad_trials);

    let total_p50 = ingress_sum.median_p50_ns as f64;
    let enhancer_pct = (enhancer_sum.median_p50_ns as f64 / total_p50) * 100.0;
    let resampler_pct = (resampler_sum.median_p50_ns as f64 / total_p50) * 100.0;
    let vad_pct = (vad_sum.median_p50_ns as f64 / total_p50) * 100.0;
    let accounted_pct = enhancer_pct + resampler_pct + vad_pct;

    println!("=== Stage Breakdown (% of ingress_mono_wiener median P50) ===");
    println!(
        "  voice_enhancer : {:.2} us ({:.1}%)",
        enhancer_sum.median_p50_ns as f64 / 1_000.0,
        enhancer_pct
    );
    println!(
        "  resampler      : {:.2} us ({:.1}%)",
        resampler_sum.median_p50_ns as f64 / 1_000.0,
        resampler_pct
    );
    println!(
        "  vad            : {:.2} us ({:.1}%)",
        vad_sum.median_p50_ns as f64 / 1_000.0,
        vad_pct
    );
    println!(
        "  stage sum      : {:.2} us ({:.1}% of end-to-end {:.2} us)",
        (enhancer_sum.median_p50_ns + resampler_sum.median_p50_ns + vad_sum.median_p50_ns) as f64
            / 1_000.0,
        accounted_pct,
        total_p50 / 1_000.0
    );
    println!();

    for (trial_idx, t) in ingress_trials.iter().enumerate() {
        assert_eq!(t.errors, 0, "ingress trial {} had errors", trial_idx + 1);
        assert!(
            t.segments_emitted > 0 && t.samples_emitted > 0 && t.checksum > 0.0,
            "ingress trial {} did not emit real work",
            trial_idx + 1
        );
    }
    for (trial_idx, t) in egress_trials.iter().enumerate() {
        assert_eq!(t.errors, 0, "egress trial {} had errors", trial_idx + 1);
        assert!(
            t.samples_emitted > 0 && t.checksum > 0.0,
            "egress trial {} did not emit real work",
            trial_idx + 1
        );
    }
    for (trial_idx, t) in egress_v02_trials.iter().enumerate() {
        assert_eq!(t.errors, 0, "egress v02 trial {} had errors", trial_idx + 1);
        assert!(
            t.samples_emitted > 0 && t.checksum > 0.0,
            "egress v02 trial {} did not emit real work",
            trial_idx + 1
        );
    }
    for (trial_idx, t) in enhancer_trials.iter().enumerate() {
        assert_eq!(t.errors, 0, "enhancer trial {} had errors", trial_idx + 1);
        assert!(
            t.samples_emitted > 0 && t.checksum > 0.0,
            "enhancer trial {} did not emit real work",
            trial_idx + 1
        );
    }
    for (trial_idx, t) in resampler_trials.iter().enumerate() {
        assert_eq!(t.errors, 0, "resampler trial {} had errors", trial_idx + 1);
        assert!(
            t.samples_emitted > 0 && t.checksum > 0.0,
            "resampler trial {} did not emit real work",
            trial_idx + 1
        );
    }
    for (trial_idx, t) in vad_trials.iter().enumerate() {
        assert_eq!(t.errors, 0, "vad trial {} had errors", trial_idx + 1);
        assert!(
            t.segments_emitted > 0 && t.samples_emitted > 0 && t.checksum > 0.0,
            "vad trial {} did not emit real work",
            trial_idx + 1
        );
    }

    let ingress_p99_ms = ingress_sum.median_p99_ns as f64 / 1_000_000.0;
    let ingress_rtf = ingress_p99_ms / 10.0;
    let egress_p99_ms = egress_sum.median_p99_ns as f64 / 1_000_000.0;
    let egress_v02_p99_ms = egress_v02_sum.median_p99_ns as f64 / 1_000_000.0;

    println!("=== PRD Section 6 Gate Verification ===");
    println!(
        "  ingress median P99 = {:.4} ms (range {:.4}..{:.4} ms), RTF = {:.5} [gate: < {:.1} ms, RTF < {:.1}]",
        ingress_p99_ms,
        ingress_sum.min_p99_ns as f64 / 1_000_000.0,
        ingress_sum.max_p99_ns as f64 / 1_000_000.0,
        ingress_rtf,
        INGRESS_P99_LIMIT_MS,
        INGRESS_RTF_LIMIT
    );
    println!(
        "  egress  median P99 = {:.4} ms (range {:.4}..{:.4} ms) [gate: < {:.1} ms]",
        egress_p99_ms,
        egress_sum.min_p99_ns as f64 / 1_000_000.0,
        egress_sum.max_p99_ns as f64 / 1_000_000.0,
        EGRESS_P99_LIMIT_MS
    );
    println!(
        "  egress_v02 median P99 = {:.4} ms (range {:.4}..{:.4} ms) [gate: < {:.1} ms]",
        egress_v02_p99_ms,
        egress_v02_sum.min_p99_ns as f64 / 1_000_000.0,
        egress_v02_sum.max_p99_ns as f64 / 1_000_000.0,
        EGRESS_P99_LIMIT_MS
    );

    assert!(
        ingress_p99_ms < INGRESS_P99_LIMIT_MS,
        "ingress median P99 {ingress_p99_ms:.4} ms exceeded {INGRESS_P99_LIMIT_MS} ms gate"
    );
    assert!(
        ingress_rtf < INGRESS_RTF_LIMIT,
        "ingress P99 RTF {ingress_rtf:.5} exceeded {INGRESS_RTF_LIMIT} gate"
    );
    assert!(
        egress_p99_ms < EGRESS_P99_LIMIT_MS,
        "egress median P99 {egress_p99_ms:.4} ms exceeded {EGRESS_P99_LIMIT_MS} ms gate"
    );
    assert!(
        egress_v02_p99_ms < EGRESS_P99_LIMIT_MS,
        "egress v02 median P99 {egress_v02_p99_ms:.4} ms exceeded {EGRESS_P99_LIMIT_MS} ms gate"
    );
    println!("  ALL PRD SECTION 6 GATES PASSED.");
}
