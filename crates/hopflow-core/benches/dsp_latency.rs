#![forbid(unsafe_code)]

use std::f32::consts::TAU;
use std::hint::black_box;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, Criterion};
use hopflow_core::{
    Channels, CrossfadeWindow, DualMicConfig, EgressConfig, EgressPipeline, EnhancerMode,
    IngressConfig, IngressPipeline, SampleRate, StreamingResampler, VadConfig, VadSegmenter,
};
use hopflow_denoise::VoiceEnhancer;

const INGRESS_RING_FRAMES: usize = 200;
const SPEECH_FRAMES: usize = 80;
const FRAME_48K: usize = 480;
const FRAME_16K: usize = 160;
const FRAME_24K_20MS: usize = 480;
const EGRESS_RING_CHUNKS: usize = 64;
const WARMUP_FRAMES: usize = 500;
const DUAL_MIC_TDOA_SAMPLES: usize = 8;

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

fn build_stereo_ingress_ring() -> Vec<Vec<f32>> {
    let total_samples = INGRESS_RING_FRAMES * FRAME_48K;
    let mut clean = Vec::with_capacity(total_samples);
    for f in 0..INGRESS_RING_FRAMES {
        let is_speech = f < SPEECH_FRAMES;
        for i in 0..FRAME_48K {
            let idx = f * FRAME_48K + i;
            let s = if is_speech {
                voiced_speech_sample(idx, 48_000.0)
            } else {
                0.0
            };
            clean.push(s);
        }
    }

    let mut rng_l = Lcg::new(0xA5A5_1234_5678_9ABC);
    let mut rng_r = Lcg::new(0x5A5A_FEDC_BA98_7654);
    let mut frames = Vec::with_capacity(INGRESS_RING_FRAMES);
    for f in 0..INGRESS_RING_FRAMES {
        let mut frame = Vec::with_capacity(FRAME_48K * 2);
        for i in 0..FRAME_48K {
            let idx = f * FRAME_48K + i;
            let delayed_idx = (idx + total_samples - DUAL_MIC_TDOA_SAMPLES) % total_samples;
            let l = (clean[idx] + 0.007 * rng_l.next_unit_signed()).clamp(-0.98, 0.98);
            let r =
                (0.94 * clean[delayed_idx] + 0.007 * rng_r.next_unit_signed()).clamp(-0.98, 0.98);
            frame.push(l);
            frame.push(r);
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

fn bench_ingress(c: &mut Criterion) {
    let mono_frames = build_mono_ingress_ring(48_000.0, FRAME_48K);
    let stereo_frames = build_stereo_ingress_ring();

    let mut group = c.benchmark_group("ingress");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(100);

    {
        let mut pipeline =
            IngressPipeline::new(IngressConfig::default()).expect("mono_wiener ingress init");
        for i in 0..WARMUP_FRAMES {
            let _ = pipeline
                .push(&mono_frames[i % mono_frames.len()])
                .expect("warmup push");
        }
        let mut idx = WARMUP_FRAMES % mono_frames.len();
        group.bench_function("mono_wiener_48k_to_16k_10ms", |b| {
            b.iter(|| {
                let frame = &mono_frames[idx];
                idx = (idx + 1) % mono_frames.len();
                let segs = pipeline.push(black_box(frame)).expect("push");
                black_box(segs)
            });
        });
    }

    {
        let cfg = IngressConfig {
            enhancer: EnhancerMode::Off,
            ..IngressConfig::default()
        };
        let mut pipeline = IngressPipeline::new(cfg).expect("off ingress init");
        for i in 0..WARMUP_FRAMES {
            let _ = pipeline
                .push(&mono_frames[i % mono_frames.len()])
                .expect("warmup push");
        }
        let mut idx = WARMUP_FRAMES % mono_frames.len();
        group.bench_function("off_48k_to_16k_10ms", |b| {
            b.iter(|| {
                let frame = &mono_frames[idx];
                idx = (idx + 1) % mono_frames.len();
                let segs = pipeline.push(black_box(frame)).expect("push");
                black_box(segs)
            });
        });
    }

    {
        let cfg = IngressConfig {
            channels: Channels::Stereo,
            enhancer: EnhancerMode::DualMic(DualMicConfig::default()),
            ..IngressConfig::default()
        };
        let mut pipeline = IngressPipeline::new(cfg).expect("dual_mic ingress init");
        for i in 0..WARMUP_FRAMES {
            let _ = pipeline
                .push(&stereo_frames[i % stereo_frames.len()])
                .expect("warmup push");
        }
        let mut idx = WARMUP_FRAMES % stereo_frames.len();
        group.bench_function("dual_mic_48k_to_16k_10ms", |b| {
            b.iter(|| {
                let frame = &stereo_frames[idx];
                idx = (idx + 1) % stereo_frames.len();
                let segs = pipeline.push(black_box(frame)).expect("push");
                black_box(segs)
            });
        });
    }

    group.finish();
}

fn bench_ingress_breakdown(c: &mut Criterion) {
    let mono_48k = build_mono_ingress_ring(48_000.0, FRAME_48K);
    let mono_16k = build_mono_ingress_ring(16_000.0, FRAME_16K);

    let mut group = c.benchmark_group("ingress_breakdown");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(100);

    {
        let mut enhancer = VoiceEnhancer::default();
        let mut scratch = [0.0f32; FRAME_48K];
        for i in 0..WARMUP_FRAMES {
            scratch.copy_from_slice(&mono_48k[i % mono_48k.len()]);
            let _ = enhancer.process_f32(&mut scratch).expect("warmup");
        }
        let mut idx = WARMUP_FRAMES % mono_48k.len();
        group.bench_function("voice_enhancer_48k_10ms", |b| {
            b.iter(|| {
                scratch.copy_from_slice(black_box(&mono_48k[idx]));
                idx = (idx + 1) % mono_48k.len();
                let spp = enhancer.process_f32(&mut scratch).expect("enhance");
                black_box((spp, scratch[0]))
            });
        });
    }

    {
        let mut resampler =
            StreamingResampler::new(SampleRate::Hz48000, SampleRate::Hz16000, Channels::Mono)
                .expect("resampler init");
        for i in 0..WARMUP_FRAMES {
            let _ = resampler
                .push(&mono_48k[i % mono_48k.len()])
                .expect("warmup");
        }
        let mut idx = WARMUP_FRAMES % mono_48k.len();
        group.bench_function("resampler_48k_to_16k_10ms", |b| {
            b.iter(|| {
                let frame = &mono_48k[idx];
                idx = (idx + 1) % mono_48k.len();
                let out = resampler.push(black_box(frame)).expect("resample");
                black_box((out.len(), out.first().copied().unwrap_or(0.0)))
            });
        });
    }

    {
        let mut vad = VadSegmenter::new(VadConfig::default()).expect("vad init");
        let mut sample_pos = 0u64;
        for i in 0..WARMUP_FRAMES {
            let ring_i = i % mono_16k.len();
            let spp = if ring_i < SPEECH_FRAMES {
                Some(0.95)
            } else {
                Some(0.83)
            };
            let _ = vad
                .push_frame(&mono_16k[ring_i], sample_pos, spp)
                .expect("warmup");
            sample_pos += FRAME_16K as u64;
        }
        let mut idx = WARMUP_FRAMES % mono_16k.len();
        group.bench_function("vad_16k_10ms", |b| {
            b.iter(|| {
                let frame = &mono_16k[idx];
                let spp = if idx < SPEECH_FRAMES {
                    Some(0.95)
                } else {
                    Some(0.83)
                };
                idx = (idx + 1) % mono_16k.len();
                let pos = sample_pos;
                sample_pos += FRAME_16K as u64;
                let seg = vad
                    .push_frame(black_box(frame), black_box(pos), black_box(spp))
                    .expect("vad");
                black_box(seg)
            });
        });
    }

    group.finish();
}

fn bench_egress(c: &mut Criterion) {
    let chunks = build_egress_ring();

    let mut group = c.benchmark_group("egress");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(100);

    let cases = [
        ("hann_soft_limit_24k_20ms", CrossfadeWindow::Hann),
        ("sqrt_hann_soft_limit_24k_20ms", CrossfadeWindow::SqrtHann),
        ("linear_soft_limit_24k_20ms", CrossfadeWindow::Linear),
    ];

    for (name, window) in cases {
        let cfg = EgressConfig {
            sample_rate: SampleRate::Hz24000,
            crossfade_ms: 10.0,
            window,
            soft_limit: true,
            dc_block: true,
            frame_ms: Some(20.0),
            ..EgressConfig::default()
        };
        let mut pipeline = EgressPipeline::new(cfg).expect("egress init");
        for i in 0..WARMUP_FRAMES {
            let _ = pipeline.push(&chunks[i % chunks.len()]);
        }
        let mut idx = WARMUP_FRAMES % chunks.len();
        group.bench_function(name, |b| {
            b.iter(|| {
                let chunk = &chunks[idx];
                idx = (idx + 1) % chunks.len();
                let out = pipeline.push(black_box(chunk));
                black_box((out.len(), out.first().copied().unwrap_or(0.0)))
            });
        });
    }

    {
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
        let mut idx = WARMUP_FRAMES % chunks.len();
        group.bench_function("hann_v02_trim_lufs_24k_20ms", |b| {
            b.iter(|| {
                let chunk = &chunks[idx];
                idx = (idx + 1) % chunks.len();
                let out = pipeline.push(black_box(chunk));
                black_box((out.len(), out.first().copied().unwrap_or(0.0)))
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_ingress,
    bench_ingress_breakdown,
    bench_egress
);
criterion_main!(benches);
