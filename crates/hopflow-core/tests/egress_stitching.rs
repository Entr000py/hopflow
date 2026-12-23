use std::f32::consts::TAU;

use hopflow_core::{
    CrossfadeWindow, EgressConfig, EgressPipeline, SampleRate, SlidingWindowConfig,
    SlidingWindowStitcher,
};

fn boundary_jump_energy(signal: &[f32], boundary_index: usize, half_window: usize) -> f64 {
    let start = boundary_index.saturating_sub(half_window).max(1);
    let end = (boundary_index + half_window).min(signal.len());
    signal[start..end]
        .iter()
        .enumerate()
        .map(|(offset, &curr)| {
            let prev = signal[start + offset - 1];
            let diff = f64::from(curr) - f64::from(prev);
            diff * diff
        })
        .sum()
}

fn discontinuous_tts_chunks() -> Vec<Vec<f32>> {
    let sr = 24_000.0f32;
    let chunk_len = 1_920usize;
    let freq_hz = 300.0f32;
    let mut chunks = Vec::with_capacity(4);
    for idx in 0..4 {
        let sign = if idx % 2 == 0 { 1.0f32 } else { -1.0f32 };
        let chunk: Vec<f32> = (0..chunk_len)
            .map(|n| {
                let phase = TAU * freq_hz * n as f32 / sr;
                0.75 * sign * phase.cos()
            })
            .collect();
        chunks.push(chunk);
    }
    chunks
}

#[test]
fn crossfade_reduces_boundary_first_difference_jump_energy_by_at_least_50_percent() {
    let chunks = discontinuous_tts_chunks();
    let chunk_len = chunks[0].len();
    let cf_expected = 240usize;
    let eval_half_window = cf_expected / 2 + 32;

    let mut raw = Vec::with_capacity(chunk_len * chunks.len());
    for chunk in &chunks {
        raw.extend_from_slice(chunk);
    }
    let raw_jump_energy: f64 = (1..chunks.len())
        .map(|k| boundary_jump_energy(&raw, k * chunk_len, eval_half_window))
        .sum();
    assert!(raw_jump_energy > 5.0);

    for window in [
        CrossfadeWindow::Hann,
        CrossfadeWindow::SqrtHann,
        CrossfadeWindow::Linear,
    ] {
        let mut pipeline = EgressPipeline::new(EgressConfig {
            sample_rate: SampleRate::Hz24000,
            crossfade_ms: 10.0,
            window,
            soft_limit: true,
            dc_block: true,
            frame_ms: Some(20.0),
            ..EgressConfig::default()
        })
        .unwrap();

        let cf = pipeline.crossfade_samples();
        assert_eq!(cf, cf_expected);
        let mut stitched = Vec::new();
        for chunk in &chunks {
            let out = pipeline.push(chunk);
            assert_eq!(out.len() % 480, 0);
            stitched.extend_from_slice(out);
        }
        stitched.extend_from_slice(pipeline.flush());

        let stitched_jump_energy: f64 = (1..chunks.len())
            .map(|k| {
                let boundary_center = k * (chunk_len - cf) + cf / 2;
                boundary_jump_energy(&stitched, boundary_center, eval_half_window)
            })
            .sum();

        let reduction_pct = (1.0 - stitched_jump_energy / raw_jump_energy) * 100.0;
        println!(
            "window={window:?} raw_jump_energy={raw_jump_energy:.6} stitched_jump_energy={stitched_jump_energy:.6} reduction={reduction_pct:.2}%"
        );

        assert!(
            reduction_pct >= 50.0,
            "boundary jump energy reduction for {window:?} was {reduction_pct:.2}% (< 50%)"
        );
    }
}

#[test]
fn sliding_window_stitcher_and_egress_pipeline_stream_end_to_end() {
    let samples_per_frame = 240usize;
    let emit_every_frames = 4usize;
    let decode_window_frames = 12usize;
    let total_frames = 22usize;

    let mut stitcher = SlidingWindowStitcher::new(SlidingWindowConfig {
        emit_every_frames,
        decode_window_frames,
        samples_per_frame,
    })
    .unwrap();

    let mut egress = EgressPipeline::new(EgressConfig {
        sample_rate: SampleRate::Hz24000,
        crossfade_ms: 10.0,
        window: CrossfadeWindow::Hann,
        soft_limit: true,
        dc_block: true,
        frame_ms: Some(20.0),
        jitter_capacity_ms: 500.0,
        ..EgressConfig::default()
    })
    .unwrap();

    let reference: Vec<f32> = (0..(total_frames * samples_per_frame))
        .map(|n| 0.65 * (TAU * 350.0 * n as f32 / 24_000.0).sin())
        .collect();

    let mut output = Vec::new();
    let mut emitted_before_second_chunk = false;

    let mut end_frame = emit_every_frames;
    while end_frame <= total_frames {
        let start_frame = end_frame.saturating_sub(decode_window_frames);
        let window = &reference[start_frame * samples_per_frame..end_frame * samples_per_frame];
        let step_pcm = stitcher.extract_step(window).unwrap();
        let out = egress.push(step_pcm);
        assert_eq!(out.len() % 480, 0);
        if end_frame == emit_every_frames {
            emitted_before_second_chunk = !out.is_empty();
        }
        output.extend_from_slice(out);
        end_frame += emit_every_frames;
    }

    let emitted = stitcher.emitted_frames() as usize;
    let remaining = total_frames - emitted;
    let context = emitted.min(decode_window_frames - remaining);
    let flush_window = &reference[(emitted - context) * samples_per_frame..];
    let final_pcm = stitcher
        .extract_window(flush_window, context + remaining, remaining)
        .unwrap();
    output.extend_from_slice(egress.push_with_eos(final_pcm, true));

    assert!(emitted_before_second_chunk);
    assert_eq!(stitcher.emitted_frames(), total_frames as u64);
    assert_eq!(egress.buffered_samples(), 0);
    assert!(egress.flush().is_empty());

    let max_abs = output.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    assert!(max_abs <= egress.config().soft_limit_threshold + 1e-6);
    assert!(output.last().copied().unwrap().abs() < 0.05);
}
