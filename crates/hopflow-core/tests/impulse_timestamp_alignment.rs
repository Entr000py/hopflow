use hopflow_core::{Channels, SampleClock, SampleRate, StreamingResampler};

const DURATION_SECS: u64 = 300;
const CHUNK_SIZES: [usize; 7] = [960, 137, 509, 1021, 313, 1920, 73];
const OLA_HOP_48KHZ: usize = 480;

struct StreamingPeakDetector {
    threshold: f32,
    window_samples: u64,
    active_window_end: Option<u64>,
    best_sample: u64,
    best_abs: f32,
    peaks: Vec<u64>,
}

impl StreamingPeakDetector {
    fn new(out_rate: SampleRate) -> Self {
        Self {
            threshold: 0.10,
            window_samples: u64::from(out_rate.as_hz()) / 20,
            active_window_end: None,
            best_sample: 0,
            best_abs: 0.0,
            peaks: Vec::new(),
        }
    }

    fn feed(&mut self, start_raw_sample: u64, samples: &[f32]) {
        for (offset, &val) in samples.iter().enumerate() {
            let idx = start_raw_sample + offset as u64;
            let mag = val.abs();

            if let Some(end) = self.active_window_end {
                if idx < end {
                    if mag > self.best_abs {
                        self.best_abs = mag;
                        self.best_sample = idx;
                    }
                    continue;
                }
                self.peaks.push(self.best_sample);
                self.active_window_end = None;
                self.best_abs = 0.0;
            }

            if mag > self.threshold {
                self.active_window_end = Some(idx + self.window_samples);
                self.best_sample = idx;
                self.best_abs = mag;
            }
        }
    }

    fn finish(mut self) -> Vec<u64> {
        if self.active_window_end.is_some() {
            self.peaks.push(self.best_sample);
        }
        self.peaks
    }
}

fn impulse_timestamps_ms() -> Vec<u64> {
    let mut times = Vec::with_capacity(33);
    times.push(500);
    times.push(1_337);
    for sec in (10..DURATION_SECS).step_by(10) {
        times.push(sec * 1_000);
    }
    times.push(DURATION_SECS * 1_000 - 500);
    times.push(DURATION_SECS * 1_000 - 5);
    times
}

fn impulse_sample_positions(in_rate: SampleRate, times_ms: &[u64]) -> Vec<(u64, f64)> {
    let hz = u64::from(in_rate.as_hz());
    let phase_offsets = [0u64, 1, 2, 7, 13, 19, 0];
    times_ms
        .iter()
        .enumerate()
        .map(|(i, &ms)| {
            let base = ((u128::from(ms) * u128::from(hz) + 500) / 1_000) as u64;
            let sample_u64 = base + phase_offsets[i % phase_offsets.len()];
            let exact_ms = (sample_u64 as f64) * 1_000.0 / (hz as f64);
            (sample_u64, exact_ms)
        })
        .collect()
}

struct DelayLine {
    buf: Vec<f32>,
    pos: usize,
}

impl DelayLine {
    fn new(delay_samples: usize) -> Self {
        Self {
            buf: vec![0.0; delay_samples],
            pos: 0,
        }
    }

    fn process_in_place(&mut self, samples: &mut [f32]) {
        if self.buf.is_empty() {
            return;
        }
        let len = self.buf.len();
        for s in samples.iter_mut() {
            std::mem::swap(&mut self.buf[self.pos], s);
            self.pos = (self.pos + 1) % len;
        }
    }
}

fn run_single_stage_alignment(
    in_rate: SampleRate,
    out_rate: SampleRate,
    pre_delay_samples: usize,
) -> f64 {
    let times_ms = impulse_timestamps_ms();
    let impulses = impulse_sample_positions(in_rate, &times_ms);
    let total_input_samples = DURATION_SECS * u64::from(in_rate.as_hz()) + pre_delay_samples as u64;

    let mut delay_line = DelayLine::new(pre_delay_samples);
    let mut resampler = StreamingResampler::new(in_rate, out_rate, Channels::Mono).unwrap();
    let mut clock = SampleClock::new(out_rate);
    if pre_delay_samples > 0 {
        clock.add_delay_samples(pre_delay_samples as u64, in_rate);
    }
    clock.add_delay_samples(resampler.output_delay_samples() as u64, out_rate);

    let mut detector = StreamingPeakDetector::new(out_rate);
    let mut chunk_buf = Vec::with_capacity(*CHUNK_SIZES.iter().max().unwrap());

    let mut cursor = 0u64;
    let mut next_impulse = 0usize;
    let mut chunk_idx = 0usize;

    while cursor < total_input_samples {
        let len = (CHUNK_SIZES[chunk_idx % CHUNK_SIZES.len()] as u64)
            .min(total_input_samples - cursor) as usize;
        chunk_buf.clear();
        chunk_buf.resize(len, 0.0);

        let chunk_end = cursor + len as u64;
        while next_impulse < impulses.len() && impulses[next_impulse].0 < chunk_end {
            let offset = (impulses[next_impulse].0 - cursor) as usize;
            chunk_buf[offset] = 1.0;
            next_impulse += 1;
        }

        delay_line.process_in_place(&mut chunk_buf);
        let out = resampler.push(&chunk_buf).unwrap();
        let start_raw = clock.raw_samples();
        detector.feed(start_raw, out);
        clock.advance(out.len() as u64);

        cursor = chunk_end;
        chunk_idx += 1;
    }

    let tail = resampler.flush().unwrap();
    let tail_start = clock.raw_samples();
    detector.feed(tail_start, tail);
    clock.advance(tail.len() as u64);

    let peaks = detector.finish();
    assert_eq!(
        peaks.len(),
        impulses.len(),
        "expected {} impulses for {in_rate} -> {out_rate}, detected {}",
        impulses.len(),
        peaks.len()
    );

    let mut max_err_ms = 0.0f64;
    for (i, (&peak_raw, &(_, expected_ms))) in peaks.iter().zip(impulses.iter()).enumerate() {
        let measured_ms = clock.aligned_ms_clamped(peak_raw);
        let err_ms = (measured_ms - expected_ms).abs();
        if err_ms > max_err_ms {
            max_err_ms = err_ms;
        }
        assert!(
            err_ms <= 1.0,
            "impulse #{i} at {expected_ms:.3} ms ({in_rate} -> {out_rate}): measured {measured_ms:.3} ms (err {err_ms:.4} ms > 1.0 ms)"
        );
    }
    max_err_ms
}

#[test]
fn five_minute_impulse_alignment_48khz_with_ola_to_16khz() {
    let max_err =
        run_single_stage_alignment(SampleRate::Hz48000, SampleRate::Hz16000, OLA_HOP_48KHZ);
    eprintln!("48kHz + 480-sample OLA -> 16kHz (5 min): max abs error = {max_err:.4} ms");
    assert!(max_err <= 1.0);
}

#[test]
fn five_minute_impulse_alignment_44100hz_to_16khz() {
    let max_err = run_single_stage_alignment(SampleRate::Hz44100, SampleRate::Hz16000, 0);
    eprintln!("44.1kHz -> 16kHz (5 min): max abs error = {max_err:.4} ms");
    assert!(max_err <= 1.0);
}

#[test]
fn five_minute_impulse_alignment_24khz_to_16khz() {
    let max_err = run_single_stage_alignment(SampleRate::Hz24000, SampleRate::Hz16000, 0);
    eprintln!("24kHz -> 16kHz (5 min): max abs error = {max_err:.4} ms");
    assert!(max_err <= 1.0);
}

#[test]
fn five_minute_impulse_alignment_44100hz_via_48khz_ola_to_16khz() {
    let times_ms = impulse_timestamps_ms();
    let impulses = impulse_sample_positions(SampleRate::Hz44100, &times_ms);
    let total_input_samples = DURATION_SECS * u64::from(SampleRate::Hz44100.as_hz());

    let mut up =
        StreamingResampler::new(SampleRate::Hz44100, SampleRate::Hz48000, Channels::Mono).unwrap();
    let mut ola_delay = DelayLine::new(OLA_HOP_48KHZ);
    let mut down =
        StreamingResampler::new(SampleRate::Hz48000, SampleRate::Hz16000, Channels::Mono).unwrap();

    let mut clock = SampleClock::new(SampleRate::Hz16000);
    clock.add_delay_samples(up.output_delay_samples() as u64, SampleRate::Hz48000);
    clock.add_delay_samples(OLA_HOP_48KHZ as u64, SampleRate::Hz48000);
    clock.add_delay_samples(down.output_delay_samples() as u64, SampleRate::Hz16000);

    let mut detector = StreamingPeakDetector::new(SampleRate::Hz16000);
    let mut chunk_buf = Vec::with_capacity(*CHUNK_SIZES.iter().max().unwrap());
    let mut mid_buf = Vec::new();

    let mut cursor = 0u64;
    let mut next_impulse = 0usize;
    let mut chunk_idx = 0usize;

    while cursor < total_input_samples {
        let len = (CHUNK_SIZES[chunk_idx % CHUNK_SIZES.len()] as u64)
            .min(total_input_samples - cursor) as usize;
        chunk_buf.clear();
        chunk_buf.resize(len, 0.0);

        let chunk_end = cursor + len as u64;
        while next_impulse < impulses.len() && impulses[next_impulse].0 < chunk_end {
            let offset = (impulses[next_impulse].0 - cursor) as usize;
            chunk_buf[offset] = 1.0;
            next_impulse += 1;
        }

        let up_out = up.push(&chunk_buf).unwrap();
        mid_buf.clear();
        mid_buf.extend_from_slice(up_out);
        ola_delay.process_in_place(&mut mid_buf);

        let down_out = down.push(&mid_buf).unwrap();
        let start_raw = clock.raw_samples();
        detector.feed(start_raw, down_out);
        clock.advance(down_out.len() as u64);

        cursor = chunk_end;
        chunk_idx += 1;
    }

    let up_tail = up.flush().unwrap();
    mid_buf.clear();
    mid_buf.extend_from_slice(up_tail);
    mid_buf.resize(mid_buf.len() + OLA_HOP_48KHZ, 0.0);
    ola_delay.process_in_place(&mut mid_buf);

    let down_mid = down.push(&mid_buf).unwrap();
    let start_raw = clock.raw_samples();
    detector.feed(start_raw, down_mid);
    clock.advance(down_mid.len() as u64);

    let down_tail = down.flush().unwrap();
    let tail_start = clock.raw_samples();
    detector.feed(tail_start, down_tail);
    clock.advance(down_tail.len() as u64);

    let peaks = detector.finish();
    assert_eq!(peaks.len(), impulses.len());

    let mut max_err_ms = 0.0f64;
    for (i, (&peak_raw, &(_, expected_ms))) in peaks.iter().zip(impulses.iter()).enumerate() {
        let measured_ms = clock.aligned_ms_clamped(peak_raw);
        let err_ms = (measured_ms - expected_ms).abs();
        if err_ms > max_err_ms {
            max_err_ms = err_ms;
        }
        assert!(
            err_ms <= 1.0,
            "chained impulse #{i} at {expected_ms:.3} ms: measured {measured_ms:.3} ms (err {err_ms:.4} ms > 1.0 ms)"
        );
    }
    eprintln!(
        "44.1kHz -> 48kHz + 480-sample OLA -> 16kHz (5 min): max abs error = {max_err_ms:.4} ms"
    );
    assert!(max_err_ms <= 1.0);
}
