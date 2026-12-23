//! Pre-allocated streaming audio resampler built on `rubato::FftFixedIn`.

use rubato::{FftFixedIn, Resampler};

use crate::framer::FrameFramer;
use crate::types::{Channels, HopflowError, SampleRate};

const INITIAL_OUT_BUFFER_FRAMES: usize = 4;

struct FftState {
    resampler: FftFixedIn<f32>,
    framer: FrameFramer,
    in_bufs: Vec<Vec<f32>>,
    out_bufs: Vec<Vec<f32>>,
    has_unflushed: bool,
}

enum ResamplerBackend {
    Passthrough,
    Fft(Box<FftState>),
}

/// Streaming resampler supporting all pairs among [`SampleRate`] for mono and stereo audio.
///
/// When `in_rate == out_rate`, operates as a zero-delay passthrough. Otherwise uses a
/// pre-allocated [`FftFixedIn`] synchronous FFT resampler with 10 ms framing and reusable
/// planar and interleaved buffers.
pub struct StreamingResampler {
    in_rate: SampleRate,
    out_rate: SampleRate,
    channels: Channels,
    backend: ResamplerBackend,
    out_interleaved: Vec<f32>,
}

impl StreamingResampler {
    /// Creates a new streaming resampler for the given input rate, output rate, and channel layout.
    pub fn new(
        in_rate: SampleRate,
        out_rate: SampleRate,
        channels: Channels,
    ) -> Result<Self, HopflowError> {
        let ch = channels.as_usize();
        if in_rate == out_rate {
            let cap = in_rate.samples_per_10ms() * ch * INITIAL_OUT_BUFFER_FRAMES;
            return Ok(Self {
                in_rate,
                out_rate,
                channels,
                backend: ResamplerBackend::Passthrough,
                out_interleaved: Vec::with_capacity(cap),
            });
        }

        let in_chunk = in_rate.samples_per_10ms();
        let resampler = FftFixedIn::<f32>::new(
            in_rate.as_hz() as usize,
            out_rate.as_hz() as usize,
            in_chunk,
            1,
            ch,
        )
        .map_err(|err| HopflowError::ResamplerInit(err.to_string()))?;

        let framer = FrameFramer::new(in_chunk, channels)?;
        let in_bufs = resampler.input_buffer_allocate(true);
        let out_bufs = resampler.output_buffer_allocate(true);
        let out_cap = resampler.output_frames_max() * ch * INITIAL_OUT_BUFFER_FRAMES;

        Ok(Self {
            in_rate,
            out_rate,
            channels,
            backend: ResamplerBackend::Fft(Box::new(FftState {
                resampler,
                framer,
                in_bufs,
                out_bufs,
                has_unflushed: false,
            })),
            out_interleaved: Vec::with_capacity(out_cap),
        })
    }

    /// Pushes an arbitrary-length interleaved slice of input samples and returns the newly
    /// produced interleaved output samples.
    pub fn push(&mut self, interleaved_in: &[f32]) -> Result<&[f32], HopflowError> {
        let ch = self.channels.as_usize();
        if interleaved_in.len() % ch != 0 {
            return Err(HopflowError::UnalignedInterleavedLength {
                len: interleaved_in.len(),
                channels: ch,
            });
        }

        self.out_interleaved.clear();

        match &mut self.backend {
            ResamplerBackend::Passthrough => {
                self.out_interleaved.extend_from_slice(interleaved_in);
                Ok(&self.out_interleaved)
            }
            ResamplerBackend::Fft(state) => {
                let FftState {
                    resampler,
                    framer,
                    in_bufs,
                    out_bufs,
                    has_unflushed,
                } = &mut **state;
                let channels = self.channels;
                let out_interleaved = &mut self.out_interleaved;
                let mut proc_err: Option<HopflowError> = None;

                framer.push(interleaved_in, |frame| {
                    if proc_err.is_some() {
                        return;
                    }
                    match process_interleaved_frame(
                        resampler,
                        channels,
                        frame,
                        in_bufs,
                        out_bufs,
                        out_interleaved,
                    ) {
                        Ok(()) => *has_unflushed = true,
                        Err(err) => proc_err = Some(err),
                    }
                })?;

                if let Some(err) = proc_err {
                    return Err(err);
                }
                Ok(&self.out_interleaved)
            }
        }
    }

    /// Flushes any buffered partial input frame and drains the resampler's internal delay
    /// so trailing audio is emitted.
    pub fn flush(&mut self) -> Result<&[f32], HopflowError> {
        self.out_interleaved.clear();

        match &mut self.backend {
            ResamplerBackend::Passthrough => Ok(&self.out_interleaved),
            ResamplerBackend::Fft(state) => {
                let FftState {
                    resampler,
                    framer,
                    in_bufs,
                    out_bufs,
                    has_unflushed,
                } = &mut **state;
                let channels = self.channels;
                let out_interleaved = &mut self.out_interleaved;
                let mut proc_err: Option<HopflowError> = None;

                let real = framer.flush_zero_padded(|frame| {
                    if let Err(err) = process_interleaved_frame(
                        resampler,
                        channels,
                        frame,
                        in_bufs,
                        out_bufs,
                        out_interleaved,
                    ) {
                        proc_err = Some(err);
                    }
                });
                if let Some(err) = proc_err {
                    return Err(err);
                }
                if real > 0 {
                    *has_unflushed = true;
                }

                if *has_unflushed {
                    for ch_buf in in_bufs.iter_mut() {
                        ch_buf.fill(0.0);
                    }
                    let delay = resampler.output_delay();
                    let mut drained = 0usize;
                    while drained < delay {
                        let (_, out_frames) = resampler
                            .process_into_buffer(in_bufs, out_bufs, None)
                            .map_err(|err| HopflowError::ResamplerProcess(err.to_string()))?;
                        append_interleaved(channels, out_bufs, out_frames, out_interleaved);
                        if out_frames == 0 {
                            break;
                        }
                        drained += out_frames;
                    }
                    resampler.reset();
                    *has_unflushed = false;
                }

                Ok(&self.out_interleaved)
            }
        }
    }

    /// Returns the resampler's algorithmic group delay in output samples (`0` for passthrough).
    #[must_use]
    pub fn output_delay_samples(&self) -> usize {
        match &self.backend {
            ResamplerBackend::Passthrough => 0,
            ResamplerBackend::Fft(state) => state.resampler.output_delay(),
        }
    }

    /// Returns the input sample rate.
    #[must_use]
    pub const fn in_rate(&self) -> SampleRate {
        self.in_rate
    }

    /// Returns the output sample rate.
    #[must_use]
    pub const fn out_rate(&self) -> SampleRate {
        self.out_rate
    }

    /// Returns the configured channel layout.
    #[must_use]
    pub const fn channels(&self) -> Channels {
        self.channels
    }

    /// Clears all internal buffers and filter state while retaining allocated memory.
    pub fn reset(&mut self) {
        self.out_interleaved.clear();
        if let ResamplerBackend::Fft(state) = &mut self.backend {
            state.framer.reset();
            state.resampler.reset();
            state.has_unflushed = false;
        }
    }
}

fn process_interleaved_frame(
    resampler: &mut FftFixedIn<f32>,
    channels: Channels,
    frame: &[f32],
    in_bufs: &mut [Vec<f32>],
    out_bufs: &mut [Vec<f32>],
    out_interleaved: &mut Vec<f32>,
) -> Result<(), HopflowError> {
    match channels {
        Channels::Mono => {
            in_bufs[0][..frame.len()].copy_from_slice(frame);
        }
        Channels::Stereo => {
            let (first, rest) = in_bufs.split_at_mut(1);
            let left = &mut first[0];
            let right = &mut rest[0];
            for (i, pair) in frame.chunks_exact(2).enumerate() {
                left[i] = pair[0];
                right[i] = pair[1];
            }
        }
    }

    let (_, out_frames) = resampler
        .process_into_buffer(in_bufs, out_bufs, None)
        .map_err(|err| HopflowError::ResamplerProcess(err.to_string()))?;
    append_interleaved(channels, out_bufs, out_frames, out_interleaved);
    Ok(())
}

fn append_interleaved(
    channels: Channels,
    out_bufs: &[Vec<f32>],
    out_frames: usize,
    out_interleaved: &mut Vec<f32>,
) {
    match channels {
        Channels::Mono => {
            out_interleaved.extend_from_slice(&out_bufs[0][..out_frames]);
        }
        Channels::Stereo => {
            let left = &out_bufs[0][..out_frames];
            let right = &out_bufs[1][..out_frames];
            out_interleaved.reserve(out_frames * 2);
            for (&l, &r) in left.iter().zip(right.iter()) {
                out_interleaved.push(l);
                out_interleaved.push(r);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn resampler_is_send() {
        assert_send::<StreamingResampler>();
    }

    #[test]
    fn all_sixteen_rate_pairs_preserve_1khz_sine_frequency_and_energy() {
        let freq_hz = 1_000.0f32;
        let duration_secs = 0.25f32;

        for in_rate in SampleRate::ALL {
            for out_rate in SampleRate::ALL {
                let mut resampler =
                    StreamingResampler::new(in_rate, out_rate, Channels::Mono).unwrap();
                if in_rate == out_rate {
                    assert_eq!(resampler.output_delay_samples(), 0);
                } else {
                    assert!(resampler.output_delay_samples() > 0);
                }

                let in_len = (in_rate.as_hz() as f32 * duration_secs) as usize;
                let input: Vec<f32> = (0..in_len)
                    .map(|n| (TAU * freq_hz * n as f32 / in_rate.as_hz() as f32).sin())
                    .collect();

                let mut output = Vec::new();
                for chunk in input.chunks(313) {
                    output.extend_from_slice(resampler.push(chunk).unwrap());
                }
                output.extend_from_slice(resampler.flush().unwrap());

                let out_hz = out_rate.as_hz() as f32;
                let start = (out_hz * 0.05) as usize;
                let end = (out_hz * 0.20) as usize;
                let slice = &output[start..end];

                let rms = (slice.iter().map(|&s| s * s).sum::<f32>() / slice.len() as f32).sqrt();
                let expected_rms = std::f32::consts::FRAC_1_SQRT_2;
                assert!(
                    (rms - expected_rms).abs() < 0.03,
                    "RMS mismatch for {in_rate} -> {out_rate}: got {rms}, expected ~{expected_rms}"
                );

                let zero_crossings = slice
                    .windows(2)
                    .filter(|w| w[0] <= 0.0 && w[1] > 0.0)
                    .count();
                let measured_freq = zero_crossings as f32 / 0.15;
                assert!(
                    (measured_freq - freq_hz).abs() < 20.0,
                    "frequency mismatch for {in_rate} -> {out_rate}: got {measured_freq} Hz"
                );
            }
        }
    }

    #[test]
    fn stereo_keeps_channels_isolated_and_rejects_unaligned_input() {
        let mut resampler =
            StreamingResampler::new(SampleRate::Hz48000, SampleRate::Hz16000, Channels::Stereo)
                .unwrap();

        assert_eq!(
            resampler.push(&[0.0, 0.0, 0.0]).unwrap_err(),
            HopflowError::UnalignedInterleavedLength {
                len: 3,
                channels: 2,
            }
        );

        let frames = 4_800;
        let mut interleaved = Vec::with_capacity(frames * 2);
        for n in 0..frames {
            let left = (TAU * 440.0 * n as f32 / 48_000.0).sin();
            interleaved.push(left);
            interleaved.push(0.0);
        }

        let mut output = Vec::new();
        for chunk in interleaved.chunks(502) {
            output.extend_from_slice(resampler.push(chunk).unwrap());
        }
        output.extend_from_slice(resampler.flush().unwrap());

        assert_eq!(output.len() % 2, 0);
        let left_peak = output
            .iter()
            .step_by(2)
            .map(|s| s.abs())
            .fold(0.0f32, f32::max);
        let right_peak = output
            .iter()
            .skip(1)
            .step_by(2)
            .map(|s| s.abs())
            .fold(0.0f32, f32::max);

        assert!(left_peak > 0.8);
        assert!(right_peak < 1e-6);
    }

    #[test]
    fn passthrough_copies_exact_samples_with_zero_delay() {
        let mut resampler =
            StreamingResampler::new(SampleRate::Hz48000, SampleRate::Hz48000, Channels::Stereo)
                .unwrap();
        assert_eq!(resampler.in_rate(), SampleRate::Hz48000);
        assert_eq!(resampler.out_rate(), SampleRate::Hz48000);
        assert_eq!(resampler.channels(), Channels::Stereo);
        assert_eq!(resampler.output_delay_samples(), 0);

        let input = [0.25f32, -0.5, 0.75, -0.125, 0.0, 1.0];
        assert_eq!(resampler.push(&input).unwrap(), &input);
        assert!(resampler.flush().unwrap().is_empty());
    }

    #[test]
    fn reset_restores_exact_deterministic_output() {
        let mut resampler =
            StreamingResampler::new(SampleRate::Hz44100, SampleRate::Hz16000, Channels::Mono)
                .unwrap();

        let input: Vec<f32> = (0..4_410)
            .map(|n| (TAU * 750.0 * n as f32 / 44_100.0).sin())
            .collect();

        let mut first_run = Vec::new();
        for chunk in input.chunks(257) {
            first_run.extend_from_slice(resampler.push(chunk).unwrap());
        }
        first_run.extend_from_slice(resampler.flush().unwrap());

        resampler.reset();
        assert!(resampler.flush().unwrap().is_empty());

        let mut second_run = Vec::new();
        for chunk in input.chunks(257) {
            second_run.extend_from_slice(resampler.push(chunk).unwrap());
        }
        second_run.extend_from_slice(resampler.flush().unwrap());

        assert_eq!(first_run, second_run);
    }
}
