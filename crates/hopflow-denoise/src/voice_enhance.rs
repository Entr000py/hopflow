//! Single-channel 48 kHz Wiener voice enhancer with per-bin speech presence probability.
//!
//! Adapted from `mic-nr-core` `VoiceEnhancer`: 16-band Wiener gain estimation, decision-directed
//! prior SNR (`xi_dd`), 300-3400 Hz speech presence probability (`spp_bin`), spectral tilt, and
//! 960-sample sqrt-Hann overlap-add with a 480-sample (10 ms) algorithmic delay.

use std::f32::consts::PI;

use crate::audio_utils::{
    clamp_to_i16, soft_limit_pcm16, NATIVE_HOP_SAMPLES, NATIVE_SAMPLE_RATE_HZ, PCM16_INV_SCALE,
    PCM16_SCALE,
};
use crate::enhancer::DenoiseError;
use crate::fft::{real_fft_forward, real_fft_inverse};

const HOP: usize = NATIVE_HOP_SAMPLES;
const WIN: usize = 960;
const FFT: usize = 1024;
const BINS: usize = FFT / 2 + 1;
const BANDS: usize = 16;

/// Default minimum Wiener gain floor for [`VoiceEnhancer`].
pub const DEFAULT_GAIN_FLOOR: f32 = 0.95;

const EPS: f32 = 1.0e-10;
const GAIN_CEIL: f32 = 1.12;
const WIENER_ALPHA: f32 = 0.45;
const ALPHA_XI: f32 = 0.98;
const ALPHA_D_SPEECH: f32 = 0.99;
const ALPHA_D_NOISE: f32 = 0.85;
const SPEECH_PRIOR_Q: f32 = 0.3;
const SPP_SPEECH_HZ_LO: f32 = 300.0;
const SPP_SPEECH_HZ_HI: f32 = 3400.0;

fn hz_to_bin(hz: f32) -> f32 {
    hz * FFT as f32 / NATIVE_SAMPLE_RATE_HZ as f32
}

fn db_to_lin(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

fn tilt_db_at_hz(hz: f32) -> f32 {
    if hz <= 200.0 {
        -0.8
    } else if hz < 1500.0 {
        -0.8 * (1500.0 - hz) / 1300.0
    } else if hz <= 2500.0 {
        0.8 * (hz - 1500.0) / 1000.0
    } else if hz <= 3500.0 {
        0.8
    } else if hz < 8000.0 {
        0.8 * (8000.0 - hz) / 4500.0
    } else {
        0.0
    }
}

fn sanitize_gain_floor(gain_floor: f32) -> f32 {
    if gain_floor.is_finite() && gain_floor > 0.0 {
        gain_floor.min(1.0)
    } else {
        DEFAULT_GAIN_FLOOR
    }
}

/// 48 kHz single-channel 16-band Wiener speech enhancer and SPP estimator.
pub struct VoiceEnhancer {
    have_prev_hop: bool,
    was_enabled: bool,
    gain_floor: f32,
    last_speech_prob: f32,
    analysis_window: [f32; WIN],
    synthesis_window: [f32; WIN],
    prev_input: [f32; HOP],
    ola_overlap: [f32; HOP],
    time_buf: [f32; FFT],
    re: [f32; BINS],
    im: [f32; BINS],
    power: [f32; BINS],
    lambda_d: [f32; BINS],
    xi_prev: [f32; BINS],
    gain_prev: [f32; BINS],
    bin_gain: [f32; BINS],
    tilt_lin: [f32; BINS],
    spp_bin: [f32; BINS],
    band_of_bin: [usize; BINS],
    band_start: [usize; BANDS],
    band_end: [usize; BANDS],
    band_power: [f32; BANDS],
    band_lambda: [f32; BANDS],
    band_gain: [f32; BANDS],
}

impl Default for VoiceEnhancer {
    fn default() -> Self {
        let mut ve = Self {
            have_prev_hop: false,
            was_enabled: false,
            gain_floor: DEFAULT_GAIN_FLOOR,
            last_speech_prob: 0.0,
            analysis_window: [0.0; WIN],
            synthesis_window: [0.0; WIN],
            prev_input: [0.0; HOP],
            ola_overlap: [0.0; HOP],
            time_buf: [0.0; FFT],
            re: [0.0; BINS],
            im: [0.0; BINS],
            power: [0.0; BINS],
            lambda_d: [0.0; BINS],
            xi_prev: [0.0; BINS],
            gain_prev: [0.0; BINS],
            bin_gain: [0.0; BINS],
            tilt_lin: [0.0; BINS],
            spp_bin: [0.0; BINS],
            band_of_bin: [0; BINS],
            band_start: [0; BANDS],
            band_end: [0; BANDS],
            band_power: [0.0; BANDS],
            band_lambda: [0.0; BANDS],
            band_gain: [0.0; BANDS],
        };
        ve.build_tables();
        ve.reset();
        ve
    }
}

impl VoiceEnhancer {
    /// Creates a new [`VoiceEnhancer`] with `gain_floor` clamped to `(0.0, 1.0]`.
    ///
    /// Invalid or non-finite values fall back to [`DEFAULT_GAIN_FLOOR`].
    #[must_use]
    pub fn new(gain_floor: f32) -> Self {
        let mut ve = Self::default();
        ve.set_gain_floor(gain_floor);
        ve
    }

    /// Updates the minimum Wiener gain floor, clamping valid inputs to `(0.0, 1.0]`.
    pub fn set_gain_floor(&mut self, gain_floor: f32) {
        self.gain_floor = sanitize_gain_floor(gain_floor);
    }

    /// Clears all stateful filter and overlap-add buffers while retaining precomputed tables.
    pub fn reset(&mut self) {
        self.have_prev_hop = false;
        self.was_enabled = false;
        self.last_speech_prob = 0.0;
        self.prev_input = [0.0; HOP];
        self.ola_overlap = [0.0; HOP];
        self.lambda_d = [0.0; BINS];
        self.gain_prev.fill(1.0);
        self.xi_prev.fill(1.0);
        self.spp_bin = [0.0; BINS];
    }

    /// Returns the power-weighted 300-3400 Hz speech presence probability for the last hop.
    #[must_use]
    pub fn last_speech_prob(&self) -> f32 {
        self.last_speech_prob
    }

    /// Returns the per-bin speech presence probabilities across all 513 STFT bins.
    #[must_use]
    pub fn spp_bins(&self) -> &[f32; BINS] {
        &self.spp_bin
    }

    fn build_tables(&mut self) {
        for (i, (a, s)) in self
            .analysis_window
            .iter_mut()
            .zip(self.synthesis_window.iter_mut())
            .enumerate()
        {
            let hann = 0.5 - 0.5 * (2.0 * PI * i as f32 / WIN as f32).cos();
            let w = hann.max(0.0).sqrt();
            *a = w;
            *s = w;
        }

        let nyquist = NATIVE_SAMPLE_RATE_HZ as f32 * 0.5;
        let mut edges = [0.0f32; BANDS + 1];
        for (b, edge) in edges.iter_mut().enumerate().take(BANDS).skip(1) {
            let t = b as f32 / BANDS as f32;
            *edge = 50.0 * (nyquist / 50.0).powf(t);
        }
        edges[BANDS] = nyquist;

        for b in 0..BANDS {
            self.band_start[b] =
                (hz_to_bin(edges[b]).floor() as i32).clamp(0, BINS as i32 - 1) as usize;
            self.band_end[b] =
                (hz_to_bin(edges[b + 1]).ceil() as i32).clamp(0, BINS as i32) as usize;
            if self.band_end[b] <= self.band_start[b] {
                self.band_end[b] = (self.band_start[b] + 1).min(BINS);
            }
        }
        self.band_end[BANDS - 1] = BINS;

        for k in 0..BINS {
            self.band_of_bin[k] = BANDS - 1;
            for b in 0..BANDS {
                if (self.band_start[b]..self.band_end[b]).contains(&k) {
                    self.band_of_bin[k] = b;
                    break;
                }
            }
            let hz = k as f32 * NATIVE_SAMPLE_RATE_HZ as f32 / FFT as f32;
            self.tilt_lin[k] = db_to_lin(tilt_db_at_hz(hz));
        }
    }

    fn process_frame_spectrum(&mut self) -> f32 {
        for (dst, &win) in self.time_buf[..WIN]
            .iter_mut()
            .zip(self.analysis_window.iter())
        {
            *dst *= win;
        }
        self.time_buf[WIN..FFT].fill(0.0);

        real_fft_forward(&self.time_buf, &mut self.re, &mut self.im, FFT);

        for k in 0..BINS {
            self.power[k] = self.re[k] * self.re[k] + self.im[k] * self.im[k];
        }

        if self.lambda_d[10] < EPS {
            for (dst, &p) in self.lambda_d.iter_mut().zip(self.power.iter()) {
                *dst = p.max(EPS);
            }
        }

        let mut frame_spp_num = 0.0f32;
        let mut frame_spp_den = 0.0f32;
        let bin_lo = 1.max(hz_to_bin(SPP_SPEECH_HZ_LO) as i32) as usize;
        let bin_hi = (BINS - 1).min(hz_to_bin(SPP_SPEECH_HZ_HI) as i32 as usize);

        for k in 0..BINS {
            let lambda = self.lambda_d[k].max(EPS);
            let gamma = self.power[k] / lambda;
            let xi_inst = (gamma - 1.0).max(0.0);
            let xi_dd = ALPHA_XI * self.gain_prev[k] * self.gain_prev[k] * gamma
                + (1.0 - ALPHA_XI) * xi_inst;
            let xi = xi_dd.max(1.0e-4);
            self.xi_prev[k] = xi;

            let v = (xi / (1.0 + xi)) * gamma;
            let exp_term = v.min(20.0).exp();
            let spp = 1.0 / (1.0 + SPEECH_PRIOR_Q * (1.0 + xi) / exp_term.max(EPS));
            self.spp_bin[k] = spp.clamp(0.0, 1.0);

            let alpha_d =
                self.spp_bin[k] * ALPHA_D_SPEECH + (1.0 - self.spp_bin[k]) * ALPHA_D_NOISE;
            self.lambda_d[k] = alpha_d * self.lambda_d[k] + (1.0 - alpha_d) * self.power[k];
            self.lambda_d[k] = self.lambda_d[k].max(EPS);

            if (bin_lo..=bin_hi).contains(&k) {
                frame_spp_num += self.spp_bin[k] * self.power[k];
                frame_spp_den += self.power[k];
            }
        }

        let frame_spp = if frame_spp_den > EPS {
            (frame_spp_num / frame_spp_den).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.last_speech_prob = frame_spp;

        for b in 0..BANDS {
            let mut p_sum = 0.0f32;
            let mut n_sum = 0.0f32;
            let mut count = 0usize;
            for k in self.band_start[b]..self.band_end[b] {
                p_sum += self.power[k];
                n_sum += self.lambda_d[k];
                count += 1;
            }
            let inv = 1.0 / count.max(1) as f32;
            self.band_power[b] = p_sum * inv;
            self.band_lambda[b] = (n_sum * inv).max(EPS);
            let gamma_b = self.band_power[b] / self.band_lambda[b];
            let xi_b = (gamma_b - 1.0).max(0.0);
            let mut g = xi_b / (1.0 + xi_b);
            g = g.max(EPS).powf(WIENER_ALPHA);
            g = g.max(self.gain_floor);
            if gamma_b > 4.0 {
                g = g * 0.2 + 0.8;
            }
            self.band_gain[b] = g;
        }

        let noise_gate = 1.0 - frame_spp;
        for k in 0..BINS {
            let mut g = self.band_gain[self.band_of_bin[k]];
            let atten_mix = (1.0 - self.spp_bin[k]) * (0.05 + 0.95 * noise_gate);
            g = 1.0 + (g - 1.0) * atten_mix;
            if frame_spp > 0.25 || self.spp_bin[k] > 0.3 {
                g = g.max(0.995);
            }

            let local_snr = self.power[k] / self.lambda_d[k].max(EPS);
            let snr_gate = ((local_snr - 3.0) / 6.0).clamp(0.0, 1.0);
            let tilt_amount = frame_spp * snr_gate;
            let tilt = 1.0 + (self.tilt_lin[k] - 1.0) * tilt_amount;
            g *= tilt;
            g = g.clamp(self.gain_floor, GAIN_CEIL);
            g = 0.9 * self.gain_prev[k] + 0.1 * g;
            self.gain_prev[k] = g;
            self.bin_gain[k] = g;

            self.re[k] *= g;
            self.im[k] *= g;
        }

        real_fft_inverse(&self.re, &self.im, &mut self.time_buf, FFT);
        frame_spp
    }

    fn process_hop_pcm16_scale(&mut self, cur_hop: &[f32; HOP], out_hop: &mut [f32; HOP]) -> f32 {
        if !self.have_prev_hop {
            self.prev_input = *cur_hop;
            self.have_prev_hop = true;
            self.last_speech_prob = 0.0;
            out_hop.fill(0.0);
            return 0.0;
        }

        self.time_buf[..HOP].copy_from_slice(&self.prev_input);
        self.time_buf[HOP..WIN].copy_from_slice(cur_hop);

        let frame_spp = self.process_frame_spectrum();

        for (i, dst) in out_hop.iter_mut().enumerate() {
            let syn = self.time_buf[i] * self.synthesis_window[i];
            let out = self.ola_overlap[i] + syn;
            self.ola_overlap[i] = self.time_buf[i + HOP] * self.synthesis_window[i + HOP];
            *dst = soft_limit_pcm16(out);
        }

        self.prev_input = *cur_hop;
        frame_spp
    }

    /// Processes one 480-sample `i16` hop in place with exact parity to `mic-nr-core`.
    pub fn process_i16(&mut self, mono: &mut [i16], enabled: bool, gain_floor: f32) {
        assert_eq!(mono.len(), HOP);
        self.set_gain_floor(gain_floor);

        if !enabled {
            if self.was_enabled {
                self.reset();
            }
            self.was_enabled = false;
            return;
        }
        self.was_enabled = true;

        let mut cur_hop = [0.0f32; HOP];
        for (dst, &src) in cur_hop.iter_mut().zip(mono.iter()) {
            *dst = f32::from(src);
        }

        let mut out_hop = [0.0f32; HOP];
        self.process_hop_pcm16_scale(&cur_hop, &mut out_hop);

        for (dst, &src) in mono.iter_mut().zip(out_hop.iter()) {
            *dst = clamp_to_i16(f64::from(src));
        }
    }

    /// Processes one 480-sample normalized `[-1.0, 1.0]` `f32` hop in place.
    ///
    /// Returns the power-weighted 300-3400 Hz speech presence probability in `[0.0, 1.0]`.
    pub fn process_f32(&mut self, mono: &mut [f32]) -> Result<f32, DenoiseError> {
        if mono.len() != HOP {
            return Err(DenoiseError::InvalidFrameLength {
                expected: HOP,
                actual: mono.len(),
            });
        }
        self.was_enabled = true;

        let mut cur_hop = [0.0f32; HOP];
        for (dst, &src) in cur_hop.iter_mut().zip(mono.iter()) {
            *dst = src * PCM16_SCALE;
        }

        let mut out_hop = [0.0f32; HOP];
        let speech_prob = self.process_hop_pcm16_scale(&cur_hop, &mut out_hop);

        for (dst, &src) in mono.iter_mut().zip(out_hop.iter()) {
            *dst = src * PCM16_INV_SCALE;
        }

        Ok(speech_prob)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone_mono(frame: usize, amp: f32) -> [i16; HOP] {
        let mut m = [0i16; HOP];
        for (i, sample) in m.iter_mut().enumerate() {
            let t = (frame * HOP + i) as f32 / NATIVE_SAMPLE_RATE_HZ as f32;
            *sample = ((2.0 * PI * 1000.0 * t).sin() * amp) as i16;
        }
        m
    }

    #[test]
    fn disabled_leaves_mono_unchanged() {
        let mut ve = VoiceEnhancer::new(0.95);
        let mut mono = [321i16; HOP];
        ve.process_i16(&mut mono, false, 0.95);
        assert_eq!(mono[0], 321);
    }

    #[test]
    fn enabled_first_frame_zero_delay() {
        let mut ve = VoiceEnhancer::new(0.95);
        let mut mono = tone_mono(0, 10_000.0);
        ve.process_i16(&mut mono, true, 0.95);
        assert!(mono.iter().all(|&x| x == 0));
        assert_eq!(ve.last_speech_prob(), 0.0);
    }

    #[test]
    fn enabled_later_frames_have_energy() {
        let mut ve = VoiceEnhancer::new(0.95);
        let mut mono = [0i16; HOP];
        for f in 0..4 {
            mono = tone_mono(f, 12_000.0);
            ve.process_i16(&mut mono, true, 0.95);
        }
        let energy: i64 = mono.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
        assert!(energy > 1_000_000, "energy={energy}");
    }

    #[test]
    fn gain_floor_sanitized() {
        let mut ve = VoiceEnhancer::new(2.0);
        assert!((ve.gain_floor - 1.0).abs() < 1e-6);
        ve.set_gain_floor(-1.0);
        assert!((ve.gain_floor - DEFAULT_GAIN_FLOOR).abs() < 1e-6);
        ve.set_gain_floor(f32::NAN);
        assert!((ve.gain_floor - DEFAULT_GAIN_FLOOR).abs() < 1e-6);
        ve.set_gain_floor(0.5);
        assert!((ve.gain_floor - 0.5).abs() < 1e-6);
    }

    #[test]
    fn process_f32_rejects_bad_length() {
        let mut ve = VoiceEnhancer::new(0.95);
        let mut short = [0.0f32; 160];
        let err = ve.process_f32(&mut short).unwrap_err();
        assert_eq!(
            err,
            DenoiseError::InvalidFrameLength {
                expected: HOP,
                actual: 160,
            }
        );
    }
}
