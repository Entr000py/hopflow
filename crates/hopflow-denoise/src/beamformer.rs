//! Two-mic 48 kHz GCC-PHAT TDOA and delay-and-sum beamformer adapted from `mic-nr-core`.

use std::f32::consts::PI;

use crate::audio_utils::{
    analyze_dual_mic_pcm16, clamp_to_i16, stereo_to_mono_average_f32, stereo_to_mono_average_i16,
    NATIVE_HOP_SAMPLES, NATIVE_SAMPLE_RATE_HZ, NATIVE_STEREO_SAMPLES, PCM16_INV_SCALE, PCM16_SCALE,
};
use crate::enhancer::DenoiseError;
use crate::fft::{real_fft_forward, real_fft_inverse};

const HOP: usize = NATIVE_HOP_SAMPLES;
const WIN: usize = 960;
const FFT: usize = 1024;
const BINS: usize = FFT / 2 + 1;
const TAU_SEARCH_MIN: usize = 0;
const TAU_SEARCH_MAX: usize = 47;
const TDOA_SMOOTH: f32 = 0.2;
const GCC_PEAK_MIN: f32 = 0.05;
const EPS: f32 = 1.0e-12;
const SPEECH_HZ_LO: f32 = 300.0;
const SPEECH_HZ_HI: f32 = 3400.0;
const SPEECH_ENERGY_GATE: f32 = 5.0e9;

/// Dual-microphone GCC-PHAT TDOA estimator and delay-and-sum beamformer at 48 kHz.
pub struct Beamformer {
    have_prev: bool,
    tdoa_smooth: f32,
    right_polarity: f32,
    prev_left: [f32; HOP],
    prev_right: [f32; HOP],
    analysis_window: [f32; WIN],
    left_time: [f32; FFT],
    right_time: [f32; FFT],
    left_re: [f32; BINS],
    left_im: [f32; BINS],
    right_re: [f32; BINS],
    right_im: [f32; BINS],
    gcc_re: [f32; BINS],
    gcc_im: [f32; BINS],
    xcorr: [f32; FFT],
}

impl Default for Beamformer {
    fn default() -> Self {
        let mut bf = Self {
            have_prev: false,
            tdoa_smooth: 0.0,
            right_polarity: 1.0,
            prev_left: [0.0; HOP],
            prev_right: [0.0; HOP],
            analysis_window: [0.0; WIN],
            left_time: [0.0; FFT],
            right_time: [0.0; FFT],
            left_re: [0.0; BINS],
            left_im: [0.0; BINS],
            right_re: [0.0; BINS],
            right_im: [0.0; BINS],
            gcc_re: [0.0; BINS],
            gcc_im: [0.0; BINS],
            xcorr: [0.0; FFT],
        };
        bf.build_analysis_window();
        bf
    }
}

impl Beamformer {
    /// Creates a new [`Beamformer`] with precomputed Hann analysis window.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets smoothed TDOA, polarity, and history buffers without reallocating.
    pub fn reset(&mut self) {
        self.have_prev = false;
        self.tdoa_smooth = 0.0;
        self.right_polarity = 1.0;
        self.prev_left = [0.0; HOP];
        self.prev_right = [0.0; HOP];
    }

    fn build_analysis_window(&mut self) {
        for (i, w) in self.analysis_window.iter_mut().enumerate() {
            *w = 0.5 - 0.5 * (2.0 * PI * i as f32 / WIN as f32).cos();
        }
    }

    fn process_hop_pcm16_scale(
        &mut self,
        cur_left: &[f32; HOP],
        cur_right_raw: &[f32; HOP],
        out_hop: &mut [f32; HOP],
    ) {
        let (invalid, polarity) = analyze_dual_mic_pcm16(cur_left, cur_right_raw);
        self.right_polarity = polarity;

        let mut cur_right = [0.0f32; HOP];
        for (dst, &src) in cur_right.iter_mut().zip(cur_right_raw.iter()) {
            *dst = src * polarity;
        }

        if !self.have_prev || invalid {
            self.prev_left = *cur_left;
            self.prev_right = cur_right;
            self.have_prev = true;
            if invalid {
                self.tdoa_smooth = 0.0;
            }
            for ((dst, &l), &r) in out_hop
                .iter_mut()
                .zip(cur_left.iter())
                .zip(cur_right_raw.iter())
            {
                *dst = 0.5 * (l + r);
            }
            return;
        }

        self.left_time[..HOP].copy_from_slice(&self.prev_left);
        self.left_time[HOP..WIN].copy_from_slice(cur_left);
        self.right_time[..HOP].copy_from_slice(&self.prev_right);
        self.right_time[HOP..WIN].copy_from_slice(&cur_right);
        self.left_time[WIN..FFT].fill(0.0);
        self.right_time[WIN..FFT].fill(0.0);

        let (tdoa_inst, speech_band_energy) = self.estimate_tdoa_gcc_phat();
        if tdoa_inst.is_finite() && speech_band_energy >= SPEECH_ENERGY_GATE {
            self.tdoa_smooth = (1.0 - TDOA_SMOOTH) * self.tdoa_smooth + TDOA_SMOOTH * tdoa_inst;
            self.tdoa_smooth = self
                .tdoa_smooth
                .clamp(TAU_SEARCH_MIN as f32, TAU_SEARCH_MAX as f32);
        }

        self.delay_and_sum(cur_left, &cur_right, out_hop, self.tdoa_smooth);

        self.prev_left = *cur_left;
        self.prev_right = cur_right;
    }

    /// Processes one 960-sample interleaved `i16` stereo hop into a 480-sample mono hop.
    pub fn process_i16(&mut self, stereo: &[i16], mono: &mut [i16], enable_beamforming: bool) {
        assert_eq!(stereo.len(), NATIVE_STEREO_SAMPLES);
        assert_eq!(mono.len(), HOP);

        if !enable_beamforming {
            self.reset();
            stereo_to_mono_average_i16(stereo, mono);
            return;
        }

        let mut cur_left = [0.0f32; HOP];
        let mut cur_right_raw = [0.0f32; HOP];
        for ((l, r), pair) in cur_left
            .iter_mut()
            .zip(cur_right_raw.iter_mut())
            .zip(stereo.chunks_exact(2))
        {
            *l = f32::from(pair[0]);
            *r = f32::from(pair[1]);
        }

        let mut out_hop = [0.0f32; HOP];
        self.process_hop_pcm16_scale(&cur_left, &cur_right_raw, &mut out_hop);

        for (dst, &src) in mono.iter_mut().zip(out_hop.iter()) {
            *dst = clamp_to_i16(f64::from(src));
        }
    }

    /// Processes one 960-sample normalized interleaved `f32` stereo hop into a 480-sample mono hop.
    pub fn process_f32(
        &mut self,
        stereo: &[f32],
        mono: &mut [f32],
        enable_beamforming: bool,
    ) -> Result<(), DenoiseError> {
        if stereo.len() != NATIVE_STEREO_SAMPLES {
            return Err(DenoiseError::InvalidFrameLength {
                expected: NATIVE_STEREO_SAMPLES,
                actual: stereo.len(),
            });
        }
        if mono.len() != HOP {
            return Err(DenoiseError::InvalidFrameLength {
                expected: HOP,
                actual: mono.len(),
            });
        }

        if !enable_beamforming {
            self.reset();
            stereo_to_mono_average_f32(stereo, mono);
            return Ok(());
        }

        let mut cur_left = [0.0f32; HOP];
        let mut cur_right_raw = [0.0f32; HOP];
        for ((l, r), pair) in cur_left
            .iter_mut()
            .zip(cur_right_raw.iter_mut())
            .zip(stereo.chunks_exact(2))
        {
            *l = pair[0] * PCM16_SCALE;
            *r = pair[1] * PCM16_SCALE;
        }

        let mut out_hop = [0.0f32; HOP];
        self.process_hop_pcm16_scale(&cur_left, &cur_right_raw, &mut out_hop);

        for (dst, &src) in mono.iter_mut().zip(out_hop.iter()) {
            *dst = src * PCM16_INV_SCALE;
        }

        Ok(())
    }

    fn estimate_tdoa_gcc_phat(&mut self) -> (f32, f32) {
        for ((l, r), &win) in self.left_time[..WIN]
            .iter_mut()
            .zip(self.right_time[..WIN].iter_mut())
            .zip(self.analysis_window.iter())
        {
            *l *= win;
            *r *= win;
        }

        real_fft_forward(&self.left_time, &mut self.left_re, &mut self.left_im, FFT);
        real_fft_forward(
            &self.right_time,
            &mut self.right_re,
            &mut self.right_im,
            FFT,
        );

        let bin_hz = NATIVE_SAMPLE_RATE_HZ as f32 / FFT as f32;
        let bin_lo = ((SPEECH_HZ_LO / bin_hz).floor() as usize).max(1);
        let bin_hi = (BINS - 1).min((SPEECH_HZ_HI / bin_hz).ceil() as usize);

        let mut band_energy = 0.0f32;
        for k in 0..BINS {
            if !(bin_lo..=bin_hi).contains(&k) {
                self.gcc_re[k] = 0.0;
                self.gcc_im[k] = 0.0;
                continue;
            }
            let left_pow = self.left_re[k] * self.left_re[k] + self.left_im[k] * self.left_im[k];
            let right_pow =
                self.right_re[k] * self.right_re[k] + self.right_im[k] * self.right_im[k];
            band_energy += 0.5 * (left_pow + right_pow);
            let num_re = self.left_re[k] * self.right_re[k] + self.left_im[k] * self.right_im[k];
            let num_im = self.left_im[k] * self.right_re[k] - self.left_re[k] * self.right_im[k];
            let mag = left_pow.sqrt() * right_pow.sqrt() + EPS;
            self.gcc_re[k] = num_re / mag;
            self.gcc_im[k] = num_im / mag;
        }

        real_fft_inverse(&self.gcc_re, &self.gcc_im, &mut self.xcorr, FFT);

        let mut best_val = -1.0e30f32;
        let mut abs_sum = 0.0f32;
        let mut best_lag = 0usize;
        let mut lag_count = 0usize;
        for lag in TAU_SEARCH_MIN..=TAU_SEARCH_MAX {
            let v = self.xcorr[lag];
            abs_sum += v.abs();
            lag_count += 1;
            if v > best_val {
                best_val = v;
                best_lag = lag;
            }
        }

        let mean_abs = abs_sum / lag_count.max(1) as f32;
        if !best_val.is_finite()
            || !mean_abs.is_finite()
            || best_val <= mean_abs * 1.5
            || best_val <= GCC_PEAK_MIN
        {
            return (f32::NAN, band_energy);
        }

        let idx_m = (best_lag + FFT - 1) % FFT;
        let idx_p = (best_lag + 1) % FFT;
        let ym = self.xcorr[idx_m];
        let y0 = self.xcorr[best_lag];
        let yp = self.xcorr[idx_p];
        let mut frac = 0.0f32;
        let denom_parab = 2.0 * (2.0 * y0 - yp - ym);
        if denom_parab.abs() > EPS {
            frac = ((ym - yp) / denom_parab).clamp(-0.5, 0.5);
        }
        (best_lag as f32 + frac, band_energy)
    }

    fn delay_and_sum(
        &self,
        cur_left: &[f32; HOP],
        cur_right: &[f32; HOP],
        out_hop: &mut [f32; HOP],
        tdoa: f32,
    ) {
        let mut left_buf = [0.0f32; WIN];
        let mut right_buf = [0.0f32; WIN];
        left_buf[..HOP].copy_from_slice(&self.prev_left);
        left_buf[HOP..WIN].copy_from_slice(cur_left);
        right_buf[..HOP].copy_from_slice(&self.prev_right);
        right_buf[HOP..WIN].copy_from_slice(cur_right);

        let delay_left = (-tdoa).max(0.0);
        let delay_right = tdoa.max(0.0);

        let sample_at = |buf: &[f32; WIN], src: f32| -> f32 {
            let i0 = src.floor() as i32;
            let frac = src - i0 as f32;
            let i1 = i0 + 1;
            let s0 = buf[i0.clamp(0, WIN as i32 - 1) as usize];
            let s1 = buf[i1.clamp(0, WIN as i32 - 1) as usize];
            s0 + frac * (s1 - s0)
        };

        for (i, dst) in out_hop.iter_mut().enumerate() {
            let base = (HOP + i) as f32;
            let left = sample_at(&left_buf, base - delay_left);
            let right = sample_at(&right_buf, base - delay_right);
            *dst = (left + right) * 0.5;
        }
    }

    #[cfg(test)]
    pub(crate) fn tdoa_smooth(&self) -> f32 {
        self.tdoa_smooth
    }

    #[cfg(test)]
    fn estimate_tdoa_from_hops_for_test(
        &mut self,
        prev_left: &[f32; HOP],
        prev_right: &[f32; HOP],
        cur_left: &[f32; HOP],
        cur_right: &[f32; HOP],
    ) -> (f32, f32) {
        self.left_time[..HOP].copy_from_slice(prev_left);
        self.left_time[HOP..WIN].copy_from_slice(cur_left);
        self.right_time[..HOP].copy_from_slice(prev_right);
        self.right_time[HOP..WIN].copy_from_slice(cur_right);
        self.left_time[WIN..FFT].fill(0.0);
        self.right_time[WIN..FFT].fill(0.0);
        self.estimate_tdoa_gcc_phat()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speech_noise(i: usize) -> f32 {
        let mut x = 0.0f32;
        for h in 3..35 {
            let f = 100.0 * h as f32;
            if !(SPEECH_HZ_LO..=SPEECH_HZ_HI).contains(&f) {
                continue;
            }
            let phase = (i as f32 * 12.9898 + h as f32 * 78.233).sin() * 43_758.545;
            let amp = 900.0 + (phase.fract() * 400.0);
            let t = i as f32 / NATIVE_SAMPLE_RATE_HZ as f32;
            x += (2.0 * PI * f * t + phase.fract() * PI).sin() * amp;
        }
        x
    }

    #[test]
    fn disabled_bf_averages() {
        let mut bf = Beamformer::new();
        let mut stereo = [0i16; NATIVE_STEREO_SAMPLES];
        for pair in stereo.chunks_exact_mut(2) {
            pair[0] = 100;
            pair[1] = 200;
        }
        let mut mono = [0i16; HOP];
        bf.process_i16(&stereo, &mut mono, false);
        assert_eq!(mono[0], 150);
        assert_eq!(mono[HOP - 1], 150);
    }

    #[test]
    fn identical_channels_treated_invalid_and_average() {
        let mut bf = Beamformer::new();
        let stereo = [1000i16; NATIVE_STEREO_SAMPLES];
        let mut mono = [0i16; HOP];
        bf.process_i16(&stereo, &mut mono, true);
        assert_eq!(mono[0], 1000);
        bf.process_i16(&stereo, &mut mono, true);
        assert_eq!(mono[0], 1000);
        assert!((bf.tdoa_smooth() - 0.0).abs() < 1e-6);
    }

    #[test]
    fn gcc_phat_estimates_positive_lag_when_left_delayed() {
        let delay = 12usize;
        let mut prev_l = [0.0f32; HOP];
        let mut prev_r = [0.0f32; HOP];
        let mut cur_l = [0.0f32; HOP];
        let mut cur_r = [0.0f32; HOP];
        for i in 0..HOP {
            prev_r[i] = speech_noise(i);
            cur_r[i] = speech_noise(HOP + i);
            let pl = i as isize - delay as isize;
            prev_l[i] = if pl < 0 {
                0.0
            } else {
                speech_noise(pl as usize)
            };
            let cl = (HOP + i) as isize - delay as isize;
            cur_l[i] = if cl < 0 {
                0.0
            } else {
                speech_noise(cl as usize)
            };
        }
        let mut bf = Beamformer::new();
        let (tdoa, energy) = bf.estimate_tdoa_from_hops_for_test(&prev_l, &prev_r, &cur_l, &cur_r);
        assert!(
            energy >= SPEECH_ENERGY_GATE,
            "speech-band energy too low: {energy}"
        );
        assert!(
            tdoa.is_finite() && (tdoa - delay as f32).abs() < 2.0,
            "expected TDOA near {delay}, got {tdoa}"
        );
    }

    #[test]
    fn process_with_delayed_left_moves_tdoa() {
        let delay = 12usize;
        let mut bf = Beamformer::new();
        let mut mono = [0i16; HOP];
        for f in 0..8 {
            let mut stereo = [0i16; NATIVE_STEREO_SAMPLES];
            for (i, pair) in stereo.chunks_exact_mut(2).enumerate() {
                let idx = f * HOP + i;
                let r = speech_noise(idx);
                let l_src = idx as isize - delay as isize;
                let l = if l_src < 0 {
                    0.0
                } else {
                    speech_noise(l_src as usize) * 0.85
                };
                pair[0] = l.clamp(-32_768.0, 32_767.0) as i16;
                pair[1] = r.clamp(-32_768.0, 32_767.0) as i16;
            }
            bf.process_i16(&stereo, &mut mono, true);
        }
        let tdoa = bf.tdoa_smooth();
        assert!(
            tdoa > 4.0 && tdoa < 30.0,
            "expected smoothed TDOA near {delay}, got {tdoa}"
        );
    }
}
