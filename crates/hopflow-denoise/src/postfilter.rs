//! Dual-mic 48 kHz STFT coherence-guided postfilter adapted from `mic-nr-core`.
//!
//! Uses a 1024-point FFT, 960-sample sqrt-Hann analysis/synthesis window, and 480-sample hop,
//! introducing a 480-sample (10 ms) overlap-add delay when enabled.

use std::f32::consts::PI;

use crate::audio_utils::{
    analyze_dual_mic_pcm16, clamp_to_i16, soft_limit_pcm16, NATIVE_HOP_SAMPLES,
    NATIVE_SAMPLE_RATE_HZ, NATIVE_STEREO_SAMPLES, PCM16_INV_SCALE, PCM16_SCALE,
};
use crate::enhancer::DenoiseError;
use crate::fft::{real_fft_forward, real_fft_inverse};

const HOP: usize = NATIVE_HOP_SAMPLES;
const WIN: usize = 960;
const FFT: usize = 1024;
const BINS: usize = FFT / 2 + 1;
const EPS: f32 = 1.0e-10;
const COH_ALPHA: f32 = 0.75;
const GAMMA_MIN: f32 = 0.30;
const GAMMA_MAX: f32 = 0.85;
const ALPHA_XI: f32 = 0.98;
const ALPHA_D_SPEECH: f32 = 0.99;
const ALPHA_D_NOISE: f32 = 0.85;
const SPEECH_PRIOR_Q: f32 = 0.3;
const GAIN_SMOOTH_PREV: f32 = 0.7;
const GAIN_SMOOTH_CUR: f32 = 0.3;
const SPEECH_HZ_LO: f32 = 300.0;
const SPEECH_HZ_HI: f32 = 3400.0;
const G_MIN_SPEECH: f32 = 0.7;
const G_MIN_OTHER: f32 = 0.4;

fn hz_to_bin(hz: f32) -> f32 {
    hz * FFT as f32 / NATIVE_SAMPLE_RATE_HZ as f32
}

/// Coherence-guided dual-microphone STFT postfilter at 48 kHz.
pub struct CoherencePostfilter {
    have_prev_hop: bool,
    was_enabled: bool,
    analysis_window: [f32; WIN],
    synthesis_window: [f32; WIN],
    prev_left: [f32; HOP],
    prev_right: [f32; HOP],
    prev_mono: [f32; HOP],
    ola_overlap: [f32; HOP],
    left_time: [f32; FFT],
    right_time: [f32; FFT],
    mono_time: [f32; FFT],
    left_re: [f32; BINS],
    left_im: [f32; BINS],
    right_re: [f32; BINS],
    right_im: [f32; BINS],
    mono_re: [f32; BINS],
    mono_im: [f32; BINS],
    phi_lr_re: [f32; BINS],
    phi_lr_im: [f32; BINS],
    phi_ll: [f32; BINS],
    phi_rr: [f32; BINS],
    power: [f32; BINS],
    lambda_single: [f32; BINS],
    lambda_coh: [f32; BINS],
    xi_prev: [f32; BINS],
    gain_prev: [f32; BINS],
    g_min: [f32; BINS],
}

impl Default for CoherencePostfilter {
    fn default() -> Self {
        let mut pf = Self {
            have_prev_hop: false,
            was_enabled: false,
            analysis_window: [0.0; WIN],
            synthesis_window: [0.0; WIN],
            prev_left: [0.0; HOP],
            prev_right: [0.0; HOP],
            prev_mono: [0.0; HOP],
            ola_overlap: [0.0; HOP],
            left_time: [0.0; FFT],
            right_time: [0.0; FFT],
            mono_time: [0.0; FFT],
            left_re: [0.0; BINS],
            left_im: [0.0; BINS],
            right_re: [0.0; BINS],
            right_im: [0.0; BINS],
            mono_re: [0.0; BINS],
            mono_im: [0.0; BINS],
            phi_lr_re: [0.0; BINS],
            phi_lr_im: [0.0; BINS],
            phi_ll: [0.0; BINS],
            phi_rr: [0.0; BINS],
            power: [0.0; BINS],
            lambda_single: [0.0; BINS],
            lambda_coh: [0.0; BINS],
            xi_prev: [0.0; BINS],
            gain_prev: [0.0; BINS],
            g_min: [0.0; BINS],
        };
        pf.build_tables();
        pf.reset();
        pf
    }
}

impl CoherencePostfilter {
    /// Creates a new [`CoherencePostfilter`] with precomputed sqrt-Hann tables.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears coherence, noise PSD, and overlap-add state while preserving tables.
    pub fn reset(&mut self) {
        self.have_prev_hop = false;
        self.was_enabled = false;
        self.prev_left = [0.0; HOP];
        self.prev_right = [0.0; HOP];
        self.prev_mono = [0.0; HOP];
        self.ola_overlap = [0.0; HOP];
        self.phi_lr_re = [0.0; BINS];
        self.phi_lr_im = [0.0; BINS];
        self.phi_ll = [0.0; BINS];
        self.phi_rr = [0.0; BINS];
        self.lambda_single = [0.0; BINS];
        self.lambda_coh = [0.0; BINS];
        self.gain_prev.fill(1.0);
        self.xi_prev.fill(1.0);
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
        let bin_lo = 1.max(hz_to_bin(SPEECH_HZ_LO) as i32) as usize;
        let bin_hi = (BINS - 1).min(hz_to_bin(SPEECH_HZ_HI) as i32 as usize);
        for (k, g) in self.g_min.iter_mut().enumerate() {
            *g = if (bin_lo..=bin_hi).contains(&k) {
                G_MIN_SPEECH
            } else {
                G_MIN_OTHER
            };
        }
    }

    fn process_frame_spectrum(&mut self, use_coherence: bool) {
        for (((l, r), m), &win) in self.left_time[..WIN]
            .iter_mut()
            .zip(self.right_time[..WIN].iter_mut())
            .zip(self.mono_time[..WIN].iter_mut())
            .zip(self.analysis_window.iter())
        {
            *l *= win;
            *r *= win;
            *m *= win;
        }
        self.left_time[WIN..FFT].fill(0.0);
        self.right_time[WIN..FFT].fill(0.0);
        self.mono_time[WIN..FFT].fill(0.0);

        real_fft_forward(&self.left_time, &mut self.left_re, &mut self.left_im, FFT);
        real_fft_forward(
            &self.right_time,
            &mut self.right_re,
            &mut self.right_im,
            FFT,
        );
        real_fft_forward(&self.mono_time, &mut self.mono_re, &mut self.mono_im, FFT);

        for k in 0..BINS {
            self.power[k] = self.mono_re[k] * self.mono_re[k] + self.mono_im[k] * self.mono_im[k];
        }

        if self.lambda_single[10] < EPS {
            for ((ls, lc), &p) in self
                .lambda_single
                .iter_mut()
                .zip(self.lambda_coh.iter_mut())
                .zip(self.power.iter())
            {
                let floor_p = p.max(EPS);
                *ls = floor_p;
                *lc = floor_p;
            }
        }

        let one_minus_alpha = 1.0 - COH_ALPHA;
        for k in 0..BINS {
            let l_re = self.left_re[k];
            let l_im = self.left_im[k];
            let r_re = self.right_re[k];
            let r_im = self.right_im[k];
            let p_ll = l_re * l_re + l_im * l_im;
            let p_rr = r_re * r_re + r_im * r_im;
            let cross_re = l_re * r_re + l_im * r_im;
            let cross_im = l_im * r_re - l_re * r_im;

            let mut p_coh = 0.0f32;
            if use_coherence {
                self.phi_lr_re[k] = COH_ALPHA * self.phi_lr_re[k] + one_minus_alpha * cross_re;
                self.phi_lr_im[k] = COH_ALPHA * self.phi_lr_im[k] + one_minus_alpha * cross_im;
                self.phi_ll[k] = COH_ALPHA * self.phi_ll[k] + one_minus_alpha * p_ll;
                self.phi_rr[k] = COH_ALPHA * self.phi_rr[k] + one_minus_alpha * p_rr;

                let mag_lr = (self.phi_lr_re[k] * self.phi_lr_re[k]
                    + self.phi_lr_im[k] * self.phi_lr_im[k])
                    .sqrt();
                let gamma = mag_lr / ((self.phi_ll[k] * self.phi_rr[k]).max(0.0) + EPS).sqrt();
                p_coh = ((gamma - GAMMA_MIN) / (GAMMA_MAX - GAMMA_MIN)).clamp(0.0, 1.0);
            }

            let lambda_s = self.lambda_single[k].max(EPS);
            let gamma_post = self.power[k] / lambda_s;
            let xi_inst = (gamma_post - 1.0).max(0.0);
            let xi_dd = ALPHA_XI * self.gain_prev[k] * self.gain_prev[k] * gamma_post
                + (1.0 - ALPHA_XI) * xi_inst;
            let xi_spp = xi_dd.max(1.0e-4);
            self.xi_prev[k] = xi_spp;

            let v = (xi_spp / (1.0 + xi_spp)) * gamma_post;
            let exp_term = v.min(20.0).exp();
            let p_single =
                (1.0 / (1.0 + SPEECH_PRIOR_Q * (1.0 + xi_spp) / exp_term.max(EPS))).clamp(0.0, 1.0);

            let p = 1.0 - (1.0 - p_coh) * (1.0 - p_single);
            let alpha_d = p * ALPHA_D_SPEECH + (1.0 - p) * ALPHA_D_NOISE;
            self.lambda_single[k] =
                alpha_d * self.lambda_single[k] + (1.0 - alpha_d) * self.power[k];
            self.lambda_single[k] = self.lambda_single[k].max(EPS);

            let alpha_coh = if use_coherence {
                p_coh * 0.98 + (1.0 - p_coh) * 0.80
            } else {
                alpha_d
            };
            self.lambda_coh[k] = alpha_coh * self.lambda_coh[k] + (1.0 - alpha_coh) * self.power[k];
            self.lambda_coh[k] = self.lambda_coh[k].max(EPS);

            let lambda_n = (p * self.lambda_single[k] + (1.0 - p) * self.lambda_coh[k]).max(EPS);
            let xi = (self.power[k] / lambda_n - 1.0).max(0.0);
            let mut g = xi / (1.0 + xi);
            let g_min = self.g_min[k];
            g = g.max(EPS).powf(p) * g_min.powf(1.0 - p);
            g = g.max(g_min);
            g = GAIN_SMOOTH_PREV * self.gain_prev[k] + GAIN_SMOOTH_CUR * g;
            g = g.clamp(g_min, 1.0);
            self.gain_prev[k] = g;

            self.mono_re[k] *= g;
            self.mono_im[k] *= g;
        }

        real_fft_inverse(&self.mono_re, &self.mono_im, &mut self.mono_time, FFT);
    }

    fn ola_write_pcm16_scale(&mut self, out_hop: &mut [f32; HOP]) {
        for (i, dst) in out_hop.iter_mut().enumerate() {
            let syn = self.mono_time[i] * self.synthesis_window[i];
            let out = self.ola_overlap[i] + syn;
            self.ola_overlap[i] = self.mono_time[i + HOP] * self.synthesis_window[i + HOP];
            *dst = soft_limit_pcm16(out);
        }
    }

    fn process_hop_pcm16_scale(
        &mut self,
        cur_left: &[f32; HOP],
        cur_right: &[f32; HOP],
        cur_mono: &[f32; HOP],
        out_hop: &mut [f32; HOP],
    ) {
        let (invalid, _) = analyze_dual_mic_pcm16(cur_left, cur_right);

        if !self.have_prev_hop {
            self.prev_left = *cur_left;
            self.prev_right = *cur_right;
            self.prev_mono = *cur_mono;
            self.have_prev_hop = true;
            out_hop.fill(0.0);
            return;
        }

        if invalid {
            self.mono_time[..HOP].copy_from_slice(&self.prev_mono);
            self.mono_time[HOP..WIN].copy_from_slice(cur_mono);
            for (dst, &win) in self.mono_time[..WIN]
                .iter_mut()
                .zip(self.analysis_window.iter())
            {
                *dst *= win;
            }
            self.mono_time[WIN..FFT].fill(0.0);
            real_fft_forward(&self.mono_time, &mut self.mono_re, &mut self.mono_im, FFT);
            real_fft_inverse(&self.mono_re, &self.mono_im, &mut self.mono_time, FFT);
            self.ola_write_pcm16_scale(out_hop);
            self.prev_left = *cur_left;
            self.prev_right = *cur_right;
            self.prev_mono = *cur_mono;
            return;
        }

        self.left_time[..HOP].copy_from_slice(&self.prev_left);
        self.left_time[HOP..WIN].copy_from_slice(cur_left);
        self.right_time[..HOP].copy_from_slice(&self.prev_right);
        self.right_time[HOP..WIN].copy_from_slice(cur_right);
        self.mono_time[..HOP].copy_from_slice(&self.prev_mono);
        self.mono_time[HOP..WIN].copy_from_slice(cur_mono);

        self.process_frame_spectrum(true);
        self.ola_write_pcm16_scale(out_hop);

        self.prev_left = *cur_left;
        self.prev_right = *cur_right;
        self.prev_mono = *cur_mono;
    }

    /// Processes one 480-sample `i16` mono hop guided by 960-sample interleaved `i16` stereo.
    pub fn process_i16(&mut self, stereo: &[i16], mono: &mut [i16], enabled: bool) {
        assert_eq!(stereo.len(), NATIVE_STEREO_SAMPLES);
        assert_eq!(mono.len(), HOP);

        if !enabled {
            if self.was_enabled {
                self.reset();
            }
            self.was_enabled = false;
            return;
        }
        self.was_enabled = true;

        let mut cur_left = [0.0f32; HOP];
        let mut cur_right = [0.0f32; HOP];
        let mut cur_mono = [0.0f32; HOP];
        for (((l, r), m), (pair, &mono_sample)) in cur_left
            .iter_mut()
            .zip(cur_right.iter_mut())
            .zip(cur_mono.iter_mut())
            .zip(stereo.chunks_exact(2).zip(mono.iter()))
        {
            *l = f32::from(pair[0]);
            *r = f32::from(pair[1]);
            *m = f32::from(mono_sample);
        }

        let mut out_hop = [0.0f32; HOP];
        self.process_hop_pcm16_scale(&cur_left, &cur_right, &cur_mono, &mut out_hop);

        for (dst, &src) in mono.iter_mut().zip(out_hop.iter()) {
            *dst = clamp_to_i16(f64::from(src));
        }
    }

    /// Processes one 480-sample normalized `f32` mono hop guided by 960-sample interleaved stereo.
    pub fn process_f32(
        &mut self,
        stereo: &[f32],
        mono: &mut [f32],
        enabled: bool,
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

        if !enabled {
            if self.was_enabled {
                self.reset();
            }
            self.was_enabled = false;
            return Ok(());
        }
        self.was_enabled = true;

        let mut cur_left = [0.0f32; HOP];
        let mut cur_right = [0.0f32; HOP];
        let mut cur_mono = [0.0f32; HOP];
        for (((l, r), m), (pair, &mono_sample)) in cur_left
            .iter_mut()
            .zip(cur_right.iter_mut())
            .zip(cur_mono.iter_mut())
            .zip(stereo.chunks_exact(2).zip(mono.iter()))
        {
            *l = pair[0] * PCM16_SCALE;
            *r = pair[1] * PCM16_SCALE;
            *m = mono_sample * PCM16_SCALE;
        }

        let mut out_hop = [0.0f32; HOP];
        self.process_hop_pcm16_scale(&cur_left, &cur_right, &cur_mono, &mut out_hop);

        for (dst, &src) in mono.iter_mut().zip(out_hop.iter()) {
            *dst = src * PCM16_INV_SCALE;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone_stereo(frame: usize, amp: f32) -> [i16; NATIVE_STEREO_SAMPLES] {
        let mut s = [0i16; NATIVE_STEREO_SAMPLES];
        for (i, pair) in s.chunks_exact_mut(2).enumerate() {
            let t = (frame * HOP + i) as f32 / NATIVE_SAMPLE_RATE_HZ as f32;
            let l = (2.0 * PI * 1000.0 * t).sin() * amp;
            let r = (2.0 * PI * 1000.0 * t).sin() * amp * 0.9;
            pair[0] = l as i16;
            pair[1] = r as i16;
        }
        s
    }

    #[test]
    fn disabled_leaves_mono_unchanged() {
        let mut pf = CoherencePostfilter::new();
        let stereo = tone_stereo(0, 5000.0);
        let mut mono = [123i16; HOP];
        pf.process_i16(&stereo, &mut mono, false);
        assert_eq!(mono[0], 123);
        assert_eq!(mono[HOP - 1], 123);
    }

    #[test]
    fn enabled_first_frame_is_zero_delay() {
        let mut pf = CoherencePostfilter::new();
        let stereo = tone_stereo(0, 8000.0);
        let mut mono = [1000i16; HOP];
        pf.process_i16(&stereo, &mut mono, true);
        assert!(mono.iter().all(|&x| x == 0));
    }

    #[test]
    fn enabled_later_frames_produce_output() {
        let mut pf = CoherencePostfilter::new();
        let mut mono = [0i16; HOP];
        for f in 0..3 {
            let stereo = tone_stereo(f, 10_000.0);
            for (dst, pair) in mono.iter_mut().zip(stereo.chunks_exact(2)) {
                *dst = ((i32::from(pair[0]) + i32::from(pair[1])) / 2) as i16;
            }
            pf.process_i16(&stereo, &mut mono, true);
        }
        let energy: i64 = mono.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
        assert!(energy > 1_000_000, "energy={energy}");
    }

    #[test]
    fn disable_after_enable_resets_and_passthrough() {
        let mut pf = CoherencePostfilter::new();
        let stereo = tone_stereo(0, 8000.0);
        let mut mono = [500i16; HOP];
        pf.process_i16(&stereo, &mut mono, true);
        mono.fill(500);
        pf.process_i16(&stereo, &mut mono, false);
        assert_eq!(mono[0], 500);
    }
}
