//! Coherence-guided postfilter (ported from C++ `coherence_postfilter.cpp`).
//!
//! STFT: N=1024, hop=480, 960-pt sqrt-Hann + zero-pad.
//! When disabled: leaves mono unchanged. When enabled: one-hop OLA delay.

use crate::audio_utils::{clamp_to_int16, rms_from_sum, soft_limit, FRAME_SAMPLES};
use crate::fft::{real_fft_forward, real_fft_inverse};

const HOP: usize = 480;
const WIN: usize = 960;
const FFT: usize = 1024;
const BINS: usize = FFT / 2 + 1;
const SAMPLE_RATE: i32 = 48_000;
const PI: f32 = 3.141_592_653_589_793_238_46;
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
    hz * FFT as f32 / SAMPLE_RATE as f32
}

pub struct CoherencePostfilter {
    tables_ready: bool,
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
            tables_ready: false,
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
    pub fn new() -> Self {
        Self::default()
    }

    fn build_tables(&mut self) {
        for i in 0..WIN {
            let hann = 0.5 - 0.5 * (2.0 * PI * i as f32 / WIN as f32).cos();
            let w = hann.max(0.0).sqrt();
            self.analysis_window[i] = w;
            self.synthesis_window[i] = w;
        }
        let bin_lo = 1.max(hz_to_bin(SPEECH_HZ_LO) as i32) as usize;
        let bin_hi = (BINS - 1).min(hz_to_bin(SPEECH_HZ_HI) as i32 as usize);
        for k in 0..BINS {
            self.g_min[k] = if k >= bin_lo && k <= bin_hi {
                G_MIN_SPEECH
            } else {
                G_MIN_OTHER
            };
        }
        self.tables_ready = true;
    }

    fn reset(&mut self) {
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
        for k in 0..BINS {
            self.gain_prev[k] = 1.0;
            self.xi_prev[k] = 1.0;
        }
    }

    fn detect_invalid_two_mic(stereo: &[i16]) -> bool {
        let mut left_energy = 0.0f64;
        let mut right_energy = 0.0f64;
        let mut cross_energy = 0.0f64;
        let mut exact_same = true;
        for i in 0..FRAME_SAMPLES {
            let left = stereo[i * 2] as f64;
            let right = stereo[i * 2 + 1] as f64;
            left_energy += left * left;
            right_energy += right * right;
            cross_energy += left * right;
            exact_same = exact_same && stereo[i * 2] == stereo[i * 2 + 1];
        }
        let left_rms = rms_from_sum(left_energy, FRAME_SAMPLES);
        let right_rms = rms_from_sum(right_energy, FRAME_SAMPLES);
        let denominator = (left_energy * right_energy).sqrt();
        let correlation = if denominator > 1.0 {
            cross_energy / denominator
        } else {
            1.0
        };
        let max_rms = left_rms.max(right_rms);
        let same_energy = (left_rms - right_rms).abs() <= 1.0f64.max(max_rms * 0.01);
        exact_same || (correlation > 0.999 && same_energy) || max_rms < 1.0
    }

    fn process_frame_spectrum(&mut self, use_coherence: bool) {
        for i in 0..WIN {
            self.left_time[i] *= self.analysis_window[i];
            self.right_time[i] *= self.analysis_window[i];
            self.mono_time[i] *= self.analysis_window[i];
        }
        for i in WIN..FFT {
            self.left_time[i] = 0.0;
            self.right_time[i] = 0.0;
            self.mono_time[i] = 0.0;
        }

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
            for k in 0..BINS {
                self.lambda_single[k] = self.power[k].max(EPS);
                self.lambda_coh[k] = self.power[k].max(EPS);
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

    fn ola_write_mono(&mut self, mono: &mut [i16]) {
        for i in 0..HOP {
            let syn = self.mono_time[i] * self.synthesis_window[i];
            let out = self.ola_overlap[i] + syn;
            self.ola_overlap[i] = self.mono_time[i + HOP] * self.synthesis_window[i + HOP];
            mono[i] = clamp_to_int16(soft_limit(out) as f64);
        }
    }

    /// Process one frame. Needs stereo (coherence) and BF mono in/out.
    pub fn process(&mut self, stereo: &[i16], mono: &mut [i16], enabled: bool) {
        assert_eq!(stereo.len(), HOP * 2);
        assert_eq!(mono.len(), HOP);

        if !self.tables_ready {
            self.build_tables();
        }

        if !enabled {
            if self.was_enabled {
                self.reset();
            }
            self.was_enabled = false;
            return;
        }
        self.was_enabled = true;

        let invalid = Self::detect_invalid_two_mic(stereo);
        let mut cur_left = [0.0f32; HOP];
        let mut cur_right = [0.0f32; HOP];
        let mut cur_mono = [0.0f32; HOP];
        for i in 0..HOP {
            cur_left[i] = stereo[i * 2] as f32;
            cur_right[i] = stereo[i * 2 + 1] as f32;
            cur_mono[i] = mono[i] as f32;
        }

        if !self.have_prev_hop {
            self.prev_left = cur_left;
            self.prev_right = cur_right;
            self.prev_mono = cur_mono;
            self.have_prev_hop = true;
            mono.fill(0);
            return;
        }

        if invalid {
            for i in 0..HOP {
                self.mono_time[i] = self.prev_mono[i];
                self.mono_time[i + HOP] = cur_mono[i];
            }
            for i in 0..WIN {
                self.mono_time[i] *= self.analysis_window[i];
            }
            for i in WIN..FFT {
                self.mono_time[i] = 0.0;
            }
            real_fft_forward(&self.mono_time, &mut self.mono_re, &mut self.mono_im, FFT);
            real_fft_inverse(&self.mono_re, &self.mono_im, &mut self.mono_time, FFT);
            self.ola_write_mono(mono);
            self.prev_left = cur_left;
            self.prev_right = cur_right;
            self.prev_mono = cur_mono;
            return;
        }

        for i in 0..HOP {
            self.left_time[i] = self.prev_left[i];
            self.left_time[i + HOP] = cur_left[i];
            self.right_time[i] = self.prev_right[i];
            self.right_time[i + HOP] = cur_right[i];
            self.mono_time[i] = self.prev_mono[i];
            self.mono_time[i + HOP] = cur_mono[i];
        }

        self.process_frame_spectrum(true);
        self.ola_write_mono(mono);

        self.prev_left = cur_left;
        self.prev_right = cur_right;
        self.prev_mono = cur_mono;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_utils::STEREO_SAMPLES;

    fn tone_stereo(frame: usize, amp: f32) -> [i16; STEREO_SAMPLES] {
        let mut s = [0i16; STEREO_SAMPLES];
        for i in 0..HOP {
            let t = (frame * HOP + i) as f32 / SAMPLE_RATE as f32;
            // Slight L/R mismatch so dual-mic is considered valid.
            let l = (2.0 * PI * 1000.0 * t).sin() * amp;
            let r = (2.0 * PI * 1000.0 * t).sin() * amp * 0.9;
            s[i * 2] = l as i16;
            s[i * 2 + 1] = r as i16;
        }
        s
    }

    #[test]
    fn disabled_leaves_mono_unchanged() {
        let mut pf = CoherencePostfilter::new();
        let stereo = tone_stereo(0, 5000.0);
        let mut mono = [123i16; FRAME_SAMPLES];
        pf.process(&stereo, &mut mono, false);
        assert_eq!(mono[0], 123);
        assert_eq!(mono[FRAME_SAMPLES - 1], 123);
    }

    #[test]
    fn enabled_first_frame_is_zero_delay() {
        let mut pf = CoherencePostfilter::new();
        let stereo = tone_stereo(0, 8000.0);
        let mut mono = [1000i16; FRAME_SAMPLES];
        pf.process(&stereo, &mut mono, true);
        assert!(mono.iter().all(|&x| x == 0));
    }

    #[test]
    fn enabled_second_frame_produces_output() {
        let mut pf = CoherencePostfilter::new();
        let mut mono = [0i16; FRAME_SAMPLES];
        for f in 0..3 {
            let stereo = tone_stereo(f, 10000.0);
            for i in 0..HOP {
                mono[i] = ((stereo[i * 2] as i32 + stereo[i * 2 + 1] as i32) / 2) as i16;
            }
            pf.process(&stereo, &mut mono, true);
        }
        // After startup delay, should have non-trivial energy.
        let energy: i64 = mono.iter().map(|&x| (x as i64) * (x as i64)).sum();
        assert!(energy > 1_000_000, "energy={energy}");
    }

    #[test]
    fn disable_after_enable_resets_and_passthrough() {
        let mut pf = CoherencePostfilter::new();
        let stereo = tone_stereo(0, 8000.0);
        let mut mono = [500i16; FRAME_SAMPLES];
        pf.process(&stereo, &mut mono, true);
        mono.fill(500);
        pf.process(&stereo, &mut mono, false);
        assert_eq!(mono[0], 500);
    }
}
