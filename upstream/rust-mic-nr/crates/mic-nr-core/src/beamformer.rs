//! Two-mic beamformer: GCC-PHAT TDOA + delay-and-sum (ported from C++ `beamformer.cpp`).

use crate::audio_utils::{clamp_to_int16, rms_from_sum, stereo_to_mono_average, FRAME_SAMPLES};
use crate::fft::{real_fft_forward, real_fft_inverse};

const HOP: usize = 480;
const WIN: usize = 960;
const FFT: usize = 1024;
const BINS: usize = FFT / 2 + 1;
const SAMPLE_RATE: i32 = 48_000;
const TAU_SEARCH_MIN: i32 = 0;
const TAU_SEARCH_MAX: i32 = 47;
const TDOA_SMOOTH: f32 = 0.2;
const GCC_PEAK_MIN: f32 = 0.05;
const EPS: f32 = 1.0e-12;
const SPEECH_HZ_LO: f32 = 300.0;
const SPEECH_HZ_HI: f32 = 3400.0;
const SPEECH_ENERGY_GATE: f32 = 5.0e9;
const PI: f32 = 3.141_592_653_589_793_238_46;

pub struct Beamformer {
    have_prev: bool,
    window_ready: bool,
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
            window_ready: false,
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
    pub fn new() -> Self {
        Self::default()
    }

    fn build_analysis_window(&mut self) {
        for i in 0..WIN {
            self.analysis_window[i] = 0.5 - 0.5 * (2.0 * PI * i as f32 / WIN as f32).cos();
        }
        self.window_ready = true;
    }

    pub fn process(&mut self, stereo: &[i16], mono: &mut [i16], enable_beamforming: bool) {
        assert_eq!(stereo.len(), HOP * 2);
        assert_eq!(mono.len(), HOP);

        if !enable_beamforming {
            self.have_prev = false;
            self.tdoa_smooth = 0.0;
            self.right_polarity = 1.0;
            stereo_to_mono_average(stereo, mono);
            return;
        }

        let (invalid, polarity) = Self::detect_invalid_two_mic(stereo);
        self.right_polarity = polarity;

        let mut cur_left = [0.0f32; HOP];
        let mut cur_right = [0.0f32; HOP];
        for i in 0..HOP {
            cur_left[i] = stereo[i * 2] as f32;
            cur_right[i] = stereo[i * 2 + 1] as f32 * self.right_polarity;
        }

        if !self.have_prev || invalid {
            self.prev_left = cur_left;
            self.prev_right = cur_right;
            self.have_prev = true;
            if invalid {
                self.tdoa_smooth = 0.0;
            }
            stereo_to_mono_average(stereo, mono);
            return;
        }

        for i in 0..HOP {
            self.left_time[i] = self.prev_left[i];
            self.left_time[i + HOP] = cur_left[i];
            self.right_time[i] = self.prev_right[i];
            self.right_time[i + HOP] = cur_right[i];
        }
        for i in WIN..FFT {
            self.left_time[i] = 0.0;
            self.right_time[i] = 0.0;
        }

        let (tdoa_inst, speech_band_energy) = self.estimate_tdoa_gcc_phat();
        if tdoa_inst.is_finite() && speech_band_energy >= SPEECH_ENERGY_GATE {
            self.tdoa_smooth = (1.0 - TDOA_SMOOTH) * self.tdoa_smooth + TDOA_SMOOTH * tdoa_inst;
            self.tdoa_smooth = self
                .tdoa_smooth
                .clamp(TAU_SEARCH_MIN as f32, TAU_SEARCH_MAX as f32);
        }
        self.delay_and_sum(stereo, mono, self.tdoa_smooth, self.right_polarity);

        self.prev_left = cur_left;
        self.prev_right = cur_right;
    }

    fn detect_invalid_two_mic(stereo: &[i16]) -> (bool, f32) {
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
        let invalid_two_mic = exact_same || (correlation > 0.999 && same_energy) || max_rms < 1.0;

        let polarity = if correlation < -0.95 { -1.0 } else { 1.0 };
        (invalid_two_mic, polarity)
    }

    fn estimate_tdoa_gcc_phat(&mut self) -> (f32, f32) {
        if !self.window_ready {
            self.build_analysis_window();
        }
        for i in 0..WIN {
            self.left_time[i] *= self.analysis_window[i];
            self.right_time[i] *= self.analysis_window[i];
        }

        real_fft_forward(&self.left_time, &mut self.left_re, &mut self.left_im, FFT);
        real_fft_forward(
            &self.right_time,
            &mut self.right_re,
            &mut self.right_im,
            FFT,
        );

        let bin_hz = SAMPLE_RATE as f32 / FFT as f32;
        let bin_lo = 1.max((SPEECH_HZ_LO / bin_hz).floor() as i32) as usize;
        let bin_hi = (BINS - 1).min((SPEECH_HZ_HI / bin_hz).ceil() as usize);

        let mut band_energy = 0.0f32;
        for k in 0..BINS {
            if k < bin_lo || k > bin_hi {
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
        let mut best_lag = 0i32;
        let mut lag_count = 0i32;
        for lag in TAU_SEARCH_MIN..=TAU_SEARCH_MAX {
            let idx = if lag >= 0 {
                lag as usize
            } else {
                (FFT as i32 + lag) as usize
            };
            let v = self.xcorr[idx];
            abs_sum += v.abs();
            lag_count += 1;
            if v > best_val {
                best_val = v;
                best_lag = lag;
            }
        }

        let mean_abs = abs_sum / lag_count.max(1) as f32;
        if !(best_val > mean_abs * 1.5) || !(best_val > GCC_PEAK_MIN) {
            return (f32::NAN, band_energy);
        }

        let idx0 = if best_lag >= 0 {
            best_lag as usize
        } else {
            (FFT as i32 + best_lag) as usize
        };
        let idx_m = (idx0 + FFT - 1) % FFT;
        let idx_p = (idx0 + 1) % FFT;
        let ym = self.xcorr[idx_m];
        let y0 = self.xcorr[idx0];
        let yp = self.xcorr[idx_p];
        let mut frac = 0.0f32;
        let denom_parab = 2.0 * (2.0 * y0 - yp - ym);
        if denom_parab.abs() > EPS {
            frac = ((ym - yp) / denom_parab).clamp(-0.5, 0.5);
        }
        (best_lag as f32 + frac, band_energy)
    }

    fn delay_and_sum(&self, stereo: &[i16], mono: &mut [i16], tdoa: f32, polarity: f32) {
        let mut left_buf = [0.0f32; WIN];
        let mut right_buf = [0.0f32; WIN];
        for i in 0..HOP {
            left_buf[i] = self.prev_left[i];
            right_buf[i] = self.prev_right[i];
            left_buf[i + HOP] = stereo[i * 2] as f32;
            right_buf[i + HOP] = stereo[i * 2 + 1] as f32 * polarity;
        }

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

        for i in 0..FRAME_SAMPLES {
            let base = (HOP + i) as f32;
            let left = sample_at(&left_buf, base - delay_left);
            let right = sample_at(&right_buf, base - delay_right);
            mono[i] = clamp_to_int16(((left + right) * 0.5) as f64);
        }
    }

    /// Exposed for tests: current smoothed TDOA estimate.
    #[cfg(test)]
    pub fn tdoa_smooth(&self) -> f32 {
        self.tdoa_smooth
    }

    /// Test helper: run GCC-PHAT on two hops of mono float PCM.
    #[cfg(test)]
    fn estimate_tdoa_from_hops_for_test(
        &mut self,
        prev_left: &[f32; HOP],
        prev_right: &[f32; HOP],
        cur_left: &[f32; HOP],
        cur_right: &[f32; HOP],
    ) -> (f32, f32) {
        for i in 0..HOP {
            self.left_time[i] = prev_left[i];
            self.left_time[i + HOP] = cur_left[i];
            self.right_time[i] = prev_right[i];
            self.right_time[i + HOP] = cur_right[i];
        }
        for i in WIN..FFT {
            self.left_time[i] = 0.0;
            self.right_time[i] = 0.0;
        }
        self.estimate_tdoa_gcc_phat()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_utils::STEREO_SAMPLES;

    /// Deterministic broadband-ish excitation in the speech band (better GCC lag than pure tones).
    fn speech_noise(i: usize) -> f32 {
        let mut x = 0.0f32;
        // Sum of many inharmonic partials ≈ colored noise in 300–3400 Hz.
        for h in 3..35 {
            let f = 100.0 * h as f32;
            if f < SPEECH_HZ_LO || f > SPEECH_HZ_HI {
                continue;
            }
            let phase = (i as f32 * 12.9898 + h as f32 * 78.233).sin() * 43758.5453;
            let amp = 900.0 + (phase.fract() * 400.0);
            let t = i as f32 / SAMPLE_RATE as f32;
            x += (2.0 * PI * f * t + phase.fract() * PI).sin() * amp;
        }
        x
    }

    #[test]
    fn disabled_bf_averages() {
        let mut bf = Beamformer::new();
        let mut stereo = [0i16; STEREO_SAMPLES];
        for i in 0..HOP {
            stereo[i * 2] = 100;
            stereo[i * 2 + 1] = 200;
        }
        let mut mono = [0i16; FRAME_SAMPLES];
        bf.process(&stereo, &mut mono, false);
        assert_eq!(mono[0], 150);
        assert_eq!(mono[HOP - 1], 150);
    }

    #[test]
    fn identical_channels_treated_invalid_and_average() {
        let mut bf = Beamformer::new();
        let mut stereo = [0i16; STEREO_SAMPLES];
        for i in 0..HOP {
            stereo[i * 2] = 1000;
            stereo[i * 2 + 1] = 1000;
        }
        let mut mono = [0i16; FRAME_SAMPLES];
        bf.process(&stereo, &mut mono, true);
        assert_eq!(mono[0], 1000);
        // Second frame still invalid → average
        bf.process(&stereo, &mut mono, true);
        assert_eq!(mono[0], 1000);
        assert_eq!(bf.tdoa_smooth(), 0.0);
    }

    #[test]
    fn first_frame_always_averages_when_enabled() {
        let mut bf = Beamformer::new();
        let mut stereo = [0i16; STEREO_SAMPLES];
        for i in 0..HOP {
            stereo[i * 2] = 100;
            stereo[i * 2 + 1] = 300;
        }
        let mut mono = [0i16; FRAME_SAMPLES];
        bf.process(&stereo, &mut mono, true);
        assert_eq!(mono[0], 200);
    }

    #[test]
    fn gcc_phat_estimates_positive_lag_when_left_delayed() {
        // C++ convention: peak lag ≈ -tau when right[n]≈left[n-tau].
        // Search window is 0..47 (right leads / left delayed) → delay LEFT.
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
        // Left delayed vs right → positive GCC lag in look sector.
        // Slight level mismatch avoids invalid-two-mic (corr>0.999 && same energy).
        let delay = 12usize;
        let mut bf = Beamformer::new();
        let mut mono = [0i16; FRAME_SAMPLES];
        for f in 0..8 {
            let mut stereo = [0i16; STEREO_SAMPLES];
            for i in 0..HOP {
                let idx = f * HOP + i;
                let r = speech_noise(idx);
                let l_src = idx as isize - delay as isize;
                let l = if l_src < 0 {
                    0.0
                } else {
                    speech_noise(l_src as usize) * 0.85
                };
                stereo[i * 2] = l.clamp(-32768.0, 32767.0) as i16;
                stereo[i * 2 + 1] = r.clamp(-32768.0, 32767.0) as i16;
            }
            bf.process(&stereo, &mut mono, true);
        }
        let tdoa = bf.tdoa_smooth();
        assert!(
            tdoa > 4.0 && tdoa < 30.0,
            "expected smoothed TDOA near {delay}, got {tdoa}"
        );
    }
}
