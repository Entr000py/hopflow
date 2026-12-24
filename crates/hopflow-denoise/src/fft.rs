//! Real FFT backed by `realfft` supporting power-of-two lengths up to [`MAX_FFT`].
//!
//! Forward transform maps `time[0..n]` to `re[0..=n/2]` and `im[0..=n/2]` (DC through Nyquist).
//! Inverse transform reconstructs conjugate-symmetric bins into `time[0..n]` scaled by `1 / n`.

use std::sync::{Arc, OnceLock};

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

/// Maximum supported FFT length (samples).
pub const MAX_FFT: usize = 1024;
const MAX_BINS: usize = MAX_FFT / 2 + 1;

struct FftPlans {
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
}

fn plans_1024() -> &'static FftPlans {
    static PLANS: OnceLock<FftPlans> = OnceLock::new();
    PLANS.get_or_init(|| {
        let mut planner = RealFftPlanner::<f32>::new();
        FftPlans {
            r2c: planner.plan_fft_forward(MAX_FFT),
            c2r: planner.plan_fft_inverse(MAX_FFT),
        }
    })
}

fn run_forward(
    r2c: &dyn RealToComplex<f32>,
    time: &[f32],
    re: &mut [f32],
    im: &mut [f32],
    n: usize,
) {
    let bins = n / 2;
    let mut in_buf = [0.0f32; MAX_FFT];
    let mut spectrum = [Complex32::new(0.0, 0.0); MAX_BINS];
    let mut scratch = [Complex32::new(0.0, 0.0); MAX_FFT];
    in_buf[..n].copy_from_slice(&time[..n]);

    let scratch_len = r2c.get_scratch_len();
    assert!(
        scratch_len <= scratch.len(),
        "realfft forward scratch {scratch_len} exceeded MAX_FFT"
    );
    r2c.process_with_scratch(
        &mut in_buf[..n],
        &mut spectrum[..=bins],
        &mut scratch[..scratch_len],
    )
    .expect("realfft forward failed for validated slice lengths");

    for k in 0..=bins {
        re[k] = spectrum[k].re;
        im[k] = spectrum[k].im;
    }
}

fn run_inverse(c2r: &dyn ComplexToReal<f32>, re: &[f32], im: &[f32], time: &mut [f32], n: usize) {
    let bins = n / 2;
    let mut spectrum = [Complex32::new(0.0, 0.0); MAX_BINS];
    let mut out_buf = [0.0f32; MAX_FFT];
    let mut scratch = [Complex32::new(0.0, 0.0); MAX_FFT];

    spectrum[0] = Complex32::new(re[0], 0.0);
    for k in 1..bins {
        spectrum[k] = Complex32::new(re[k], im[k]);
    }
    spectrum[bins] = Complex32::new(re[bins], 0.0);

    let scratch_len = c2r.get_scratch_len();
    assert!(
        scratch_len <= scratch.len(),
        "realfft inverse scratch {scratch_len} exceeded MAX_FFT"
    );
    c2r.process_with_scratch(
        &mut spectrum[..=bins],
        &mut out_buf[..n],
        &mut scratch[..scratch_len],
    )
    .expect("realfft inverse failed for validated slice lengths");

    let scale = 1.0 / n as f32;
    for (dst, &src) in time[..n].iter_mut().zip(&out_buf[..n]) {
        *dst = src * scale;
    }
}

/// Computes a forward real FFT of length `n` with stack buffers and a cached plan for [`MAX_FFT`].
///
/// `re` and `im` must have length at least `n / 2 + 1`.
pub fn real_fft_forward(time: &[f32], re: &mut [f32], im: &mut [f32], n: usize) {
    if n == 0 || n > MAX_FFT || !n.is_power_of_two() {
        return;
    }
    let bins = n / 2;
    if time.len() < n || re.len() < bins + 1 || im.len() < bins + 1 {
        return;
    }
    if n == 1 {
        re[0] = time[0];
        im[0] = 0.0;
        return;
    }
    if n == MAX_FFT {
        run_forward(plans_1024().r2c.as_ref(), time, re, im, n);
        return;
    }
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(n);
    run_forward(r2c.as_ref(), time, re, im, n);
}

/// Computes an inverse real FFT of length `n`, scaled by `1 / n`, with stack buffers and a cached plan for [`MAX_FFT`].
///
/// `re` and `im` must have length at least `n / 2 + 1`.
pub fn real_fft_inverse(re: &[f32], im: &[f32], time: &mut [f32], n: usize) {
    if n == 0 || n > MAX_FFT || !n.is_power_of_two() {
        return;
    }
    let bins = n / 2;
    if time.len() < n || re.len() < bins + 1 || im.len() < bins + 1 {
        return;
    }
    if n == 1 {
        time[0] = re[0];
        return;
    }
    if n == MAX_FFT {
        run_inverse(plans_1024().c2r.as_ref(), re, im, time, n);
        return;
    }
    let mut planner = RealFftPlanner::<f32>::new();
    let c2r = planner.plan_fft_inverse(n);
    run_inverse(c2r.as_ref(), re, im, time, n);
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;

    #[test]
    fn forward_inverse_roundtrip_impulse() {
        const N: usize = 32;
        let mut time = [0.0f32; N];
        time[0] = 1.0;
        let mut re = [0.0f32; N / 2 + 1];
        let mut im = [0.0f32; N / 2 + 1];
        real_fft_forward(&time, &mut re, &mut im, N);
        assert!((re[0] - 1.0).abs() < 1e-5);
        let mut out = [0.0f32; N];
        real_fft_inverse(&re, &im, &mut out, N);
        for (i, &sample) in out.iter().enumerate() {
            let expected = if i == 0 { 1.0 } else { 0.0 };
            assert!(
                (sample - expected).abs() < 1e-5,
                "bin {i}: got {sample} expected {expected}"
            );
        }
    }

    #[test]
    fn forward_cosine_peak() {
        const N: usize = 64;
        let mut time = [0.0f32; N];
        for (i, sample) in time.iter_mut().enumerate() {
            *sample = (2.0 * PI * i as f32 / N as f32).cos();
        }
        let mut re = [0.0f32; N / 2 + 1];
        let mut im = [0.0f32; N / 2 + 1];
        real_fft_forward(&time, &mut re, &mut im, N);
        let mag1 = (re[1] * re[1] + im[1] * im[1]).sqrt();
        let mag2 = (re[2] * re[2] + im[2] * im[2]).sqrt();
        assert!(mag1 > mag2 * 5.0);
        assert!((mag1 - N as f32 / 2.0).abs() < 1.0);
    }
}
