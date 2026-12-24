//! Pure-Rust radix-2 real FFT supporting sizes up to [`MAX_FFT`].
//!
//! Forward transform maps `time[0..n]` to `re[0..=n/2]` and `im[0..=n/2]` (DC through Nyquist).
//! Inverse transform reconstructs conjugate-symmetric bins into `time[0..n]` scaled by `1 / n`.

use std::f32::consts::PI;

/// Maximum supported FFT length (samples).
pub const MAX_FFT: usize = 1024;

fn bit_reverse_permute(re: &mut [f32], im: &mut [f32], n: usize) {
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
}

fn complex_fft(re: &mut [f32], im: &mut [f32], n: usize, inverse: bool) {
    bit_reverse_permute(re, im, n);
    let mut len = 2usize;
    while len <= n {
        let ang = if inverse { 2.0 } else { -2.0 } * PI / len as f32;
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut i = 0usize;
        while i < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            let half = len >> 1;
            for j in 0..half {
                let u = i + j;
                let v = u + half;
                let tr = wr * re[v] - wi * im[v];
                let ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
                let next_wr = wr * wlen_re - wi * wlen_im;
                wi = wr * wlen_im + wi * wlen_re;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Computes an in-stack radix-2 forward real FFT of length `n`.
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

    let mut cre = [0.0f32; MAX_FFT];
    let mut cim = [0.0f32; MAX_FFT];
    cre[..n].copy_from_slice(&time[..n]);
    complex_fft(&mut cre[..n], &mut cim[..n], n, false);
    re[..=bins].copy_from_slice(&cre[..=bins]);
    im[..=bins].copy_from_slice(&cim[..=bins]);
}

/// Computes an in-stack radix-2 inverse real FFT of length `n`, scaled by `1 / n`.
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

    let mut cre = [0.0f32; MAX_FFT];
    let mut cim = [0.0f32; MAX_FFT];
    cre[0] = re[0];
    cim[0] = 0.0;
    cre[bins] = re[bins];
    cim[bins] = 0.0;
    for k in 1..bins {
        cre[k] = re[k];
        cim[k] = im[k];
        cre[n - k] = re[k];
        cim[n - k] = -im[k];
    }
    complex_fft(&mut cre[..n], &mut cim[..n], n, true);
    let scale = 1.0 / n as f32;
    for (dst, &src) in time[..n].iter_mut().zip(&cre[..n]) {
        *dst = src * scale;
    }
}

#[cfg(test)]
mod tests {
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
