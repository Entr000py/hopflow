//! Radix-2 real FFT, ported from C++ `real_fft.cpp`.
//!
//! Forward: time[0..N) -> re/im[0..=N/2] (Nyquist included).
//! Inverse: re/im[0..=N/2] (conjugate-symmetric implied) -> time[0..N), scaled by 1/N.

const PI: f32 = 3.141_592_653_589_793_238_46;
const MAX_FFT: usize = 1024;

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

/// Forward real FFT. `re`/`im` must have length `n/2 + 1`.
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
    for k in 0..=bins {
        re[k] = cre[k];
        im[k] = cim[k];
    }
}

/// Inverse real FFT. Output scaled by `1/n`.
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
    for i in 0..n {
        time[i] = cre[i] * scale;
    }
}

pub fn placeholder_fft_size() -> usize {
    MAX_FFT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_size_matches_pipeline() {
        assert_eq!(placeholder_fft_size(), 1024);
    }

    #[test]
    fn forward_inverse_roundtrip_impulse() {
        const N: usize = 32;
        let mut time = [0.0f32; N];
        time[0] = 1.0;
        let mut re = [0.0f32; N / 2 + 1];
        let mut im = [0.0f32; N / 2 + 1];
        real_fft_forward(&time, &mut re, &mut im, N);
        // DC of unit impulse is 1 for all bins in unnormalized DFT of [1,0,...]
        assert!((re[0] - 1.0).abs() < 1e-5);
        let mut out = [0.0f32; N];
        real_fft_inverse(&re, &im, &mut out, N);
        for i in 0..N {
            let expected = if i == 0 { 1.0 } else { 0.0 };
            assert!(
                (out[i] - expected).abs() < 1e-5,
                "bin {i}: got {} expected {expected}",
                out[i]
            );
        }
    }

    #[test]
    fn forward_cosine_peak() {
        const N: usize = 64;
        let mut time = [0.0f32; N];
        // One cycle of cosine over N samples → energy at bin 1.
        for i in 0..N {
            time[i] = (2.0 * PI * i as f32 / N as f32).cos();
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
