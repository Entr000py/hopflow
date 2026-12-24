//! Shared 48 kHz audio constants and PCM helpers adapted from `mic-nr-core`.

/// Native processing sample rate (Hz) required by the 48 kHz `mic-nr-core` DSP path.
pub const NATIVE_SAMPLE_RATE_HZ: u32 = 48_000;

/// Native 10 ms mono hop size (samples) at [`NATIVE_SAMPLE_RATE_HZ`].
pub const NATIVE_HOP_SAMPLES: usize = 480;

/// Native interleaved stereo samples per 10 ms hop (`NATIVE_HOP_SAMPLES * 2`).
pub const NATIVE_STEREO_SAMPLES: usize = NATIVE_HOP_SAMPLES * 2;

/// Scale factor converting normalized `[-1.0, 1.0]` samples to PCM16 units.
pub const PCM16_SCALE: f32 = 32_768.0;

/// Inverse scale factor converting PCM16 units to normalized `[-1.0, 1.0]` samples.
pub const PCM16_INV_SCALE: f32 = 1.0 / 32_768.0;

/// Soft-limiter threshold (~ -3 dBFS in PCM16 units).
pub const LIMITER_THRESHOLD_PCM16: f32 = 32_768.0 * 0.707_945_76;

/// Clamps a floating-point PCM16 value to the signed 16-bit integer range.
#[inline]
#[must_use]
pub fn clamp_to_i16(value: f64) -> i16 {
    value.clamp(-32_768.0, 32_767.0) as i16
}

/// Computes root-mean-square magnitude from an energy sum and sample count.
#[inline]
#[must_use]
pub fn rms_from_sum(sum: f64, count: usize) -> f64 {
    (sum / count.max(1) as f64).sqrt()
}

/// Applies the soft-knee limiter in PCM16 scale used on STFT OLA outputs.
#[must_use]
pub fn soft_limit_pcm16(sample: f32) -> f32 {
    let thresh = LIMITER_THRESHOLD_PCM16;
    let knee = thresh * 0.5;
    let x = sample.abs();
    let knee_start = thresh - knee;
    if x <= knee_start {
        return sample;
    }
    if x >= thresh + knee {
        return sample.signum() * thresh;
    }
    let t = (x - knee_start) / (2.0 * knee);
    let y = knee_start + (2.0 * knee) * t * (1.0 - 0.5 * t);
    sample.signum() * y.min(thresh)
}

/// Averages interleaved `i16` stereo pairs into mono using integer `/ 2` truncation.
pub fn stereo_to_mono_average_i16(stereo: &[i16], mono: &mut [i16]) {
    debug_assert_eq!(stereo.len(), mono.len() * 2);
    for (dst, pair) in mono.iter_mut().zip(stereo.chunks_exact(2)) {
        let l = i32::from(pair[0]);
        let r = i32::from(pair[1]);
        *dst = ((l + r) / 2) as i16;
    }
}

/// Averages interleaved `f32` stereo pairs into mono.
pub fn stereo_to_mono_average_f32(stereo: &[f32], mono: &mut [f32]) {
    debug_assert_eq!(stereo.len(), mono.len() * 2);
    for (dst, pair) in mono.iter_mut().zip(stereo.chunks_exact(2)) {
        *dst = 0.5 * (pair[0] + pair[1]);
    }
}

pub(crate) fn analyze_dual_mic_pcm16(
    left: &[f32; NATIVE_HOP_SAMPLES],
    right: &[f32; NATIVE_HOP_SAMPLES],
) -> (bool, f32) {
    let mut left_energy = 0.0f64;
    let mut right_energy = 0.0f64;
    let mut cross_energy = 0.0f64;
    let mut exact_same = true;
    for (&l_raw, &r_raw) in left.iter().zip(right.iter()) {
        let l = f64::from(l_raw);
        let r = f64::from(r_raw);
        left_energy += l * l;
        right_energy += r * r;
        cross_energy += l * r;
        let same_sample = (l_raw + 0.0).to_bits() == (r_raw + 0.0).to_bits();
        exact_same = exact_same && same_sample;
    }

    let left_rms = rms_from_sum(left_energy, NATIVE_HOP_SAMPLES);
    let right_rms = rms_from_sum(right_energy, NATIVE_HOP_SAMPLES);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn average_stereo_i16_and_f32() {
        let mut stereo_i16 = [0i16; NATIVE_STEREO_SAMPLES];
        stereo_i16[0] = 10;
        stereo_i16[1] = 20;
        let mut mono_i16 = [0i16; NATIVE_HOP_SAMPLES];
        stereo_to_mono_average_i16(&stereo_i16, &mut mono_i16);
        assert_eq!(mono_i16[0], 15);

        let mut stereo_f32 = [0.0f32; NATIVE_STEREO_SAMPLES];
        stereo_f32[0] = 0.25;
        stereo_f32[1] = 0.75;
        let mut mono_f32 = [0.0f32; NATIVE_HOP_SAMPLES];
        stereo_to_mono_average_f32(&stereo_f32, &mut mono_f32);
        assert!((mono_f32[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn clamp_edges() {
        assert_eq!(clamp_to_i16(40_000.0), 32_767);
        assert_eq!(clamp_to_i16(-40_000.0), -32_768);
        assert_eq!(clamp_to_i16(12.4), 12);
    }

    #[test]
    fn soft_limit_regions() {
        let passthrough = soft_limit_pcm16(100.0);
        assert!((passthrough - 100.0).abs() < 1e-6);
        let hard = soft_limit_pcm16(LIMITER_THRESHOLD_PCM16 * 3.0);
        assert!((hard.abs() - LIMITER_THRESHOLD_PCM16).abs() < 1.0);
        let knee = soft_limit_pcm16(LIMITER_THRESHOLD_PCM16 * 0.9);
        assert!(knee.abs() > 0.0 && knee.abs() <= LIMITER_THRESHOLD_PCM16);
    }

    #[test]
    fn rms_from_sum_basic() {
        assert!((rms_from_sum(0.0, 0) - 0.0).abs() < 1e-12);
        assert!((rms_from_sum(4.0, 1) - 2.0).abs() < 1e-12);
    }
}
