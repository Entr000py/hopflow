//! Shared audio helpers (mirrors C++ `audio_utils.h`).

/// Capture sample rate used by the pipeline (Hz).
pub const SAMPLE_RATE_HZ: i32 = 48_000;
/// Mono samples per 10 ms frame at [`SAMPLE_RATE_HZ`].
pub const FRAME_SAMPLES: usize = 480;
/// Interleaved stereo samples per frame (`FRAME_SAMPLES * 2`).
pub const STEREO_SAMPLES: usize = FRAME_SAMPLES * 2;
/// Soft-limiter threshold ≈ -3 dBFS (matches `kMicNrLimiterThreshold`).
pub const LIMITER_THRESHOLD: f32 = 32768.0 * 0.707_945_784;

#[inline]
pub fn clamp_to_int16(value: f64) -> i16 {
    value.clamp(-32768.0, 32767.0) as i16
}

#[inline]
pub fn clamp_i16(x: f32) -> i16 {
    clamp_to_int16(x as f64)
}

#[inline]
pub fn rms_from_sum(sum: f64, count: usize) -> f64 {
    (sum / count.max(1) as f64).sqrt()
}

/// Soft knee limiter used by postfilter / voice enhancer OLA output.
pub fn soft_limit(sample: f32) -> f32 {
    let thresh = LIMITER_THRESHOLD;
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

/// Average L/R of one interleaved stereo frame into mono (integer /2, matches C++).
pub fn stereo_to_mono_average(stereo: &[i16], mono: &mut [i16]) {
    debug_assert_eq!(stereo.len(), STEREO_SAMPLES);
    debug_assert_eq!(mono.len(), FRAME_SAMPLES);
    for i in 0..FRAME_SAMPLES {
        let l = stereo[i * 2] as i32;
        let r = stereo[i * 2 + 1] as i32;
        mono[i] = ((l + r) / 2) as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn average_stereo() {
        let mut stereo = [0i16; STEREO_SAMPLES];
        stereo[0] = 10;
        stereo[1] = 20;
        let mut mono = [0i16; FRAME_SAMPLES];
        stereo_to_mono_average(&stereo, &mut mono);
        assert_eq!(mono[0], 15);
    }

    #[test]
    fn clamp_edges() {
        assert_eq!(clamp_to_int16(40000.0), 32767);
        assert_eq!(clamp_to_int16(-40000.0), -32768);
        assert_eq!(clamp_i16(12.4), 12);
        assert_eq!(clamp_i16(-40000.0), -32768);
    }

    #[test]
    fn soft_limit_regions() {
        let passthrough = soft_limit(100.0);
        assert_eq!(passthrough, 100.0);
        let hard = soft_limit(LIMITER_THRESHOLD * 3.0);
        assert!((hard.abs() - LIMITER_THRESHOLD).abs() < 1.0);
        let knee = soft_limit(LIMITER_THRESHOLD * 0.9);
        assert!(knee.abs() > 0.0 && knee.abs() <= LIMITER_THRESHOLD);
    }

    #[test]
    fn rms_from_sum_basic() {
        assert!((rms_from_sum(0.0, 0) - 0.0).abs() < 1e-12);
        assert!((rms_from_sum(4.0, 1) - 2.0).abs() < 1e-12);
    }
}
