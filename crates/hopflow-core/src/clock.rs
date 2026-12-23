//! Monotonic sample-accurate clock ledger with algorithmic delay compensation.

use crate::types::SampleRate;

/// Monotonic `u64` sample clock in the output sample-rate domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleClock {
    sample_rate: SampleRate,
    raw_samples: u64,
    delay_samples: u64,
}

impl SampleClock {
    /// Creates a new clock at sample `0` with zero configured delay.
    #[must_use]
    pub const fn new(sample_rate: SampleRate) -> Self {
        Self {
            sample_rate,
            raw_samples: 0,
            delay_samples: 0,
        }
    }

    /// Adds a stage's algorithmic delay specified at `at_rate`, converted to this clock's
    /// sample rate using rounded-to-nearest integer arithmetic.
    pub fn add_delay_samples(&mut self, samples: u64, at_rate: SampleRate) {
        let converted = convert_samples_rounded(samples, at_rate, self.sample_rate);
        self.delay_samples = self.delay_samples.saturating_add(converted);
    }

    /// Advances the raw output sample counter by `output_samples`.
    pub fn advance(&mut self, output_samples: u64) {
        self.raw_samples = self.raw_samples.saturating_add(output_samples);
    }

    /// Returns the total raw output samples observed since creation or the last reset.
    #[must_use]
    pub const fn raw_samples(&self) -> u64 {
        self.raw_samples
    }

    /// Returns the total configured compensation delay in output samples.
    #[must_use]
    pub const fn delay_samples(&self) -> u64 {
        self.delay_samples
    }

    /// Returns the clock's output sample rate.
    #[must_use]
    pub const fn sample_rate(&self) -> SampleRate {
        self.sample_rate
    }

    /// Subtracts the configured delay from `raw_sample`, returning `None` for samples
    /// earlier than the total pipeline delay.
    #[must_use]
    pub const fn aligned_sample(&self, raw_sample: u64) -> Option<u64> {
        raw_sample.checked_sub(self.delay_samples)
    }

    /// Subtracts the configured delay from `raw_sample`, clamping at `0`.
    #[must_use]
    pub const fn aligned_sample_clamped(&self, raw_sample: u64) -> u64 {
        raw_sample.saturating_sub(self.delay_samples)
    }

    /// Converts a sample index in this clock's rate domain into milliseconds.
    #[must_use]
    pub fn sample_to_ms(&self, sample: u64) -> f64 {
        (sample as f64) * 1_000.0 / f64::from(self.sample_rate.as_hz())
    }

    /// Converts a raw output sample index into a delay-compensated timestamp in milliseconds,
    /// clamped at `0.0`.
    #[must_use]
    pub fn aligned_ms_clamped(&self, raw_sample: u64) -> f64 {
        self.sample_to_ms(self.aligned_sample_clamped(raw_sample))
    }

    /// Resets the raw sample counter to `0` while keeping the configured sample rate and delay.
    pub fn reset(&mut self) {
        self.raw_samples = 0;
    }
}

const fn convert_samples_rounded(samples: u64, from: SampleRate, to: SampleRate) -> u64 {
    let from_hz = from.as_hz() as u128;
    let to_hz = to.as_hz() as u128;
    if from_hz == to_hz {
        return samples;
    }
    let num = (samples as u128) * to_hz;
    let rounded = (num + from_hz / 2) / from_hz;
    if rounded > u64::MAX as u128 {
        u64::MAX
    } else {
        rounded as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_conversion_across_rates_and_clamping() {
        let mut clock = SampleClock::new(SampleRate::Hz16000);
        clock.add_delay_samples(480, SampleRate::Hz48000);
        assert_eq!(clock.delay_samples(), 160);

        clock.add_delay_samples(80, SampleRate::Hz16000);
        assert_eq!(clock.delay_samples(), 240);

        assert_eq!(clock.aligned_sample(239), None);
        assert_eq!(clock.aligned_sample_clamped(239), 0);
        assert_eq!(clock.aligned_ms_clamped(239), 0.0);

        assert_eq!(clock.aligned_sample(240), Some(0));
        assert_eq!(clock.aligned_sample(16_240), Some(16_000));
        assert_eq!(clock.aligned_ms_clamped(16_240), 1_000.0);
    }

    #[test]
    fn rounding_conversion_between_44100_and_16000() {
        let mut clock = SampleClock::new(SampleRate::Hz16000);
        clock.add_delay_samples(441, SampleRate::Hz44100);
        assert_eq!(clock.delay_samples(), 160);

        let mut clock_441 = SampleClock::new(SampleRate::Hz44100);
        clock_441.add_delay_samples(480, SampleRate::Hz48000);
        assert_eq!(clock_441.delay_samples(), 441);
    }

    #[test]
    fn zero_drift_over_ten_hours_and_reset_preserves_delay() {
        let mut clock = SampleClock::new(SampleRate::Hz16000);
        clock.add_delay_samples(480, SampleRate::Hz48000);

        let ten_hours_frames = 10 * 3_600 * 100;
        for _ in 0..ten_hours_frames {
            clock.advance(160);
        }

        let expected_raw = 10u64 * 3_600 * 16_000;
        assert_eq!(clock.raw_samples(), expected_raw);
        assert_eq!(clock.sample_to_ms(clock.raw_samples()), 36_000_000.0);
        assert_eq!(clock.aligned_ms_clamped(expected_raw + 160), 36_000_000.0);

        clock.reset();
        assert_eq!(clock.raw_samples(), 0);
        assert_eq!(clock.delay_samples(), 160);
        assert_eq!(clock.sample_rate(), SampleRate::Hz16000);
    }
}
