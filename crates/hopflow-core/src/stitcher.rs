//! Sliding-window incremental PCM extractor adapted from `Qwen3-TTS-streaming`.

use crate::types::HopflowError;

/// Configuration for [`SlidingWindowStitcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlidingWindowConfig {
    /// Number of new codec frames emitted on each regular decoding step.
    pub emit_every_frames: usize,
    /// Maximum number of codec frames in the decoded context window.
    pub decode_window_frames: usize,
    /// Fixed number of PCM samples produced per codec frame.
    pub samples_per_frame: usize,
}

/// Extracts only newly generated PCM samples from overlapping decoded TTS windows.
#[derive(Debug, Clone)]
pub struct SlidingWindowStitcher {
    config: SlidingWindowConfig,
    step_samples: usize,
    emitted_frames: u64,
}

impl SlidingWindowStitcher {
    /// Validates the sliding-window parameters and constructs a new stitcher.
    pub fn new(config: SlidingWindowConfig) -> Result<Self, HopflowError> {
        let valid_bounds = config.emit_every_frames > 0
            && config.samples_per_frame > 0
            && config.decode_window_frames >= config.emit_every_frames;
        let max_samples = config
            .decode_window_frames
            .checked_mul(config.samples_per_frame);

        if !valid_bounds || max_samples.is_none() {
            return Err(HopflowError::InvalidSlidingWindowConfig {
                emit_every_frames: config.emit_every_frames,
                decode_window_frames: config.decode_window_frames,
                samples_per_frame: config.samples_per_frame,
            });
        }

        let step_samples = config.emit_every_frames * config.samples_per_frame;
        Ok(Self {
            config,
            step_samples,
            emitted_frames: 0,
        })
    }

    /// Extracts the trailing `emit_every_frames * samples_per_frame` samples from `decoded_window`.
    pub fn extract_step<'a>(
        &mut self,
        decoded_window: &'a [f32],
    ) -> Result<&'a [f32], HopflowError> {
        if decoded_window.len() < self.step_samples {
            return Err(HopflowError::DecodedWindowTooShort {
                actual: decoded_window.len(),
                required: self.step_samples,
            });
        }
        self.emitted_frames += self.config.emit_every_frames as u64;
        let start = decoded_window.len() - self.step_samples;
        Ok(&decoded_window[start..])
    }

    /// Extracts `new_frames` newly generated frames from a decoded window containing
    /// `total_window_frames` valid frames (supporting both right-padded CUDA Graph buffers
    /// and partial EOS flush windows).
    pub fn extract_window<'a>(
        &mut self,
        decoded_window: &'a [f32],
        total_window_frames: usize,
        new_frames: usize,
    ) -> Result<&'a [f32], HopflowError> {
        if total_window_frames > self.config.decode_window_frames
            || new_frames > total_window_frames
        {
            return Err(HopflowError::InvalidSlidingWindowConfig {
                emit_every_frames: new_frames,
                decode_window_frames: total_window_frames,
                samples_per_frame: self.config.samples_per_frame,
            });
        }

        let end_samples = total_window_frames * self.config.samples_per_frame;
        if decoded_window.len() < end_samples {
            return Err(HopflowError::DecodedWindowTooShort {
                actual: decoded_window.len(),
                required: end_samples,
            });
        }

        let start_samples = (total_window_frames - new_frames) * self.config.samples_per_frame;
        self.emitted_frames += new_frames as u64;
        Ok(&decoded_window[start_samples..end_samples])
    }

    /// Returns the cumulative number of emitted codec frames since creation or last [`reset`](Self::reset).
    #[must_use]
    pub const fn emitted_frames(&self) -> u64 {
        self.emitted_frames
    }

    /// Returns the validated configuration.
    #[must_use]
    pub const fn config(&self) -> SlidingWindowConfig {
        self.config
    }

    /// Resets the emitted frame counter to zero.
    pub fn reset(&mut self) {
        self.emitted_frames = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_sliding_window_configs() {
        assert_eq!(
            SlidingWindowStitcher::new(SlidingWindowConfig {
                emit_every_frames: 0,
                decode_window_frames: 8,
                samples_per_frame: 240,
            })
            .unwrap_err(),
            HopflowError::InvalidSlidingWindowConfig {
                emit_every_frames: 0,
                decode_window_frames: 8,
                samples_per_frame: 240,
            }
        );

        assert_eq!(
            SlidingWindowStitcher::new(SlidingWindowConfig {
                emit_every_frames: 10,
                decode_window_frames: 8,
                samples_per_frame: 240,
            })
            .unwrap_err(),
            HopflowError::InvalidSlidingWindowConfig {
                emit_every_frames: 10,
                decode_window_frames: 8,
                samples_per_frame: 240,
            }
        );

        assert_eq!(
            SlidingWindowStitcher::new(SlidingWindowConfig {
                emit_every_frames: 4,
                decode_window_frames: 8,
                samples_per_frame: 0,
            })
            .unwrap_err(),
            HopflowError::InvalidSlidingWindowConfig {
                emit_every_frames: 4,
                decode_window_frames: 8,
                samples_per_frame: 0,
            }
        );

        assert_eq!(
            SlidingWindowStitcher::new(SlidingWindowConfig {
                emit_every_frames: 4,
                decode_window_frames: usize::MAX,
                samples_per_frame: 2,
            })
            .unwrap_err(),
            HopflowError::InvalidSlidingWindowConfig {
                emit_every_frames: 4,
                decode_window_frames: usize::MAX,
                samples_per_frame: 2,
            }
        );
    }

    #[test]
    fn stitches_regular_padded_and_partial_eos_windows_bit_for_bit() {
        let samples_per_frame = 64;
        let total_frames = 19;
        let emit_every = 4;
        let decode_window = 10;

        let reference: Vec<f32> = (0..(total_frames * samples_per_frame))
            .map(|i| (i as f32) * 0.001 - 0.5)
            .collect();

        let mut stitcher = SlidingWindowStitcher::new(SlidingWindowConfig {
            emit_every_frames: emit_every,
            decode_window_frames: decode_window,
            samples_per_frame,
        })
        .unwrap();

        let mut stitched = Vec::with_capacity(reference.len());

        let mut step_end_frames = emit_every;
        while step_end_frames <= total_frames {
            let win_start_frames = step_end_frames.saturating_sub(decode_window);
            let valid_frames = step_end_frames - win_start_frames;
            let raw_slice = &reference
                [win_start_frames * samples_per_frame..step_end_frames * samples_per_frame];

            if step_end_frames == emit_every {
                let mut padded = vec![99.0f32; decode_window * samples_per_frame];
                padded[..raw_slice.len()].copy_from_slice(raw_slice);
                let chunk = stitcher
                    .extract_window(&padded, valid_frames, emit_every)
                    .unwrap();
                stitched.extend_from_slice(chunk);
            } else {
                let chunk = stitcher.extract_step(raw_slice).unwrap();
                stitched.extend_from_slice(chunk);
            }

            step_end_frames += emit_every;
        }

        let emitted = stitcher.emitted_frames() as usize;
        let remaining = total_frames - emitted;
        assert_eq!(remaining, 3);

        let context = emitted.min(decode_window - remaining);
        let flush_start = (emitted - context) * samples_per_frame;
        let flush_window = &reference[flush_start..];
        let tail = stitcher
            .extract_window(flush_window, context + remaining, remaining)
            .unwrap();
        stitched.extend_from_slice(tail);

        assert_eq!(stitcher.emitted_frames(), total_frames as u64);
        assert_eq!(stitched, reference);

        stitcher.reset();
        assert_eq!(stitcher.emitted_frames(), 0);
    }

    #[test]
    fn too_short_window_returns_error_without_advancing_counter() {
        let mut stitcher = SlidingWindowStitcher::new(SlidingWindowConfig {
            emit_every_frames: 4,
            decode_window_frames: 8,
            samples_per_frame: 120,
        })
        .unwrap();

        let short = vec![0.0f32; 479];
        assert_eq!(
            stitcher.extract_step(&short).unwrap_err(),
            HopflowError::DecodedWindowTooShort {
                actual: 479,
                required: 480,
            }
        );
        assert_eq!(stitcher.emitted_frames(), 0);

        assert_eq!(
            stitcher.extract_window(&short, 5, 2).unwrap_err(),
            HopflowError::DecodedWindowTooShort {
                actual: 479,
                required: 600,
            }
        );
        assert_eq!(stitcher.emitted_frames(), 0);

        assert_eq!(
            stitcher.extract_window(&short, 3, 4).unwrap_err(),
            HopflowError::InvalidSlidingWindowConfig {
                emit_every_frames: 4,
                decode_window_frames: 3,
                samples_per_frame: 120,
            }
        );
        assert_eq!(stitcher.emitted_frames(), 0);
    }
}
