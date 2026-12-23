//! Fixed-hop interleaved frame accumulator with zero hot-path allocations.

use crate::types::{Channels, HopflowError};

/// Accumulates arbitrary-length interleaved `f32` chunks into fixed-size frames.
#[derive(Debug, Clone)]
pub struct FrameFramer {
    frame_samples: usize,
    channels: Channels,
    frame_len: usize,
    buffer: Vec<f32>,
}

impl FrameFramer {
    /// Creates a new framer emitting frames of `frame_samples` per channel.
    pub fn new(frame_samples: usize, channels: Channels) -> Result<Self, HopflowError> {
        if frame_samples == 0 {
            return Err(HopflowError::InvalidFrameSamples(0));
        }
        let frame_len = frame_samples
            .checked_mul(channels.as_usize())
            .ok_or(HopflowError::InvalidFrameSamples(frame_samples))?;
        Ok(Self {
            frame_samples,
            channels,
            frame_len,
            buffer: Vec::with_capacity(frame_len),
        })
    }

    /// Pushes interleaved samples and invokes `on_frame` for each complete frame.
    pub fn push(
        &mut self,
        samples: &[f32],
        mut on_frame: impl FnMut(&[f32]),
    ) -> Result<(), HopflowError> {
        let ch = self.channels.as_usize();
        if samples.len() % ch != 0 {
            return Err(HopflowError::UnalignedInterleavedLength {
                len: samples.len(),
                channels: ch,
            });
        }
        if samples.is_empty() {
            return Ok(());
        }

        let mut remaining = samples;
        if !self.buffer.is_empty() {
            let needed = self.frame_len - self.buffer.len();
            if remaining.len() < needed {
                self.buffer.extend_from_slice(remaining);
                return Ok(());
            }
            let (head, tail) = remaining.split_at(needed);
            self.buffer.extend_from_slice(head);
            on_frame(&self.buffer);
            self.buffer.clear();
            remaining = tail;
        }

        let mut chunks = remaining.chunks_exact(self.frame_len);
        for frame in &mut chunks {
            on_frame(frame);
        }
        let leftover = chunks.remainder();
        if !leftover.is_empty() {
            self.buffer.extend_from_slice(leftover);
        }
        Ok(())
    }

    /// Zero-pads any buffered partial frame to a full frame, emits it, and returns the count
    /// of real (non-padded) per-channel samples in that frame. Returns `0` when empty.
    pub fn flush_zero_padded(&mut self, mut on_frame: impl FnMut(&[f32])) -> usize {
        if self.buffer.is_empty() {
            return 0;
        }
        let real_samples = self.buffer.len() / self.channels.as_usize();
        self.buffer.resize(self.frame_len, 0.0);
        on_frame(&self.buffer);
        self.buffer.clear();
        real_samples
    }

    /// Returns the number of currently buffered per-channel samples.
    #[must_use]
    pub fn pending_samples(&self) -> usize {
        self.buffer.len() / self.channels.as_usize()
    }

    /// Returns the configured frame size in per-channel samples.
    #[must_use]
    pub const fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    /// Returns the configured channel layout.
    #[must_use]
    pub const fn channels(&self) -> Channels {
        self.channels
    }

    /// Clears buffered samples while preserving allocated capacity.
    pub fn reset(&mut self) {
        self.buffer.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_frame_samples() {
        assert_eq!(
            FrameFramer::new(0, Channels::Mono).unwrap_err(),
            HopflowError::InvalidFrameSamples(0)
        );
    }

    #[test]
    fn reassembles_arbitrary_mono_chunks_identically() {
        let total = 35;
        let source: Vec<f32> = (0..total).map(|i| i as f32).collect();

        for chunk_pattern in [&[1usize][..], &[3, 7, 2, 11], &[10], &[35]] {
            let mut framer = FrameFramer::new(4, Channels::Mono).unwrap();
            let mut emitted: Vec<f32> = Vec::new();
            let mut pos = 0;
            let mut pat_idx = 0;

            while pos < source.len() {
                let len = chunk_pattern[pat_idx % chunk_pattern.len()].min(source.len() - pos);
                framer
                    .push(&source[pos..pos + len], |frame| {
                        assert_eq!(frame.len(), 4);
                        emitted.extend_from_slice(frame);
                    })
                    .unwrap();
                pos += len;
                pat_idx += 1;
            }

            assert_eq!(framer.pending_samples(), 3);
            assert_eq!(emitted, source[..32]);

            let mut padded = Vec::new();
            let real = framer.flush_zero_padded(|frame| padded.extend_from_slice(frame));
            assert_eq!(real, 3);
            assert_eq!(padded, vec![32.0, 33.0, 34.0, 0.0]);
            assert_eq!(framer.pending_samples(), 0);
            assert_eq!(framer.flush_zero_padded(|_| panic!("should not emit")), 0);
        }
    }

    #[test]
    fn stereo_alignment_and_framing() {
        let mut framer = FrameFramer::new(3, Channels::Stereo).unwrap();
        assert_eq!(
            framer.push(&[1.0, 2.0, 3.0], |_| {}),
            Err(HopflowError::UnalignedInterleavedLength {
                len: 3,
                channels: 2,
            })
        );

        let mut frames = Vec::new();
        framer
            .push(&[1.0, -1.0, 2.0, -2.0], |f| frames.push(f.to_vec()))
            .unwrap();
        assert_eq!(framer.pending_samples(), 2);
        assert!(frames.is_empty());

        framer
            .push(
                &[3.0, -3.0, 4.0, -4.0, 5.0, -5.0, 6.0, -6.0, 7.0, -7.0],
                |f| {
                    frames.push(f.to_vec());
                },
            )
            .unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0], vec![1.0, -1.0, 2.0, -2.0, 3.0, -3.0]);
        assert_eq!(frames[1], vec![4.0, -4.0, 5.0, -5.0, 6.0, -6.0]);
        assert_eq!(framer.pending_samples(), 1);

        framer.reset();
        assert_eq!(framer.pending_samples(), 0);
        assert_eq!(framer.flush_zero_padded(|_| panic!("should not emit")), 0);
    }
}
