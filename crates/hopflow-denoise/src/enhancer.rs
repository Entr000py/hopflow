//! Unified speech enhancement contract across `Off`, `MonoWiener`, and `DualMic` modes.

use std::fmt;

use crate::audio_utils::NATIVE_HOP_SAMPLES;
use crate::beamformer::Beamformer;
use crate::postfilter::CoherencePostfilter;
use crate::voice_enhance::{VoiceEnhancer, DEFAULT_GAIN_FLOOR};

/// Error returned when configuring or invoking a speech enhancer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DenoiseError {
    /// Input or output slice length did not match the required 48 kHz hop contract.
    InvalidFrameLength {
        /// Expected number of samples.
        expected: usize,
        /// Actual number of samples supplied.
        actual: usize,
    },
    /// Processing method channel count did not match the configured [`EnhancerMode`].
    ChannelMismatch {
        /// Channel count required by the active mode.
        expected_channels: usize,
        /// Channel count implied by the called method.
        actual_channels: usize,
    },
    /// Gain floor was non-finite or outside `(0.0, 1.0]`.
    InvalidGainFloor,
}

impl fmt::Display for DenoiseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFrameLength { expected, actual } => {
                write!(f, "invalid frame length: expected {expected}, got {actual}")
            }
            Self::ChannelMismatch {
                expected_channels,
                actual_channels,
            } => write!(
                f,
                "channel mismatch: mode requires {expected_channels} channel(s), called with {actual_channels}"
            ),
            Self::InvalidGainFloor => {
                write!(f, "gain_floor must be finite and within (0.0, 1.0]")
            }
        }
    }
}

impl std::error::Error for DenoiseError {}

fn validate_gain_floor(gain_floor: f32) -> Result<f32, DenoiseError> {
    if gain_floor.is_finite() && gain_floor > 0.0 && gain_floor <= 1.0 {
        Ok(gain_floor)
    } else {
        Err(DenoiseError::InvalidGainFloor)
    }
}

/// Configuration for single-channel 48 kHz Wiener enhancement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonoWienerConfig {
    /// Minimum Wiener gain floor in `(0.0, 1.0]`.
    pub gain_floor: f32,
}

impl Default for MonoWienerConfig {
    fn default() -> Self {
        Self {
            gain_floor: DEFAULT_GAIN_FLOOR,
        }
    }
}

/// Configuration for 48 kHz dual-microphone enhancement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualMicConfig {
    /// Enables GCC-PHAT TDOA estimation and delay-and-sum beamforming.
    pub enable_beamforming: bool,
    /// Enables the STFT coherence-guided postfilter (adds 480-sample OLA delay).
    pub enable_postfilter: bool,
    /// Enables the single-channel Wiener voice enhancer after dual-mic processing (adds 480-sample OLA delay).
    pub enable_voice_enhance: bool,
    /// Minimum Wiener gain floor in `(0.0, 1.0]` when `enable_voice_enhance` is enabled.
    pub ve_gain_floor: f32,
}

impl Default for DualMicConfig {
    fn default() -> Self {
        Self {
            enable_beamforming: true,
            enable_postfilter: false,
            enable_voice_enhance: false,
            ve_gain_floor: DEFAULT_GAIN_FLOOR,
        }
    }
}

impl DualMicConfig {
    /// Dual-mic communication preset with beamforming and coherence postfilter enabled.
    #[must_use]
    pub fn communication() -> Self {
        Self {
            enable_postfilter: true,
            ..Self::default()
        }
    }

    /// Full dual-mic preset with beamforming, coherence postfilter, and voice enhancer enabled.
    #[must_use]
    pub fn with_voice_enhance() -> Self {
        Self {
            enable_postfilter: true,
            enable_voice_enhance: true,
            ..Self::default()
        }
    }
}

/// Operating mode for [`SpeechEnhancer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnhancerMode {
    /// Zero-overhead mono passthrough.
    Off,
    /// 48 kHz single-channel Wiener speech enhancement with SPP extraction.
    MonoWiener(MonoWienerConfig),
    /// 48 kHz dual-microphone beamforming with optional coherence postfilter and voice enhancer.
    DualMic(DualMicConfig),
}

/// Per-hop diagnostic metrics returned by [`SpeechEnhancer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameMetrics {
    /// Power-weighted 300-3400 Hz speech presence probability in `[0.0, 1.0]`, if computed.
    pub speech_prob: Option<f32>,
}

struct DualMicState {
    config: DualMicConfig,
    beamformer: Beamformer,
    postfilter: Option<CoherencePostfilter>,
    voice_enhancer: Option<VoiceEnhancer>,
}

enum EnhancerState {
    Off,
    MonoWiener {
        config: MonoWienerConfig,
        enhancer: Box<VoiceEnhancer>,
    },
    DualMic(Box<DualMicState>),
}

/// Stateful, thread-movable (`Send`) 48 kHz speech enhancer supporting mono and dual-mic modes.
pub struct SpeechEnhancer {
    state: EnhancerState,
}

impl fmt::Debug for SpeechEnhancer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpeechEnhancer")
            .field("mode", &self.mode())
            .finish()
    }
}

impl SpeechEnhancer {
    /// Constructs a [`SpeechEnhancer`] for the requested [`EnhancerMode`].
    pub fn new(mode: EnhancerMode) -> Result<Self, DenoiseError> {
        let state = match mode {
            EnhancerMode::Off => EnhancerState::Off,
            EnhancerMode::MonoWiener(config) => {
                let gain_floor = validate_gain_floor(config.gain_floor)?;
                EnhancerState::MonoWiener {
                    config,
                    enhancer: Box::new(VoiceEnhancer::new(gain_floor)),
                }
            }
            EnhancerMode::DualMic(config) => {
                let ve_gain_floor = validate_gain_floor(config.ve_gain_floor)?;
                let postfilter = config.enable_postfilter.then(CoherencePostfilter::new);
                let voice_enhancer = config
                    .enable_voice_enhance
                    .then(|| VoiceEnhancer::new(ve_gain_floor));
                EnhancerState::DualMic(Box::new(DualMicState {
                    config,
                    beamformer: Beamformer::new(),
                    postfilter,
                    voice_enhancer,
                }))
            }
        };
        Ok(Self { state })
    }

    /// Returns the active [`EnhancerMode`].
    #[must_use]
    pub fn mode(&self) -> EnhancerMode {
        match &self.state {
            EnhancerState::Off => EnhancerMode::Off,
            EnhancerState::MonoWiener { config, .. } => EnhancerMode::MonoWiener(*config),
            EnhancerState::DualMic(state) => EnhancerMode::DualMic(state.config),
        }
    }

    /// Returns the required input channel count (`1` for mono modes, `2` for dual-mic).
    #[must_use]
    pub fn required_channels(&self) -> usize {
        match &self.state {
            EnhancerState::Off | EnhancerState::MonoWiener { .. } => 1,
            EnhancerState::DualMic(_) => 2,
        }
    }

    /// Returns the exact 48 kHz overlap-add algorithmic delay in samples.
    #[must_use]
    pub fn delay_samples(&self) -> usize {
        match &self.state {
            EnhancerState::Off => 0,
            EnhancerState::MonoWiener { .. } => NATIVE_HOP_SAMPLES,
            EnhancerState::DualMic(state) => {
                let stages = usize::from(state.config.enable_postfilter)
                    + usize::from(state.config.enable_voice_enhance);
                NATIVE_HOP_SAMPLES * stages
            }
        }
    }

    /// Processes a single-channel normalized `f32` frame in place.
    ///
    /// In [`EnhancerMode::Off`], slices of any length pass through untouched.
    /// In [`EnhancerMode::MonoWiener`], slices must have length 480.
    pub fn process_mono_f32(&mut self, frame: &mut [f32]) -> Result<FrameMetrics, DenoiseError> {
        match &mut self.state {
            EnhancerState::Off => Ok(FrameMetrics { speech_prob: None }),
            EnhancerState::MonoWiener { enhancer, .. } => {
                let speech_prob = enhancer.process_f32(frame)?;
                Ok(FrameMetrics {
                    speech_prob: Some(speech_prob),
                })
            }
            EnhancerState::DualMic(_) => Err(DenoiseError::ChannelMismatch {
                expected_channels: 2,
                actual_channels: 1,
            }),
        }
    }

    /// Processes a 960-sample interleaved normalized `f32` stereo hop into a 480-sample mono hop.
    pub fn process_stereo_f32(
        &mut self,
        stereo_in: &[f32],
        mono_out: &mut [f32],
    ) -> Result<FrameMetrics, DenoiseError> {
        match &mut self.state {
            EnhancerState::Off | EnhancerState::MonoWiener { .. } => {
                Err(DenoiseError::ChannelMismatch {
                    expected_channels: 1,
                    actual_channels: 2,
                })
            }
            EnhancerState::DualMic(state) => {
                state.beamformer.process_f32(
                    stereo_in,
                    mono_out,
                    state.config.enable_beamforming,
                )?;
                if let Some(postfilter) = state.postfilter.as_mut() {
                    postfilter.process_f32(stereo_in, mono_out, true)?;
                }
                let speech_prob = if let Some(voice_enhancer) = state.voice_enhancer.as_mut() {
                    Some(voice_enhancer.process_f32(mono_out)?)
                } else {
                    None
                };
                Ok(FrameMetrics { speech_prob })
            }
        }
    }

    /// Resets all stateful DSP buffers in place without releasing allocations.
    pub fn reset(&mut self) {
        match &mut self.state {
            EnhancerState::Off => {}
            EnhancerState::MonoWiener { enhancer, .. } => enhancer.reset(),
            EnhancerState::DualMic(state) => {
                state.beamformer.reset();
                if let Some(postfilter) = state.postfilter.as_mut() {
                    postfilter.reset();
                }
                if let Some(voice_enhancer) = state.voice_enhancer.as_mut() {
                    voice_enhancer.reset();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn speech_enhancer_is_send() {
        assert_send::<SpeechEnhancer>();
    }

    #[test]
    fn validates_gain_floor_on_construction() {
        for bad in [0.0, -0.1, 1.01, f32::NAN, f32::INFINITY] {
            let err = SpeechEnhancer::new(EnhancerMode::MonoWiener(MonoWienerConfig {
                gain_floor: bad,
            }))
            .unwrap_err();
            assert_eq!(err, DenoiseError::InvalidGainFloor);

            let err = SpeechEnhancer::new(EnhancerMode::DualMic(DualMicConfig {
                ve_gain_floor: bad,
                ..DualMicConfig::default()
            }))
            .unwrap_err();
            assert_eq!(err, DenoiseError::InvalidGainFloor);
        }
    }

    #[test]
    fn delay_samples_and_channels_match_modes() {
        let off = SpeechEnhancer::new(EnhancerMode::Off).unwrap();
        assert_eq!(off.required_channels(), 1);
        assert_eq!(off.delay_samples(), 0);

        let mono =
            SpeechEnhancer::new(EnhancerMode::MonoWiener(MonoWienerConfig::default())).unwrap();
        assert_eq!(mono.required_channels(), 1);
        assert_eq!(mono.delay_samples(), 480);

        let dual_bf = SpeechEnhancer::new(EnhancerMode::DualMic(DualMicConfig::default())).unwrap();
        assert_eq!(dual_bf.required_channels(), 2);
        assert_eq!(dual_bf.delay_samples(), 0);

        let dual_comm =
            SpeechEnhancer::new(EnhancerMode::DualMic(DualMicConfig::communication())).unwrap();
        assert_eq!(dual_comm.required_channels(), 2);
        assert_eq!(dual_comm.delay_samples(), 480);

        let dual_full =
            SpeechEnhancer::new(EnhancerMode::DualMic(DualMicConfig::with_voice_enhance()))
                .unwrap();
        assert_eq!(dual_full.required_channels(), 2);
        assert_eq!(dual_full.delay_samples(), 960);
    }
}
