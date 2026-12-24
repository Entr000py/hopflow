mod input;

use std::sync::{Mutex, PoisonError};

use hopflow_core::{
    Channels, DualMicConfig, EgressConfig, EgressPipeline as CoreEgressPipeline, IngressConfig,
    IngressPipeline as CoreIngressPipeline, IngressSegment as CoreIngressSegment, MonoWienerConfig,
    SampleRate, SlidingWindowConfig, SlidingWindowStitcher as CoreSlidingWindowStitcher, VadConfig,
};
use numpy::{PyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::input::{
    parse_crossfade_window, parse_enhancer_mode, parse_pcm_input, to_value_error, PcmSlice,
};

/// Return build and crate version metadata for smoke-testing the native extension.
#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = PyDict::new(py);
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item("core_version", hopflow_core::VERSION)?;
    info.set_item("denoise_version", hopflow_denoise::VERSION)?;
    info.set_item(
        "native_denoise_rate_hz",
        hopflow_denoise::NATIVE_SAMPLE_RATE_HZ,
    )?;
    info.set_item(
        "native_denoise_hop_samples",
        hopflow_denoise::NATIVE_HOP_SAMPLES,
    )?;
    Ok(info.unbind())
}

/// A segmented speech chunk emitted by `IngressPipeline`.
#[pyclass(name = "IngressSegment")]
struct PyIngressSegment {
    pcm: Py<PyArray1<f32>>,
    start_sample: u64,
    end_sample: u64,
    start_ms: f64,
    end_ms: f64,
    speech_prob: f32,
    is_final: bool,
}

impl PyIngressSegment {
    fn from_core(py: Python<'_>, segment: CoreIngressSegment) -> Self {
        Self {
            pcm: PyArray1::from_vec(py, segment.pcm).unbind(),
            start_sample: segment.start_sample,
            end_sample: segment.end_sample,
            start_ms: segment.start_ms,
            end_ms: segment.end_ms,
            speech_prob: segment.speech_prob,
            is_final: segment.is_final,
        }
    }
}

#[pymethods]
impl PyIngressSegment {
    #[getter]
    fn pcm(&self, py: Python<'_>) -> Py<PyArray1<f32>> {
        self.pcm.clone_ref(py)
    }

    #[getter]
    const fn start_sample(&self) -> u64 {
        self.start_sample
    }

    #[getter]
    const fn end_sample(&self) -> u64 {
        self.end_sample
    }

    #[getter]
    const fn start_ms(&self) -> f64 {
        self.start_ms
    }

    #[getter]
    const fn end_ms(&self) -> f64 {
        self.end_ms
    }

    #[getter]
    const fn speech_prob(&self) -> f32 {
        self.speech_prob
    }

    #[getter]
    const fn is_final(&self) -> bool {
        self.is_final
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let samples = PyUntypedArrayMethods::len(self.pcm.bind(py));
        format!(
            "IngressSegment(samples={samples}, start_ms={:.2}, end_ms={:.2}, speech_prob={:.3}, is_final={})",
            self.start_ms, self.end_ms, self.speech_prob, self.is_final
        )
    }
}

/// Zero-GIL streaming speech ingress pipeline (enhancement, resampling, clock alignment, and VAD).
#[pyclass(name = "IngressPipeline")]
struct PyIngressPipeline {
    inner: Mutex<CoreIngressPipeline>,
}

#[pymethods]
impl PyIngressPipeline {
    #[new]
    #[pyo3(signature = (
        in_rate = 48_000,
        out_rate = 16_000,
        channels = 1,
        enhancer = "mono_wiener",
        pre_roll_ms = 250,
        max_segment_sec = 28.0,
        **kwargs
    ))]
    fn new(
        in_rate: u32,
        out_rate: u32,
        channels: usize,
        enhancer: &str,
        pre_roll_ms: u32,
        max_segment_sec: f32,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let in_rate = SampleRate::from_hz(in_rate).map_err(to_value_error)?;
        let out_rate = SampleRate::from_hz(out_rate).map_err(to_value_error)?;
        let channels = Channels::from_count(channels).map_err(to_value_error)?;

        let mut vad = VadConfig {
            sample_rate: out_rate,
            pre_roll_ms,
            max_segment_sec,
            ..VadConfig::default()
        };
        let mut gain_floor = MonoWienerConfig::default().gain_floor;
        let dual_defaults = DualMicConfig::default();
        let mut enable_beamforming = dual_defaults.enable_beamforming;
        let mut enable_postfilter = dual_defaults.enable_postfilter;
        let mut enable_voice_enhance = dual_defaults.enable_voice_enhance;

        if let Some(dict) = kwargs {
            for (raw_key, val) in dict.iter() {
                let key: String = raw_key.extract()?;
                match key.as_str() {
                    "hangover_ms" => vad.hangover_ms = val.extract()?,
                    "min_speech_ms" => vad.min_speech_ms = val.extract()?,
                    "split_search_sec" => vad.split_search_sec = val.extract()?,
                    "min_speech_rms" => vad.min_speech_rms = val.extract()?,
                    "snr_onset_db" => vad.snr_onset_db = val.extract()?,
                    "snr_sustain_db" => vad.snr_sustain_db = val.extract()?,
                    "spp_onset" => vad.spp_onset = val.extract()?,
                    "spp_sustain" => vad.spp_sustain = val.extract()?,
                    "gain_floor" => gain_floor = val.extract()?,
                    "enable_beamforming" => enable_beamforming = val.extract()?,
                    "enable_postfilter" => enable_postfilter = val.extract()?,
                    "enable_voice_enhance" => enable_voice_enhance = val.extract()?,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown keyword argument '{key}'"
                        )));
                    }
                }
            }
        }

        let enhancer_mode = parse_enhancer_mode(
            enhancer,
            gain_floor,
            enable_beamforming,
            enable_postfilter,
            enable_voice_enhance,
        )?;

        let inner = CoreIngressPipeline::new(IngressConfig {
            in_rate,
            out_rate,
            channels,
            enhancer: enhancer_mode,
            vad,
        })
        .map_err(to_value_error)?;

        Ok(Self {
            inner: Mutex::new(inner),
        })
    }

    fn push(&self, py: Python<'_>, pcm: &Bound<'_, PyAny>) -> PyResult<Vec<PyIngressSegment>> {
        let input = parse_pcm_input(pcm)?;
        let slice = input.as_slice()?;
        let segments = py
            .allow_threads(|| {
                let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                match slice {
                    PcmSlice::F32(samples) => inner.push(samples),
                    PcmSlice::I16(samples) => inner.push_i16(samples),
                    PcmSlice::Bytes(bytes) => inner.push_i16_le_bytes(bytes),
                }
            })
            .map_err(to_value_error)?;

        Ok(segments
            .into_iter()
            .map(|seg| PyIngressSegment::from_core(py, seg))
            .collect())
    }

    fn flush(&self, py: Python<'_>) -> PyResult<Vec<PyIngressSegment>> {
        let segments = py
            .allow_threads(|| {
                let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                inner.flush()
            })
            .map_err(to_value_error)?;

        Ok(segments
            .into_iter()
            .map(|seg| PyIngressSegment::from_core(py, seg))
            .collect())
    }

    fn reset(&self, py: Python<'_>) {
        py.allow_threads(|| {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .reset();
        });
    }

    #[getter]
    fn in_rate(&self, py: Python<'_>) -> u32 {
        py.allow_threads(|| {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .config()
                .in_rate
                .as_hz()
        })
    }

    #[getter]
    fn out_rate(&self, py: Python<'_>) -> u32 {
        py.allow_threads(|| {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .config()
                .out_rate
                .as_hz()
        })
    }

    #[getter]
    fn channels(&self, py: Python<'_>) -> usize {
        py.allow_threads(|| {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .config()
                .channels
                .as_usize()
        })
    }

    #[getter]
    fn total_delay_samples(&self, py: Python<'_>) -> u64 {
        py.allow_threads(|| {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .total_delay_samples()
        })
    }

    #[getter]
    fn total_delay_ms(&self, py: Python<'_>) -> f64 {
        py.allow_threads(|| {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .total_delay_ms()
        })
    }

    #[getter]
    fn is_in_speech(&self, py: Python<'_>) -> bool {
        py.allow_threads(|| {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_in_speech()
        })
    }
}

struct EgressState {
    inner: CoreEgressPipeline,
    scratch: Vec<f32>,
}

/// Zero-GIL streaming TTS egress pipeline (crossfading, DC removal, soft limiting, and framing).
#[pyclass(name = "EgressPipeline")]
struct PyEgressPipeline {
    state: Mutex<EgressState>,
}

#[pymethods]
impl PyEgressPipeline {
    #[new]
    #[pyo3(signature = (
        sample_rate = 24_000,
        crossfade_ms = 10.0,
        window = "hann",
        soft_limit = true,
        frame_ms = Some(20.0),
        dc_block = true,
        **kwargs
    ))]
    fn new(
        sample_rate: u32,
        crossfade_ms: f32,
        window: &str,
        soft_limit: bool,
        frame_ms: Option<f32>,
        dc_block: bool,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let sample_rate = SampleRate::from_hz(sample_rate).map_err(to_value_error)?;
        let window = parse_crossfade_window(window)?;

        let mut config = EgressConfig {
            sample_rate,
            crossfade_ms,
            window,
            soft_limit,
            dc_block,
            frame_ms,
            ..EgressConfig::default()
        };

        if let Some(dict) = kwargs {
            for (raw_key, val) in dict.iter() {
                let key: String = raw_key.extract()?;
                match key.as_str() {
                    "soft_limit_threshold" => config.soft_limit_threshold = val.extract()?,
                    "jitter_capacity_ms" => config.jitter_capacity_ms = val.extract()?,
                    "trim_leading_silence" => config.trim_leading_silence = val.extract()?,
                    "leading_silence_threshold_db" => {
                        config.leading_silence_threshold_db = val.extract()?
                    }
                    "max_leading_trim_ms" => config.max_leading_trim_ms = val.extract()?,
                    "leading_trim_keep_ms" => config.leading_trim_keep_ms = val.extract()?,
                    "target_lufs" => config.target_lufs = val.extract()?,
                    "loudness_gate_lufs" => config.loudness_gate_lufs = val.extract()?,
                    "loudness_max_gain_db" => config.loudness_max_gain_db = val.extract()?,
                    "loudness_min_gain_db" => config.loudness_min_gain_db = val.extract()?,
                    "loudness_attack_ms" => config.loudness_attack_ms = val.extract()?,
                    "loudness_release_ms" => config.loudness_release_ms = val.extract()?,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown keyword argument '{key}'"
                        )));
                    }
                }
            }
        }

        let inner = CoreEgressPipeline::new(config).map_err(to_value_error)?;
        Ok(Self {
            state: Mutex::new(EgressState {
                inner,
                scratch: Vec::new(),
            }),
        })
    }

    #[pyo3(signature = (pcm, is_eos = false))]
    fn push(
        &self,
        py: Python<'_>,
        pcm: &Bound<'_, PyAny>,
        is_eos: bool,
    ) -> PyResult<Py<PyArray1<f32>>> {
        let input = parse_pcm_input(pcm)?;
        let slice = input.as_slice()?;
        let out = py
            .allow_threads(|| {
                let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                let EgressState { inner, scratch } = &mut *guard;
                let samples = slice.to_f32_slice(scratch)?;
                Ok(inner.push_with_eos(samples, is_eos).to_vec())
            })
            .map_err(to_value_error)?;

        Ok(PyArray1::from_vec(py, out).unbind())
    }

    fn flush(&self, py: Python<'_>) -> Py<PyArray1<f32>> {
        let out = py.allow_threads(|| {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard.inner.flush().to_vec()
        });
        PyArray1::from_vec(py, out).unbind()
    }

    fn reset(&self, py: Python<'_>) {
        py.allow_threads(|| {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard.inner.reset();
            guard.scratch.clear();
        });
    }

    #[getter]
    fn sample_rate(&self, py: Python<'_>) -> u32 {
        py.allow_threads(|| {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .inner
                .config()
                .sample_rate
                .as_hz()
        })
    }

    #[getter]
    fn crossfade_samples(&self, py: Python<'_>) -> usize {
        py.allow_threads(|| {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .inner
                .crossfade_samples()
        })
    }

    #[getter]
    fn frame_samples(&self, py: Python<'_>) -> Option<usize> {
        py.allow_threads(|| {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .inner
                .frame_samples()
        })
    }

    #[getter]
    fn buffered_samples(&self, py: Python<'_>) -> usize {
        py.allow_threads(|| {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .inner
                .buffered_samples()
        })
    }

    #[getter]
    fn leading_trimmed_samples(&self, py: Python<'_>) -> usize {
        py.allow_threads(|| {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .inner
                .leading_trimmed_samples()
        })
    }

    #[getter]
    fn leading_trimmed_ms(&self, py: Python<'_>) -> f64 {
        py.allow_threads(|| {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .inner
                .leading_trimmed_ms()
        })
    }

    #[getter]
    fn current_gain_db(&self, py: Python<'_>) -> f32 {
        py.allow_threads(|| {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .inner
                .current_gain_db()
        })
    }

    #[getter]
    fn estimated_lufs(&self, py: Python<'_>) -> Option<f32> {
        py.allow_threads(|| {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .inner
                .estimated_lufs()
        })
    }
}

/// Sliding-window incremental PCM extractor for streaming codec decoders.
#[pyclass(name = "SlidingWindowStitcher")]
struct PySlidingWindowStitcher {
    inner: CoreSlidingWindowStitcher,
    scratch: Vec<f32>,
}

#[pymethods]
impl PySlidingWindowStitcher {
    #[new]
    fn new(
        emit_every_frames: usize,
        decode_window_frames: usize,
        samples_per_frame: usize,
    ) -> PyResult<Self> {
        let inner = CoreSlidingWindowStitcher::new(SlidingWindowConfig {
            emit_every_frames,
            decode_window_frames,
            samples_per_frame,
        })
        .map_err(to_value_error)?;
        Ok(Self {
            inner,
            scratch: Vec::new(),
        })
    }

    fn extract_step(
        &mut self,
        py: Python<'_>,
        decoded_window: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyArray1<f32>>> {
        let input = parse_pcm_input(decoded_window)?;
        let slice = input.as_slice()?;
        let out = py
            .allow_threads(|| {
                let samples = slice.to_f32_slice(&mut self.scratch)?;
                self.inner.extract_step(samples).map(<[f32]>::to_vec)
            })
            .map_err(to_value_error)?;

        Ok(PyArray1::from_vec(py, out).unbind())
    }

    fn extract_window(
        &mut self,
        py: Python<'_>,
        decoded_window: &Bound<'_, PyAny>,
        total_window_frames: usize,
        new_frames: usize,
    ) -> PyResult<Py<PyArray1<f32>>> {
        let input = parse_pcm_input(decoded_window)?;
        let slice = input.as_slice()?;
        let out = py
            .allow_threads(|| {
                let samples = slice.to_f32_slice(&mut self.scratch)?;
                self.inner
                    .extract_window(samples, total_window_frames, new_frames)
                    .map(<[f32]>::to_vec)
            })
            .map_err(to_value_error)?;

        Ok(PyArray1::from_vec(py, out).unbind())
    }

    fn reset(&mut self) {
        self.inner.reset();
        self.scratch.clear();
    }

    #[getter]
    const fn emitted_frames(&self) -> u64 {
        self.inner.emitted_frames()
    }

    #[getter]
    const fn emit_every_frames(&self) -> usize {
        self.inner.config().emit_every_frames
    }

    #[getter]
    const fn decode_window_frames(&self) -> usize {
        self.inner.config().decode_window_frames
    }

    #[getter]
    const fn samples_per_frame(&self) -> usize {
        self.inner.config().samples_per_frame
    }
}

#[pymodule]
fn _hopflow(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_class::<PyIngressSegment>()?;
    m.add_class::<PyIngressPipeline>()?;
    m.add_class::<PyEgressPipeline>()?;
    m.add_class::<PySlidingWindowStitcher>()?;
    Ok(())
}
