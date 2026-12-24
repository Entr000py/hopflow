use hopflow_core::{
    i16_le_bytes_to_f32, i16_slice_to_f32, CrossfadeWindow, DualMicConfig, EnhancerMode,
    HopflowError, MonoWienerConfig,
};
use numpy::{PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyBytesMethods};

pub(crate) enum PcmInput<'py> {
    F32(PyReadonlyArray1<'py, f32>),
    I16(PyReadonlyArray1<'py, i16>),
    Bytes(Bound<'py, PyBytes>),
}

#[derive(Clone, Copy)]
pub(crate) enum PcmSlice<'a> {
    F32(&'a [f32]),
    I16(&'a [i16]),
    Bytes(&'a [u8]),
}

impl PcmInput<'_> {
    pub(crate) fn as_slice(&self) -> PyResult<PcmSlice<'_>> {
        match self {
            Self::F32(arr) => Ok(PcmSlice::F32(
                arr.as_slice()
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )),
            Self::I16(arr) => Ok(PcmSlice::I16(
                arr.as_slice()
                    .map_err(|err| PyValueError::new_err(err.to_string()))?,
            )),
            Self::Bytes(bytes) => Ok(PcmSlice::Bytes(bytes.as_bytes())),
        }
    }
}

impl<'a> PcmSlice<'a> {
    pub(crate) fn to_f32_slice<'b>(
        self,
        scratch: &'b mut Vec<f32>,
    ) -> Result<&'b [f32], HopflowError>
    where
        'a: 'b,
    {
        match self {
            Self::F32(samples) => Ok(samples),
            Self::I16(samples) => {
                i16_slice_to_f32(samples, scratch);
                Ok(scratch.as_slice())
            }
            Self::Bytes(bytes) => {
                i16_le_bytes_to_f32(bytes, scratch)?;
                Ok(scratch.as_slice())
            }
        }
    }
}

pub(crate) fn parse_pcm_input<'py>(obj: &Bound<'py, PyAny>) -> PyResult<PcmInput<'py>> {
    if let Ok(bytes) = obj.downcast::<PyBytes>() {
        return Ok(PcmInput::Bytes(bytes.clone()));
    }

    if let Ok(untyped) = obj.downcast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "expected 1-D PCM array, got {}-D array",
                untyped.ndim()
            )));
        }
        if !untyped.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "PCM array must be C-contiguous (use np.ascontiguousarray)",
            ));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
            return Ok(PcmInput::F32(arr));
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, i16>>() {
            return Ok(PcmInput::I16(arr));
        }
        return Err(PyValueError::new_err(
            "unsupported NumPy dtype (expected float32 or int16)",
        ));
    }

    Err(PyValueError::new_err(
        "expected 1-D C-contiguous numpy.ndarray (float32 or int16) or bytes",
    ))
}

pub(crate) fn to_value_error(err: HopflowError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

pub(crate) fn parse_enhancer_mode(
    name: &str,
    gain_floor: f32,
    enable_beamforming: bool,
    enable_postfilter: bool,
    enable_voice_enhance: bool,
) -> PyResult<EnhancerMode> {
    match name {
        "off" => Ok(EnhancerMode::Off),
        "mono_wiener" => Ok(EnhancerMode::MonoWiener(MonoWienerConfig { gain_floor })),
        "dual_mic" => Ok(EnhancerMode::DualMic(DualMicConfig {
            enable_beamforming,
            enable_postfilter,
            enable_voice_enhance,
            ve_gain_floor: gain_floor,
        })),
        _ => Err(PyValueError::new_err(format!(
            "unsupported enhancer mode '{name}' (expected 'off', 'mono_wiener', or 'dual_mic')"
        ))),
    }
}

pub(crate) fn parse_crossfade_window(name: &str) -> PyResult<CrossfadeWindow> {
    match name {
        "hann" => Ok(CrossfadeWindow::Hann),
        "sqrt_hann" => Ok(CrossfadeWindow::SqrtHann),
        "linear" => Ok(CrossfadeWindow::Linear),
        _ => Err(PyValueError::new_err(format!(
            "unsupported crossfade window '{name}' (expected 'hann', 'sqrt_hann', or 'linear')"
        ))),
    }
}
