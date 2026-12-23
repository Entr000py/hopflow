//! Thin PyO3 extension module for `hopflow`.

use pyo3::prelude::*;
use pyo3::types::PyDict;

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

/// Native extension module exposed as `hopflow._hopflow`.
#[pymodule]
fn _hopflow(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    Ok(())
}
