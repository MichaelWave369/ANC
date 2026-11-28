#![forbid(unsafe_code)]
//! Experimental local Python interface. No signing, network or replay.
use anc_evidence_wire::{parse_context,parse_snapshot,MAX_CONTEXT,MAX_WIRE,report::snapshot_report};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes,PyModule};

/// Both arguments must be Python bytes. Context is independently supplied
/// by the caller, not extracted from the untrusted snapshot. No fallback.
#[pyfunction]
fn analyze_snapshot(wire:&Bound<'_,PyBytes>,context:&Bound<'_,PyBytes>)->PyResult<String>{
    let w=wire.as_bytes();
    let c=context.as_bytes();
    if w.is_empty()||w.len()>MAX_WIRE||c.is_empty()||c.len()>MAX_CONTEXT{
        return Err(PyValueError::new_err("invalid wire bounds"));
    }
    let ctx=parse_context(c).map_err(PyValueError::new_err)?;
    let obs=parse_snapshot(w,&ctx).map_err(PyValueError::new_err)?;
    let report=snapshot_report(&obs).map_err(PyValueError::new_err)?;
    Ok(report.to_string())
}

#[pymodule]
fn _anc_native(m:&Bound<'_,PyModule>)->PyResult<()>{
    m.add_function(wrap_pyfunction!(analyze_snapshot,m)?)?;
    m.add("API_VERSION","phi369.anc.python.r7a.v1")?;
    Ok(())
}
