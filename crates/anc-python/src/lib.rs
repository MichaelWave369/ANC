#![forbid(unsafe_code)]
//! Experimental local Python interface. No signing, network or replay.
use anc_evidence_wire::{parse_context,parse_snapshot,MAX_CONTEXT,MAX_WIRE,report::{snapshot_report,relational_report,projected_snapshot_report,parse_projection_query}};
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

/// Triple query bytes: empty or up to 27 LF-separated comma-delimited
/// canonical leaf triples. No implicit query expansion or hidden data.
#[pyfunction]
fn analyze_relations(wire:&Bound<'_,PyBytes>,context:&Bound<'_,PyBytes>,queries:&Bound<'_,PyBytes>)->PyResult<String>{
    let w=wire.as_bytes();let c=context.as_bytes();let q=queries.as_bytes();
    if w.is_empty()||w.len()>MAX_WIRE||c.is_empty()||c.len()>MAX_CONTEXT||q.len()>27*33-1||!q.is_ascii(){
        return Err(PyValueError::new_err("invalid input bounds"));
    }
    let text=std::str::from_utf8(q).map_err(PyValueError::new_err)?;
    let triples:Vec<&str>=if text.is_empty(){Vec::new()}else{text.split('\n').collect()};
    let ctx=parse_context(c).map_err(PyValueError::new_err)?;
    let obs=parse_snapshot(w,&ctx).map_err(PyValueError::new_err)?;
    Ok(relational_report(&obs,&triples).map_err(PyValueError::new_err)?.to_string())
}

/// Explicit output projection, same independently validated complete input.
#[pyfunction]
fn analyze_projection(wire:&Bound<'_,PyBytes>,context:&Bound<'_,PyBytes>,query:&Bound<'_,PyBytes>)->PyResult<String>{
    let w=wire.as_bytes();let c=context.as_bytes();let q=query.as_bytes();
    if w.is_empty()||w.len()>MAX_WIRE||c.is_empty()||c.len()>MAX_CONTEXT{
        return Err(PyValueError::new_err("invalid input bounds"));
    }
    parse_projection_query(q).map_err(PyValueError::new_err)?;
    let ctx=parse_context(c).map_err(PyValueError::new_err)?;
    let obs=parse_snapshot(w,&ctx).map_err(PyValueError::new_err)?;
    Ok(projected_snapshot_report(&obs,q).map_err(PyValueError::new_err)?.to_string())
}

#[pymodule]
fn _anc_native(m:&Bound<'_,PyModule>)->PyResult<()>{
    m.add_function(wrap_pyfunction!(analyze_snapshot,m)?)?;
    m.add_function(wrap_pyfunction!(analyze_relations,m)?)?;
    m.add("RELATIONAL_API_VERSION","phi369.anc.python.r7b.v1")?;
    // Build receipt: distinguish default Cargo dev/release assertions.
    // Not a general optimization-level or binary provenance attestation.
    m.add("DEBUG_ASSERTIONS",cfg!(debug_assertions))?;
    m.add_function(wrap_pyfunction!(analyze_projection,m)?)?;
    m.add("PROJECTION_API_VERSION","phi369.anc.python.s1.v1")?;
    m.add("API_VERSION","phi369.anc.python.r7a.v1")?;
    Ok(())
}
