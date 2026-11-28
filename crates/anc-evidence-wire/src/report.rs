//! Common read-only R3b report used by CLI and Python bindings.
use anc_core::{Prefix,Leaf};
use anc_pocket_mesh::Flow;
use serde_json::{json,Value};
use crate::Observation;

fn flow(f:&Flow)->Value{
    json!({"events":f.events,"known_amount_events":f.known_amount_events,
        "unknown_amount_events":f.unknown_amount_events,"known_amount_sum":f.known_amount_sum.to_string(),
        "reported_delivered":f.reported_delivered,"reported_not_delivered":f.reported_not_delivered,
        "unknown_delivery":f.unknown_delivery})
}
/// Enumerates the bounded 820-prefix address space, including unknown scope.
pub fn snapshot_report(obs:&Observation)->Result<Value,&'static str>{
    let mut prefixes=vec![Prefix::new(&[])?];
    for a in 1..=9{
        prefixes.push(Prefix::new(&[a])?);
        for b in 1..=9{
            prefixes.push(Prefix::new(&[a,b])?);
            for c in 1..=9{prefixes.push(Prefix::new(&[a,b,c])?);}
        }
    }
    let mut rows=serde_json::Map::new();
    for p in prefixes{
        let a=obs.mesh().query(&p);
        rows.insert(p.to_string(),json!({"capacity":a.capacity,"reported_partial_leaves":a.reported_partial_leaves,
            "unknown_leaves":a.unknown_leaves,"unscoped_leaves":a.unscoped_leaves,
            "internal":flow(&a.internal),"incoming":flow(&a.incoming),"outgoing":flow(&a.outgoing),
            "known_reported_net":a.known_reported_net(),"complete":a.complete()}));
    }
    Ok(json!({"canonical":std::str::from_utf8(obs.canonical()).map_err(|_|"canonical UTF-8 error")?,
        "digest":obs.digest(),"prefixes":rows,"allocated_nodes":obs.mesh().allocated_nodes(),
        "coverage_visits":obs.mesh().coverage_visits(),"event_visits":obs.mesh().event_visits(),
        "authority_granted":obs.authority_granted(),"evidence_verified":obs.evidence_verified(),
        "real_funds":obs.real_funds()}))
}

fn path(l:Leaf)->String{l.ancestors()[3].to_string()}
fn parse_leaf_path(p:&str)->Result<Leaf,&'static str>{
    let b=p.as_bytes();
    if b.len()!=10||&b[..5]!=b"root/"||b[6]!=b'/'||b[8]!=b'/'||![b[5],b[7],b[9]].iter().all(|d|(b'1'..=b'9').contains(d)){return Err("invalid leaf path");}
    Leaf::new([b[5]-b'0',b[7]-b'0',b[9]-b'0'])
}
/// Shared bounded R4b report. Graph checks distinct, scoped leaves.
pub fn relational_report(obs:&Observation,triples:&[&str])->Result<Value,&'static str>{
    if triples.len()>27||triples.iter().any(|t|t.len()!=32){return Err("invalid triple query bounds");}
    let graph=obs.relational()?;
    let s=graph.structure();
    let junctions:Vec<_>=graph.junctions().map(|(&(a,b),j)|json!({
        "payer":path(a),"payee":path(b),"reports":j.reports,
        "unknown_amounts":j.unknown_amounts,"known_sum":j.known_sum.to_string(),
        "times":j.occurrence_times()
    })).collect();
    let mut witnesses=Vec::new();
    for arg in triples{
        let parts:Vec<_>=arg.split(',').collect();
        if parts.len()!=3{return Err("invalid triple");}
        let lookup=|p:&str|parse_leaf_path(p);
        let (a,b,c)=(lookup(parts[0])?,lookup(parts[1])?,lookup(parts[2])?);
        witnesses.push(json!({"triple":parts,"times":graph.triangle_witness(a,b,c)?}));
    }
    Ok(json!({"schema":"phi369.anc.relational.r4b.v1","snapshot_digest":obs.digest(),
        "structure":{"scoped_vertices":s.scoped_vertices,"unknown_vertices":s.unknown_vertices,
        "directed_edges":s.directed_edges,"reports":s.reports,"reciprocal_pairs":s.reciprocal_pairs,
        "weak_component_sizes":s.weak_component_sizes,"strong_component_sizes":s.strong_component_sizes,
        "vertices_in_directed_cycles":s.vertices_in_directed_cycles},
        "junctions":junctions,"witnesses":witnesses,"authority_granted":graph.authority_granted(),
        "evidence_verified":obs.evidence_verified(),"real_funds":graph.real_funds()}))
}
