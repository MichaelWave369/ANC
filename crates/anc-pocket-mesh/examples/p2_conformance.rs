#![forbid(unsafe_code)]
//! Offline conformance adapter. Not a public P2 JSON parser or payment API.
use anc_core::{Amount, Leaf, Prefix, MAX_EVENTS, MAX_LEAVES};
use anc_pocket_mesh::{Context, Coverage, Delivery, Event, Flow, Mesh};
use std::io::{self, Read};

const LIMIT: usize = 2 * 1024 * 1024;
const SCHEMA: &str = "phi369.anc.economic-pocket.snapshot.v1";

fn leaf(s: &str) -> Result<Leaf, &'static str> {
    let b = s.as_bytes();
    if b.len() != 10 || &b[..5] != b"root/" || b[6] != b'/' || b[8] != b'/'
        || ![b[5], b[7], b[9]].iter().all(|d| (b'1'..=b'9').contains(d)) {
        return Err("invalid leaf path");
    }
    Leaf::new([b[5]-b'0', b[7]-b'0', b[9]-b'0'])
}
fn path(l: Leaf) -> String { l.ancestors()[3].to_string() }
fn integer(s: &str) -> Result<u64, &'static str> {
    if s.is_empty() || (s.len()>1 && s.starts_with('0')) || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid integer");
    }
    s.parse().map_err(|_| "integer overflow")
}
fn coverage(s: &str) -> Result<Coverage, &'static str> {
    match s {
        "unknown"=>Ok(Coverage::Unknown),
        "reported_partial"=>Ok(Coverage::ReportedPartial),
        _=>Err("invalid coverage"),
    }
}
fn delivery(s: &str) -> Result<Delivery, &'static str> {
    match s {
        "unknown"=>Ok(Delivery::Unknown),
        "reported_delivered"=>Ok(Delivery::ReportedDelivered),
        "reported_not_delivered"=>Ok(Delivery::ReportedNotDelivered),
        _=>Err("invalid delivery"),
    }
}
fn coverage_name(s: Coverage) -> &'static str {
    match s { Coverage::Unknown=>"unknown", Coverage::ReportedPartial=>"reported_partial" }
}
fn delivery_name(s: Delivery) -> &'static str {
    match s { Delivery::Unknown=>"unknown", Delivery::ReportedDelivered=>"reported_delivered",
        Delivery::ReportedNotDelivered=>"reported_not_delivered" }
}

// All string fields have been validated by typed Mesh::build against
// restricted ASCII grammars. No arbitrary JSON string interpolation.
fn canonical(ctx: &Context, cov: &[(Leaf,Coverage)], events: &[Event]) -> String {
    let mut cv = cov.to_vec();
    cv.sort_by_key(|(l,_)| *l);
    let mut es: Vec<_> = events.iter().collect();
    es.sort_by(|a,b| a.id.cmp(&b.id));
    let c: Vec<_> = cv.iter().map(|(l,s)| format!(
        r#"{{"pocket":"{}","state":"{}"}}"#,path(*l),coverage_name(*s))).collect();
    let e: Vec<_> = es.iter().map(|x| {
        let amount = x.amount.map(|a|format!("\"{}\"",a.total())).unwrap_or_else(||"null".into());
        format!(r#"{{"amount_atomic":{},"delivery":"{}","event_id":"{}","observed_at":{},"occurred_at":{},"payee":"{}","payer":"{}","source_digest":"{}","source_ref":"{}"}}"#,
            amount,delivery_name(x.delivery),x.id,x.observed_at,x.occurred_at,path(x.payee),path(x.payer),x.source_digest,x.source_ref)
    }).collect();
    format!(r#"{{"as_of":{},"coverage":[{}],"events":[{}],"schema":"{}","window_end":{},"window_start":{}}}"#,
        ctx.as_of,c.join(","),e.join(","),SCHEMA,ctx.window_end,ctx.window_start)
}

fn flow(f: &Flow) -> String {
    format!("{}\t{}\t{}\t{}\t{}\t{}\t{}",f.events,f.known_amount_events,f.unknown_amount_events,
        f.known_amount_sum,f.reported_delivered,f.reported_not_delivered,f.unknown_delivery)
}
fn prefix_rows(mesh: &Mesh) -> Vec<String> {
    let mut prefixes = vec![Prefix::new(&[]).unwrap()];
    for a in 1..=9 {
        prefixes.push(Prefix::new(&[a]).unwrap());
        for b in 1..=9 {
            prefixes.push(Prefix::new(&[a,b]).unwrap());
            for c in 1..=9 { prefixes.push(Prefix::new(&[a,b,c]).unwrap()); }
        }
    }
    prefixes.iter().map(|p|{
        let a=mesh.query(p);
        format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",p,a.capacity,
            a.reported_partial_leaves,a.unknown_leaves,a.unscoped_leaves,
            flow(&a.internal),flow(&a.incoming),flow(&a.outgoing),a.known_reported_net(),a.complete())
    }).collect()
}

fn run(input: &str) -> Result<String, &'static str> {
    if input.len()>LIMIT || !input.is_ascii() || !input.ends_with('\n') || input.contains('\r') {
        return Err("invalid fixture bytes");
    }
    let mut lines=input.split_terminator('\n');
    let head: Vec<_>=lines.next().ok_or("missing context")?.split('\t').collect();
    if head.len()!=7 || head[0]!="P2" { return Err("invalid context header"); }
    let mut ctx=Context{window_start:integer(head[1])?,window_end:integer(head[2])?,
        as_of:integer(head[3])?,scope:vec![]};
    // Snapshot times supplied separately, so context mismatch is not normalized away.
    if [integer(head[4])?,integer(head[5])?,integer(head[6])?] !=
        [ctx.window_start,ctx.window_end,ctx.as_of] {return Err("window mismatch");}
    let mut cov=Vec::new();
    let mut events=Vec::new();
    let mut stage=0;
    for line in lines {
        let f: Vec<_>=line.split('\t').collect();
        match f.as_slice() {
            ["S",p] if stage==0 && ctx.scope.len()<MAX_LEAVES =>ctx.scope.push(leaf(p)?),
            ["V",p,state] if stage<=1 && cov.len()<MAX_LEAVES =>{
                stage=1; cov.push((leaf(p)?,coverage(state)?));
            },
            ["E",id,payer,payee,occurred,observed,amount,status,source,digest] if events.len()<MAX_EVENTS =>{
                stage=2;
                events.push(Event{id:(*id).into(),payer:leaf(payer)?,payee:leaf(payee)?,
                    occurred_at:integer(occurred)?,observed_at:integer(observed)?,
                    amount:if *amount=="null"{None}else{Some(Amount::parse(amount)?)},
                    delivery:delivery(status)?,source_ref:(*source).into(),source_digest:(*digest).into()});
            },
            _=>return Err("invalid fixture row"),
        }
    }
    let mesh=Mesh::build(&ctx,&cov,&events)?;
    let json=canonical(&ctx,&cov,&events);
    if json.len()>LIMIT {return Err("canonical size exceeded");}
    let mut out=format!("OK\n{json}\n{}\t{}\t{}\n",mesh.allocated_nodes(),
        mesh.coverage_visits(),mesh.event_visits());
    for row in prefix_rows(&mesh) {out.push_str(&row);out.push('\n');}
    Ok(out)
}

fn main() {
    let mut bytes=Vec::new();
    let result=io::stdin().lock().take((LIMIT+1) as u64).read_to_end(&mut bytes)
        .map_err(|_|"input read failed")
        .and_then(|_| std::str::from_utf8(&bytes).map_err(|_|"invalid UTF-8"))
        .and_then(run);
    match result {
        Ok(out)=>print!("{out}"),
        Err(reason)=>{ eprintln!("REJECT: {reason}"); std::process::exit(2); }
    }
}
