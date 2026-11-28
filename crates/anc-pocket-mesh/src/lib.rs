#![forbid(unsafe_code)]
//! Native typed counterpart to P3, synthetic reports only.
use anc_core::{Amount, Leaf, Prefix, Total, MAX_EVENTS, MAX_LEAVES, MAX_TIME};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coverage { Unknown, ReportedPartial }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery { Unknown, ReportedDelivered, ReportedNotDelivered }

#[derive(Debug, Clone)]
pub struct Event {
    pub id: String,
    pub payer: Leaf,
    pub payee: Leaf,
    pub occurred_at: u64,
    pub observed_at: u64,
    pub amount: Option<Amount>,
    pub delivery: Delivery,
    pub source_ref: String,
    pub source_digest: String,
}

#[derive(Debug, Clone)]
pub struct Context {
    pub window_start: u64,
    pub window_end: u64,
    pub as_of: u64,
    pub scope: Vec<Leaf>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Flow {
    pub events: usize,
    pub known_amount_events: usize,
    pub unknown_amount_events: usize,
    pub known_amount_sum: Total,
    pub reported_delivered: usize,
    pub reported_not_delivered: usize,
    pub unknown_delivery: usize,
}

impl Flow {
    fn add(&mut self, event: &Event) -> Result<(), &'static str> {
        self.events += 1;
        match event.amount {
            Some(a) => {
                self.known_amount_events += 1;
                self.known_amount_sum = self.known_amount_sum.checked_add(a.total())
                    .ok_or("aggregate overflow")?;
            }
            None => self.unknown_amount_events += 1,
        }
        match event.delivery {
            Delivery::Unknown => self.unknown_delivery += 1,
            Delivery::ReportedDelivered => self.reported_delivered += 1,
            Delivery::ReportedNotDelivered => self.reported_not_delivered += 1,
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Aggregate {
    pub capacity: usize,
    pub reported_partial_leaves: usize,
    pub unknown_leaves: usize,
    pub unscoped_leaves: usize,
    pub internal: Flow,
    pub incoming: Flow,
    pub outgoing: Flow,
}

impl Aggregate {
    fn empty(prefix: &Prefix) -> Self {
        let capacity = prefix.capacity();
        Self { capacity, reported_partial_leaves: 0, unknown_leaves: 0,
            unscoped_leaves: capacity, internal: Flow::default(),
            incoming: Flow::default(), outgoing: Flow::default() }
    }

    pub fn known_reported_net(&self) -> String {
        self.incoming.known_amount_sum.signed_difference(self.outgoing.known_amount_sum)
    }

    pub fn complete(&self) -> bool { false }
}

#[derive(Debug)]
pub struct Mesh {
    nodes: BTreeMap<Prefix, Aggregate>,
    coverage_visits: usize,
    event_visits: usize,
}

fn valid_id(s: &str) -> bool {
    (1..=128).contains(&s.len()) &&
        s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._:-".contains(&b))
}

fn valid_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl Mesh {
    /// Typed input validation, not a JSON parser or evidence authenticator.
    /// The context is supplied by a trusted local caller, not authenticated.
    pub fn build(ctx: &Context, coverage: &[(Leaf, Coverage)], events: &[Event])
        -> Result<Self, &'static str>
    {
        if !(ctx.window_start < ctx.window_end && ctx.window_end <= ctx.as_of
            && ctx.as_of <= MAX_TIME && ctx.window_end - ctx.window_start <= 7*86400)
            || !(1..=MAX_LEAVES).contains(&ctx.scope.len())
            || coverage.len() != ctx.scope.len() || events.len() > MAX_EVENTS
        { return Err("invalid scope or window"); }
        let scope: BTreeSet<_> = ctx.scope.iter().copied().collect();
        let states: BTreeMap<_,_> = coverage.iter().copied().collect();
        if scope.len() != ctx.scope.len() || states.len() != coverage.len()
            || states.keys().copied().collect::<BTreeSet<_>>() != scope
        { return Err("coverage differs from scope"); }
        let mut ids = BTreeSet::new();
        for e in events {
            if !valid_id(&e.id) || !ids.insert(&e.id) || !valid_id(&e.source_ref)
                || !valid_digest(&e.source_digest) || e.payer == e.payee
                || states.get(&e.payer) != Some(&Coverage::ReportedPartial)
                || states.get(&e.payee) != Some(&Coverage::ReportedPartial)
                || !(ctx.window_start <= e.occurred_at && e.occurred_at < ctx.window_end
                    && e.occurred_at <= e.observed_at && e.observed_at <= ctx.as_of)
            { return Err("invalid report"); }
        }
        let mut mesh = Self { nodes:BTreeMap::new(), coverage_visits:0, event_visits:0 };
        for (&leaf, &state) in &states {
            for p in leaf.ancestors() {
                let node = mesh.nodes.entry(p.clone()).or_insert_with(|| Aggregate::empty(&p));
                node.unscoped_leaves -= 1;
                match state {
                    Coverage::Unknown => node.unknown_leaves += 1,
                    Coverage::ReportedPartial => node.reported_partial_leaves += 1,
                }
                mesh.coverage_visits += 1;
            }
        }
        for event in events {
            let paths: BTreeSet<_> = event.payer.ancestors().into_iter()
                .chain(event.payee.ancestors()).collect();
            for p in paths {
                let node = mesh.nodes.get_mut(&p).ok_or("missing endpoint ancestor")?;
                match (p.contains(event.payer), p.contains(event.payee)) {
                    (true,true) => node.internal.add(event)?,
                    (true,false) => node.outgoing.add(event)?,
                    (false,true) => node.incoming.add(event)?,
                    (false,false) => return Err("invalid ancestor"),
                }
                mesh.event_visits += 1;
            }
        }
        Ok(mesh)
    }

    pub fn query(&self, p: &Prefix) -> Aggregate {
        self.nodes.get(p).cloned().unwrap_or_else(|| Aggregate::empty(p))
    }

    pub fn allocated_nodes(&self) -> usize { self.nodes.len() }
    pub fn coverage_visits(&self) -> usize { self.coverage_visits }
    pub fn event_visits(&self) -> usize { self.event_visits }
    pub fn authority_granted(&self) -> bool { false }
    pub fn real_funds(&self) -> bool { false }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(a: u8,b: u8,c: u8) -> Leaf { Leaf::new([a,b,c]).unwrap() }
    fn prefix(d: &[u8]) -> Prefix { Prefix::new(d).unwrap() }
    fn event(id: &str, payer: Leaf, payee: Leaf, amount: Option<&str>, delivery: Delivery) -> Event {
        Event { id:id.into(), payer, payee, occurred_at:150, observed_at:160,
            amount:amount.map(|x| Amount::parse(x).unwrap()), delivery,
            source_ref:"fixture".into(), source_digest:"a".repeat(64) }
    }
    fn fixture() -> (Context,Vec<(Leaf,Coverage)>,Vec<Event>) {
        let (a,b,c,d) = (leaf(1,1,1),leaf(1,1,2),leaf(2,1,1),leaf(9,9,9));
        let ctx = Context {window_start:100,window_end:200,as_of:210,scope:vec![a,b,c,d]};
        let coverage = vec![(a,Coverage::ReportedPartial),(b,Coverage::ReportedPartial),
            (c,Coverage::ReportedPartial),(d,Coverage::Unknown)];
        let events = vec![event("1",a,b,Some("10"),Delivery::ReportedDelivered),
            event("2",b,c,Some("20"),Delivery::ReportedNotDelivered),
            event("3",c,a,None,Delivery::Unknown)];
        (ctx,coverage,events)
    }

    #[test]
    fn p3_small_fixture() {
        let (ctx,c,e) = fixture();
        let m = Mesh::build(&ctx,&c,&e).unwrap();
        let root = m.query(&prefix(&[]));
        assert_eq!((root.reported_partial_leaves,root.unknown_leaves,root.unscoped_leaves),(3,1,725));
        assert_eq!((root.internal.events,root.internal.known_amount_events,root.internal.unknown_amount_events),(3,2,1));
        assert_eq!(root.internal.known_amount_sum.to_string(),"30");
        assert_eq!((root.internal.reported_delivered,root.internal.reported_not_delivered,root.internal.unknown_delivery),(1,1,1));
        assert_eq!(root.incoming,Flow::default());
        assert_eq!(root.outgoing,Flow::default());
        let group = m.query(&prefix(&[1]));
        assert_eq!(group.internal.known_amount_sum.to_string(),"10");
        assert_eq!(group.outgoing.known_amount_sum.to_string(),"20");
        assert_eq!(group.incoming.unknown_amount_events,1);
        assert_eq!(group.known_reported_net(),"-20");
        assert_eq!(m.query(&prefix(&[9,9,9])).unknown_leaves,1);
        assert_eq!(m.query(&prefix(&[8,8,8])).unscoped_leaves,1);
        assert!(!group.complete() && !m.authority_granted() && !m.real_funds());
        assert_eq!(m.coverage_visits(),16);
        assert!(m.event_visits() <= 21);
    }

    #[test]
    fn invalid_reports_and_scope() {
        let (mut ctx,c,mut e) = fixture();
        e.push(e[0].clone());
        assert!(Mesh::build(&ctx,&c,&e).is_err());
        e.pop();
        e[0].observed_at=211;
        assert!(Mesh::build(&ctx,&c,&e).is_err());
        e[0].observed_at=160;
        e[0].payee=leaf(9,9,9);
        assert!(Mesh::build(&ctx,&c,&e).is_err());
        e[0].payee=leaf(1,1,2);
        ctx.scope.push(ctx.scope[0]);
        assert!(Mesh::build(&ctx,&c,&e).is_err());
    }

    #[test]
    fn full_scope_and_exact_totals() {
        let leaves: Vec<_> = (1..=9).flat_map(|a| (1..=9).flat_map(move |b| (1..=9).map(move |c|leaf(a,b,c)))).collect();
        let ctx=Context {window_start:100,window_end:200,as_of:210,scope:leaves.clone()};
        let c:Vec<_>=leaves.iter().map(|&x|(x,Coverage::ReportedPartial)).collect();
        let max="115792089237316195423570985008687907853269984665640564039457584007913129639935";
        let e:Vec<_>=(0..4096).map(|i|event(&format!("e-{i}"),leaves[0],leaves[728],Some(max),Delivery::Unknown)).collect();
        let m=Mesh::build(&ctx,&c,&e).unwrap();
        assert_eq!(m.allocated_nodes(),820);
        assert_eq!(m.query(&prefix(&[])).internal.events,4096);
        assert_eq!(m.query(&prefix(&[])).internal.known_amount_sum.to_string(),
            "474284397516047136454946754595585670566993857190463750305618264096412179005173760");
        assert_eq!(m.event_visits(),7*4096);
    }
}
