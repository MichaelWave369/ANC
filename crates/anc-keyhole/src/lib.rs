#![forbid(unsafe_code)]
//! R5a: bounded selection of synthetic pocket observations.
//! No source access, economic authority, or inference of intent.
use anc_core::{Leaf, MAX_LEAVES, MAX_EVENTS};
use std::collections::BTreeSet;

pub type Edge = (Leaf, Leaf);
pub const MAX_BUDGET: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy { Fixed, RandomOrder, Degree, Keyhole }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Observation {
    Unavailable,
    Reported(Vec<Edge>),
}

#[derive(Debug)]
pub struct Selector {
    scope: BTreeSet<Leaf>,
    prior: BTreeSet<Edge>,
    random_order: Vec<Leaf>,
    strategy: Strategy,
    budget: usize,
    attempted: BTreeSet<Leaf>,
    available: BTreeSet<Leaf>,
    recovered: BTreeSet<Edge>,
    pending: Option<Leaf>,
    duplicate_reports: usize,
}

fn incident(e: Edge, p: Leaf) -> bool { e.0 == p || e.1 == p }

fn valid_edge(scope: &BTreeSet<Leaf>, e: Edge) -> bool {
    e.0 != e.1 && scope.contains(&e.0) && scope.contains(&e.1)
}

impl Selector {
    /// The prior graph is a fixed earlier observation, not hidden target data.
    /// Random order must be supplied as a permutation of the exact scope.
    pub fn new(scope: &[Leaf], prior: &[Edge], random_order: &[Leaf],
        strategy: Strategy, budget: usize) -> Result<Self, &'static str> {
        if scope.is_empty() || scope.len() > MAX_LEAVES || prior.len() > MAX_EVENTS
            || budget > MAX_BUDGET || budget > scope.len()
            || random_order.len() != scope.len() {
            return Err("invalid scope, prior or budget");
        }
        let scope_set: BTreeSet<_> = scope.iter().copied().collect();
        let prior_set: BTreeSet<_> = prior.iter().copied().collect();
        if scope_set.len() != scope.len() || prior_set.len() != prior.len()
            || random_order.iter().copied().collect::<BTreeSet<_>>() != scope_set
            || prior.iter().any(|&e| !valid_edge(&scope_set,e)) {
            return Err("invalid graph or random permutation");
        }
        Ok(Self { scope:scope_set,prior:prior_set,random_order:random_order.to_vec(),
            strategy,budget,attempted:BTreeSet::new(),available:BTreeSet::new(),
            recovered:BTreeSet::new(),pending:None,duplicate_reports:0 })
    }

    /// Issue at most one outstanding observation request. Charge on request,
    /// including unavailable observations; never retry a pocket in this run.
    pub fn next(&mut self) -> Result<Option<Leaf>, &'static str> {
        if self.pending.is_some() { return Err("observation outstanding"); }
        if self.attempted.len() >= self.budget { return Ok(None); }
        let eligible = |p:&Leaf| !self.attempted.contains(p);
        let selected = match self.strategy {
            Strategy::Fixed => self.scope.iter().copied().find(eligible),
            Strategy::RandomOrder => self.random_order.iter().copied().find(eligible),
            Strategy::Degree | Strategy::Keyhole => {
                // Deterministic tie break: smallest pocket address.
                let mut best: Option<(usize,Leaf)> = None;
                for p in self.scope.iter().copied().filter(eligible) {
                    let degree=self.prior.iter().filter(|&&e|incident(e,p)).count();
                    let score=if self.strategy==Strategy::Degree { degree } else {
                        // Prior edges not already recovered and not already
                        // inspected at an AVAILABLE endpoint. Unavailable
                        // requests do not exclude the opposite endpoint.
                        let unresolved=self.prior.iter().filter(|&&e|
                            incident(e,p) && !self.recovered.contains(&e)
                            && !self.available.contains(&e.0)
                            && !self.available.contains(&e.1)).count();
                        // Frontier is an observed target edge with a candidate
                        // endpoint. It is a heuristic cue, not new evidence.
                        let frontier=self.recovered.iter().filter(|&&e|incident(e,p)).count();
                        unresolved + frontier
                    };
                    if best.map_or(true,|(s,_)|score>s){best=Some((score,p));}
                }
                best.map(|(_,p)|p)
            }
        };
        let p=selected.ok_or("no eligible pocket")?;
        self.attempted.insert(p);
        self.pending=Some(p);
        Ok(Some(p))
    }

    /// Validate a response before any mutation. Only the pending pocket's
    /// incident edges may be disclosed; no whole hidden graph input exists.
    /// A malformed response leaves the request outstanding and charged.
    pub fn observe(&mut self,p:Leaf,observation:Observation)->Result<(),&'static str>{
        if self.pending!=Some(p){return Err("response does not match pending pocket");}
        if let Observation::Reported(edges)=observation{
            if edges.len()>MAX_EVENTS{return Err("response too large");}
            let distinct:BTreeSet<_>=edges.iter().copied().collect();
            if distinct.len()!=edges.len() || edges.iter().any(|&e|
                !valid_edge(&self.scope,e)||!incident(e,p)){
                return Err("invalid incident response");
            }
            let new=distinct.difference(&self.recovered).count();
            if self.recovered.len()+new>MAX_EVENTS{return Err("recovered edge limit");}
            self.duplicate_reports+=distinct.len()-new;
            self.recovered.extend(distinct);
            self.available.insert(p);
        }
        self.pending=None;
        Ok(())
    }

    pub fn attempts(&self)->usize{self.attempted.len()}
    pub fn available(&self)->usize{self.available.len()}
    pub fn recovered(&self)->&BTreeSet<Edge>{&self.recovered}
    pub fn duplicate_reports(&self)->usize{self.duplicate_reports}
    pub fn authority_granted(&self)->bool{false}
}

#[cfg(test)]
mod tests{
    use super::*;
    fn p(i:u8)->Leaf{Leaf::new([1,1,i]).unwrap()}
    #[test]
    fn budget_and_pending_response(){
        let scope=[p(1),p(2),p(3)];
        let mut s=Selector::new(&scope,&[],&scope,Strategy::Fixed,2).unwrap();
        assert_eq!(s.next().unwrap(),Some(p(1)));
        assert!(s.next().is_err());
        assert!(s.observe(p(2),Observation::Unavailable).is_err());
        assert_eq!(s.attempts(),1);
        s.observe(p(1),Observation::Unavailable).unwrap();
        assert_eq!(s.next().unwrap(),Some(p(2)));
        s.observe(p(2),Observation::Reported(vec![])).unwrap();
        assert_eq!(s.next().unwrap(),None);
        assert_eq!((s.attempts(),s.available()),(2,1));
        assert!(!s.authority_granted());
    }
    #[test]
    fn reject_nonincident_and_duplicate_atomically(){
        let scope=[p(1),p(2),p(3)];
        let mut s=Selector::new(&scope,&[],&scope,Strategy::Fixed,1).unwrap();
        s.next().unwrap();
        for edges in [vec![(p(2),p(3))],vec![(p(1),p(2));2],vec![(p(1),p(1))],vec![(p(1),p(9))]]{
            assert!(s.observe(p(1),Observation::Reported(edges)).is_err());
            assert!(s.recovered().is_empty());
            assert_eq!(s.available(),0);
        }
        s.observe(p(1),Observation::Reported(vec![(p(1),p(2))])).unwrap();
        assert_eq!(s.recovered().len(),1);
    }
    #[test]
    fn exact_duplicate_across_endpoints_counted_once(){
        let scope=[p(1),p(2)];
        let mut s=Selector::new(&scope,&[],&scope,Strategy::Fixed,2).unwrap();
        for x in scope{
            assert_eq!(s.next().unwrap(),Some(x));
            s.observe(x,Observation::Reported(vec![(p(1),p(2))])).unwrap();
        }
        assert_eq!(s.recovered().len(),1);
        assert_eq!(s.duplicate_reports(),1);
    }
    #[test]
    fn keyhole_uses_only_revealed_evidence(){
        let scope=[p(1),p(2),p(3),p(4)];
        let prior=[(p(1),p(2)),(p(1),p(3)),(p(3),p(4))];
        let mut a=Selector::new(&scope,&prior,&scope,Strategy::Keyhole,2).unwrap();
        let mut b=Selector::new(&scope,&prior,&scope,Strategy::Keyhole,2).unwrap();
        assert_eq!(a.next().unwrap(),Some(p(1)));
        assert_eq!(b.next().unwrap(),Some(p(1)));
        a.observe(p(1),Observation::Reported(vec![(p(1),p(2))])).unwrap();
        b.observe(p(1),Observation::Reported(vec![(p(1),p(3))])).unwrap();
        assert_eq!(a.next().unwrap(),Some(p(2)));
        assert_eq!(b.next().unwrap(),Some(p(3)));
    }
    #[test]
    fn unavailable_does_not_close_prior_edge(){
        let scope=[p(1),p(2),p(3)];
        let prior=[(p(1),p(3))];
        let mut s=Selector::new(&scope,&prior,&scope,Strategy::Keyhole,2).unwrap();
        assert_eq!(s.next().unwrap(),Some(p(1)));
        s.observe(p(1),Observation::Unavailable).unwrap();
        assert_eq!(s.next().unwrap(),Some(p(3)));
    }
    #[test]
    fn invalid_construction(){
        let scope=[p(1),p(2)];
        assert!(Selector::new(&scope,&[],&scope,Strategy::Fixed,3).is_err());
        assert!(Selector::new(&scope,&[],&[p(1),p(1)],Strategy::Fixed,1).is_err());
        assert!(Selector::new(&scope,&[(p(1),p(3))],&scope,Strategy::Fixed,1).is_err());
        let mut s=Selector::new(&scope,&[],&scope,Strategy::Fixed,0).unwrap();
        assert_eq!(s.next().unwrap(),None);
    }
}

/// Partial-disclosure experiment, independent of the frozen R5a selector.
pub mod partial;
