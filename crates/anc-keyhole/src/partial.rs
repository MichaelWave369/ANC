//! R5b: budgeted partial reports. Missing edges remain unknown.
use super::{Edge, Observation, MAX_BUDGET};
use anc_core::{Leaf, MAX_EVENTS, MAX_LEAVES};
use std::collections::BTreeSet;

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum Policy { Fixed, Random, Degree, Coverage, Frontier, Alternating, Continuity }

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct Request { pub pocket:Leaf, pub max_records:usize }

#[derive(Debug)]
pub struct PartialSelector {
    scope:BTreeSet<Leaf>, prior:BTreeSet<Edge>, order:Vec<Leaf>,
    policy:Policy, query_budget:usize, record_budget:usize,
    attempted:BTreeSet<Leaf>, recovered:BTreeSet<Edge>,
    pending:Option<Request>, records:usize, available:usize,
}
fn valid(scope:&BTreeSet<Leaf>,e:Edge)->bool{
    e.0!=e.1 && scope.contains(&e.0) && scope.contains(&e.1)
}
fn incident(e:Edge,p:Leaf)->bool{e.0==p||e.1==p}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum PriorState { Insufficient, LowAgreement, HighAgreement }

impl PartialSelector{
    /// Descriptive agreement among distinct returned edges, not a
    /// population estimate. Empty/unavailable reports are not negatives.
    pub fn prior_state(&self)->PriorState{
        if self.recovered.len()<3{return PriorState::Insufficient;}
        let matches=self.recovered.intersection(&self.prior).count();
        if 2*matches>=self.recovered.len(){PriorState::HighAgreement}
        else{PriorState::LowAgreement}
    }
    pub fn uses_exploration(&self)->bool{
        match self.policy{
            Policy::Alternating=>self.attempted.len()%2==0,
            Policy::Continuity=>self.attempted.len()%3==0 ||
                self.prior_state()!=PriorState::HighAgreement,
            _=>false,
        }
    }
    pub fn new(scope:&[Leaf],prior:&[Edge],order:&[Leaf],policy:Policy,
        query_budget:usize,record_budget:usize)->Result<Self,&'static str>{
        let s:BTreeSet<_>=scope.iter().copied().collect();
        let p:BTreeSet<_>=prior.iter().copied().collect();
        if s.is_empty()||s.len()!=scope.len()||s.len()>MAX_LEAVES||
            p.len()!=prior.len()||p.len()>MAX_EVENTS||prior.iter().any(|&e|!valid(&s,e))||
            order.len()!=s.len()||order.iter().copied().collect::<BTreeSet<_>>()!=s||
            query_budget>MAX_BUDGET||query_budget>s.len()||record_budget>MAX_EVENTS{
            return Err("invalid partial selector context");
        }
        Ok(Self{scope:s,prior:p,order:order.to_vec(),policy,query_budget,record_budget,
            attempted:BTreeSet::new(),recovered:BTreeSet::new(),pending:None,records:0,available:0})
    }
    pub fn next(&mut self)->Result<Option<Request>,&'static str>{
        if self.pending.is_some(){return Err("request outstanding");}
        if self.attempted.len()>=self.query_budget||self.records>=self.record_budget{return Ok(None);}
        let eligible=|p:&Leaf|!self.attempted.contains(p);
        let selected=if self.policy==Policy::Fixed{
            self.scope.iter().copied().find(eligible)
        }else if self.policy==Policy::Random||self.uses_exploration(){
            self.order.iter().copied().find(eligible)
        }else{
            // All adaptive policies use the same externally supplied tie
            // ordering, so mapping that ordering preserves equivariance.
            let mut best=None;
            for p in self.order.iter().copied().filter(eligible){
                let prior_degree=self.prior.iter().filter(|&&e|incident(e,p)).count();
                let uncovered=self.prior.iter().filter(|&&e|incident(e,p)&&!self.recovered.contains(&e)).count();
                // A partial reply never closes all unreturned incident edges.
                let frontier=self.recovered.iter().filter(|&&e|incident(e,p)).count();
                let score=match self.policy{
                    Policy::Degree=>prior_degree,
                    Policy::Coverage|Policy::Alternating|Policy::Continuity=>uncovered,
                    Policy::Frontier=>uncovered+frontier,
                    _=>unreachable!(),
                };
                if best.map_or(true,|(n,_)|score>n){best=Some((score,p));}
            }
            best.map(|(_,p)|p)
        };
        let pocket=selected.ok_or("no eligible pocket")?;
        let r=Request{pocket,max_records:3.min(self.record_budget-self.records)};
        self.attempted.insert(pocket);
        self.pending=Some(r);
        Ok(Some(r))
    }
    pub fn observe(&mut self,r:Request,reply:Observation)->Result<(),&'static str>{
        if self.pending!=Some(r){return Err("request mismatch");}
        if let Observation::Reported(edges)=reply{
            let distinct:BTreeSet<_>=edges.iter().copied().collect();
            if edges.len()>r.max_records||distinct.len()!=edges.len()||
                edges.iter().any(|&e|!valid(&self.scope,e)||!incident(e,r.pocket)){
                return Err("invalid partial disclosure");
            }
            self.records+=edges.len(); // duplicates across replies cost too
            self.recovered.extend(distinct);
            self.available+=1;
        }
        self.pending=None;
        Ok(())
    }
    pub fn attempts(&self)->usize{self.attempted.len()}
    pub fn available(&self)->usize{self.available}
    pub fn records(&self)->usize{self.records}
    pub fn recovered(&self)->&BTreeSet<Edge>{&self.recovered}
    pub fn authority_granted(&self)->bool{false}
}
#[cfg(test)]
mod tests{
    use super::*;
    fn p(i:u8)->Leaf{Leaf::new([1,1,i]).unwrap()}
    #[test]
    fn cap_and_duplicates_charge(){
        let scope=[p(1),p(2),p(3)];
        let mut s=PartialSelector::new(&scope,&[],&scope,Policy::Fixed,3,2).unwrap();
        let a=s.next().unwrap().unwrap();assert_eq!(a.max_records,2);
        s.observe(a,Observation::Reported(vec![(p(1),p(2))])).unwrap();
        let b=s.next().unwrap().unwrap();assert_eq!(b.max_records,1);
        assert!(s.observe(b,Observation::Reported(vec![(p(1),p(2)),(p(2),p(3))])).is_err());
        assert_eq!(s.records(),1);
        s.observe(b,Observation::Reported(vec![(p(1),p(2))])).unwrap();
        assert_eq!((s.records(),s.recovered().len(),s.attempts()),(2,1,2));
        assert_eq!(s.next().unwrap(),None);
    }
    #[test]
    fn partial_does_not_close_missing_edges(){
        let scope=[p(1),p(2),p(3)];
        let prior=[(p(1),p(2)),(p(1),p(3)),(p(2),p(1))];
        let mut s=PartialSelector::new(&scope,&prior,&scope,Policy::Coverage,3,6).unwrap();
        let a=s.next().unwrap().unwrap();assert_eq!(a.pocket,p(1));
        s.observe(a,Observation::Reported(vec![])).unwrap();
        let b=s.next().unwrap().unwrap();assert_eq!(b.pocket,p(2));
        s.observe(b,Observation::Unavailable).unwrap();
        assert_eq!((s.attempts(),s.available(),s.records()),(2,1,0));
        assert!(!s.authority_granted());
    }
    #[test]
    fn invalid_response_is_atomic(){
        let scope=[p(1),p(2),p(3)];
        let mut s=PartialSelector::new(&scope,&[],&scope,Policy::Fixed,1,3).unwrap();
        let a=s.next().unwrap().unwrap();
        assert!(s.next().is_err());
        assert!(s.observe(a,Observation::Reported(vec![(p(2),p(3))])).is_err());
        assert!(s.observe(Request{pocket:p(2),max_records:3},Observation::Unavailable).is_err());
        assert_eq!((s.records(),s.available(),s.recovered().len()),(0,0,0));
        s.observe(a,Observation::Unavailable).unwrap();
        assert_eq!(s.next().unwrap(),None);
    }
    #[test]
    fn continuity_distinct_evidence_and_empty_replies(){
        let scope=[p(1),p(2),p(3),p(4),p(5),p(6)];
        let prior=[(p(1),p(2)),(p(1),p(3)),(p(1),p(4)),(p(5),p(6)),(p(6),p(5))];
        let mut s=PartialSelector::new(&scope,&prior,&scope,Policy::Continuity,6,12).unwrap();
        assert_eq!(s.prior_state(),PriorState::Insufficient);
        let a=s.next().unwrap().unwrap();
        assert_eq!(a.pocket,p(1));
        s.observe(a,Observation::Reported(prior[..3].to_vec())).unwrap();
        assert_eq!(s.prior_state(),PriorState::HighAgreement);
        assert!(!s.uses_exploration());
        let b=s.next().unwrap().unwrap();
        assert_eq!(b.pocket,p(5));
        s.observe(b,Observation::Unavailable).unwrap();
        assert_eq!(s.prior_state(),PriorState::HighAgreement);
        let c=s.next().unwrap().unwrap();
        assert_eq!(c.pocket,p(6));
        s.observe(c,Observation::Reported(vec![(p(6),p(1)),(p(6),p(2)),(p(6),p(3))])).unwrap();
        assert_eq!(s.prior_state(),PriorState::HighAgreement); // exactly half
        assert!(s.uses_exploration()); // forced exploration at attempt index 3
        let d=s.next().unwrap().unwrap();
        assert_eq!(d.pocket,p(2));
        s.observe(d,Observation::Reported(vec![(p(2),p(3)),(p(1),p(2))])).unwrap();
        assert_eq!(s.prior_state(),PriorState::LowAgreement);
        assert!(s.uses_exploration());
    }
    #[test]
    fn agreement_abstains_on_repeated_single_edge(){
        let scope=[p(1),p(2),p(3),p(4)];
        let prior=[(p(1),p(2))];
        let mut s=PartialSelector::new(&scope,&prior,&scope,Policy::Continuity,4,8).unwrap();
        for _ in 0..2{
            let r=s.next().unwrap().unwrap();
            s.observe(r,Observation::Reported(prior.to_vec())).unwrap();
        }
        assert_eq!(s.records(),2);
        assert_eq!(s.recovered().len(),1);
        assert_eq!(s.prior_state(),PriorState::Insufficient);
        let r=s.next().unwrap().unwrap();
        s.observe(r,Observation::Reported(vec![])).unwrap();
        assert_eq!(s.prior_state(),PriorState::Insufficient);
    }
    #[test]
    fn zero_disclosure_budget(){
        let scope=[p(1),p(2)];
        let mut s=PartialSelector::new(&scope,&[],&scope,Policy::Frontier,2,0).unwrap();
        assert_eq!(s.next().unwrap(),None);
        assert!(PartialSelector::new(&scope,&[],&[p(1),p(1)],Policy::Coverage,2,1).is_err());
    }
}
