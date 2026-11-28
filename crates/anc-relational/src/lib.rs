#![forbid(unsafe_code)]
//! R4a / P4a: directed relational observations, not identity or fraud proof.
use anc_core::{Leaf, Total};
use anc_pocket_mesh::{Context, Coverage, Event, Mesh};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Junction {
    pub reports: usize,
    pub unknown_amounts: usize,
    pub known_sum: Total,
    times: Vec<u64>,
}

impl Junction {
    pub fn occurrence_times(&self)->&[u64]{&self.times}
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Structure {
    pub scoped_vertices: usize,
    pub unknown_vertices: usize,
    pub directed_edges: usize,
    pub reports: usize,
    pub reciprocal_pairs: usize,
    pub weak_component_sizes: Vec<usize>,
    pub strong_component_sizes: Vec<usize>,
    pub vertices_in_directed_cycles: usize,
}

#[derive(Debug)]
pub struct Graph {
    scope: BTreeSet<Leaf>,
    unknown: usize,
    edges: BTreeMap<(Leaf,Leaf), Junction>,
}

fn reachable(start: Leaf, adj: &BTreeMap<Leaf,Vec<Leaf>>) -> BTreeSet<Leaf> {
    let mut seen = BTreeSet::new();
    let mut stack = vec![start];
    while let Some(v) = stack.pop() {
        if seen.insert(v) {
            if let Some(next) = adj.get(&v) { stack.extend(next.iter().copied()); }
        }
    }
    seen
}

impl Graph {
    /// Revalidate typed reports against independent context before analysis.
    pub fn build(ctx: &Context, coverage: &[(Leaf,Coverage)], events: &[Event])
        -> Result<Self,&'static str>
    {
        Mesh::build(ctx,coverage,events)?;
        let mut graph = Self {
            scope:ctx.scope.iter().copied().collect(),
            unknown:coverage.iter().filter(|(_,s)| *s==Coverage::Unknown).count(),
            edges:BTreeMap::new(),
        };
        for e in events {
            let j = graph.edges.entry((e.payer,e.payee)).or_default();
            j.reports += 1;
            j.times.push(e.occurred_at);
            match e.amount {
                Some(a)=>j.known_sum=j.known_sum.checked_add(a.total()).ok_or("junction overflow")?,
                None=>j.unknown_amounts+=1,
            }
        }
        for j in graph.edges.values_mut() { j.times.sort_unstable(); }
        Ok(graph)
    }

    pub fn junction(&self, a:Leaf,b:Leaf)->Option<&Junction>{
        self.edges.get(&(a,b))
    }

    /// Deterministic iteration over observed directed edges.
    pub fn junctions(&self)->impl Iterator<Item=(&(Leaf,Leaf),&Junction)>{
        self.edges.iter()
    }

    /// Weak and strong components of observed edges. Isolated scoped
    /// vertices include unknown coverage; no inference of actual isolation.
    pub fn structure(&self)->Structure{
        let mut forward:BTreeMap<Leaf,Vec<Leaf>>=BTreeMap::new();
        let mut reverse=forward.clone();
        let mut undirected=forward.clone();
        for &(a,b) in self.edges.keys(){
            forward.entry(a).or_default().push(b);
            reverse.entry(b).or_default().push(a);
            undirected.entry(a).or_default().push(b);
            undirected.entry(b).or_default().push(a);
        }
        let mut weak_left=self.scope.clone();
        let mut weak=Vec::new();
        while let Some(&v)=weak_left.iter().next(){
            let group=reachable(v,&undirected);
            weak_left.retain(|x|!group.contains(x));
            weak.push(group.len());
        }
        let mut strong_left=self.scope.clone();
        let mut strong=Vec::new();
        while let Some(&v)=strong_left.iter().next(){
            let out=reachable(v,&forward);
            let back=reachable(v,&reverse);
            let group:BTreeSet<_>=out.intersection(&back).copied().collect();
            strong_left.retain(|x|!group.contains(x));
            strong.push(group.len());
        }
        weak.sort_unstable();
        strong.sort_unstable();
        Structure{
            scoped_vertices:self.scope.len(),unknown_vertices:self.unknown,
            directed_edges:self.edges.len(),reports:self.edges.values().map(|j|j.reports).sum(),
            reciprocal_pairs:self.edges.keys().filter(|&&(a,b)|a<b && self.edges.contains_key(&(b,a))).count(),
            vertices_in_directed_cycles:strong.iter().filter(|&&n|n>1).sum(),
            weak_component_sizes:weak,strong_component_sizes:strong,
        }
    }

    /// A strictly time-ordered reported a->b->c->a witness for this
    /// specified orientation, not exhaustive cycle enumeration or proof
    /// that money moved. Equal timestamps are insufficient for ordering.
    /// Returns None for missing edges or no ordered witness in the snapshot.
    pub fn triangle_witness(&self,a:Leaf,b:Leaf,c:Leaf)->Result<Option<[u64;3]>,&'static str>{
        if a==b || b==c || c==a || ![a,b,c].iter().all(|x|self.scope.contains(x)){
            return Err("three distinct scoped leaves required");
        }
        let (Some(ab),Some(bc),Some(ca))=(self.junction(a,b),self.junction(b,c),self.junction(c,a))
            else{return Ok(None);};
        let Some(&t1)=ab.times.first() else{return Ok(None);};
        let Some(&t2)=bc.times.get(bc.times.partition_point(|&t|t<=t1)) else{return Ok(None);};
        let Some(&t3)=ca.times.get(ca.times.partition_point(|&t|t<=t2)) else{return Ok(None);};
        Ok(Some([t1,t2,t3]))
    }
    pub fn authority_granted(&self)->bool{false}
    pub fn real_funds(&self)->bool{false}
}

#[cfg(test)]
mod tests{
    use super::*;
    use anc_core::Amount;
    use anc_pocket_mesh::Delivery;

    fn leaf(n:u8)->Leaf{Leaf::new([1,1,n]).unwrap()}
    fn event(i:usize,a:Leaf,b:Leaf,t:u64)->Event{
        Event{id:format!("e-{i}"),payer:a,payee:b,occurred_at:t,observed_at:t+1,
            amount:Some(Amount::parse("100").unwrap()),delivery:Delivery::ReportedDelivered,
            source_ref:"fixture".into(),source_digest:"a".repeat(64)}
    }
    fn graph(pairs:&[(u8,u8)], relabel:[u8;6])->Graph{
        let scope:Vec<_>=relabel.into_iter().map(leaf).collect();
        let ctx=Context{window_start:100,window_end:200,as_of:210,scope:scope.clone()};
        let cov:Vec<_>=scope.iter().map(|&x|(x,Coverage::ReportedPartial)).collect();
        let events:Vec<_>=pairs.iter().enumerate().map(|(i,&(a,b))|
            event(i,leaf(relabel[(a-1) as usize]),leaf(relabel[(b-1) as usize]),100+i as u64)).collect();
        Graph::build(&ctx,&cov,&events).unwrap()
    }
    const RING:[(u8,u8);6]=[(1,2),(2,3),(3,4),(4,5),(5,6),(6,1)];
    const TRI:[(u8,u8);6]=[(1,2),(2,3),(3,1),(4,5),(5,6),(6,4)];

    #[test]
    fn equal_totals_different_structure(){
        let a=graph(&RING,[1,2,3,4,5,6]).structure();
        let b=graph(&TRI,[1,2,3,4,5,6]).structure();
        assert_eq!((a.scoped_vertices,a.directed_edges,a.reports),(6,6,6));
        assert_eq!((a.scoped_vertices,a.directed_edges,a.reports),(b.scoped_vertices,b.directed_edges,b.reports));
        assert_eq!(a.strong_component_sizes,vec![6]);
        assert_eq!(b.strong_component_sizes,vec![3,3]);
        assert_eq!(a.weak_component_sizes,vec![6]);
        assert_eq!(b.weak_component_sizes,vec![3,3]);
        assert_eq!(a.vertices_in_directed_cycles,6);
        assert_eq!(b.vertices_in_directed_cycles,6);
    }

    #[test]
    fn invariant_under_renaming(){
        for pairs in [&RING[..],&TRI[..]]{
            assert_eq!(graph(pairs,[1,2,3,4,5,6]).structure(),
                graph(pairs,[6,3,1,5,2,4]).structure());
        }
    }
    #[test]
    fn temporal_order_not_static_cycle(){
        let a=graph(&TRI,[1,2,3,4,5,6]);
        assert_eq!(a.triangle_witness(leaf(1),leaf(2),leaf(3)).unwrap(),Some([100,101,102]));
        let reversed=[(3,1),(2,3),(1,2),(4,5),(5,6),(6,4)];
        let b=graph(&reversed,[1,2,3,4,5,6]);
        assert_eq!(a.structure(),b.structure());
        assert_eq!(b.triangle_witness(leaf(1),leaf(2),leaf(3)).unwrap(),None);
        assert!(a.triangle_witness(leaf(1),leaf(1),leaf(3)).is_err());
    }

    #[test]
    fn unknown_and_reciprocal_reports(){
        let (a,b,c)=(leaf(1),leaf(2),leaf(3));
        let ctx=Context{window_start:100,window_end:200,as_of:210,scope:vec![a,b,c]};
        let cov=[(a,Coverage::ReportedPartial),(b,Coverage::ReportedPartial),(c,Coverage::Unknown)];
        let mut events=vec![event(1,a,b,101),event(2,b,a,102),event(3,a,b,103)];
        events[2].amount=None;
        let g=Graph::build(&ctx,&cov,&events).unwrap();
        let s=g.structure();
        assert_eq!(s.unknown_vertices,1);
        assert_eq!(s.reciprocal_pairs,1);
        assert_eq!(s.strong_component_sizes,vec![1,2]);
        assert_eq!(s.vertices_in_directed_cycles,2);
        let j=g.junction(a,b).unwrap();
        assert_eq!((j.reports,j.unknown_amounts),(2,1));
        assert_eq!(j.known_sum.to_string(),"100");
        assert!(!g.authority_granted()&&!g.real_funds());
        events[2].payee=c;
        assert!(Graph::build(&ctx,&cov,&events).is_err());
    }

    #[test]
    fn same_timestamp_is_not_temporal_order(){
        let (a,b,c)=(leaf(1),leaf(2),leaf(3));
        let ctx=Context{window_start:100,window_end:200,as_of:210,scope:vec![a,b,c]};
        let cov=[(a,Coverage::ReportedPartial),(b,Coverage::ReportedPartial),(c,Coverage::ReportedPartial)];
        let events=[event(0,a,b,101),event(1,b,c,101),event(2,c,a,102)];
        let g=Graph::build(&ctx,&cov,&events).unwrap();
        assert_eq!(g.structure().vertices_in_directed_cycles,3);
        assert_eq!(g.triangle_witness(a,b,c).unwrap(),None);
    }
}
