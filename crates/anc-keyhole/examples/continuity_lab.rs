#![forbid(unsafe_code)]
use anc_core::Leaf;
use anc_keyhole::{Edge,Observation};
use anc_keyhole::partial::{PartialSelector,Policy,PriorState};
use std::collections::{BTreeMap,BTreeSet};
use std::io::{self,Read};
fn p(s:&str)->Result<Leaf,&'static str>{
    let n=s.parse::<u8>().map_err(|_|"bad pocket")?;
    if !(1..=18).contains(&n){return Err("invalid pocket");}
    Leaf::new([1,(n-1)/9+1,(n-1)%9+1])
}
fn id(l:Leaf)->String{
    let s=l.ancestors()[3].to_string();let b=s.as_bytes();
    (((b[7]-b'1')*9)+(b[9]-b'0')).to_string()
}
fn run(input:&str)->Result<String,&'static str>{
    let scope:Vec<_>=(1..=18).map(|n|p(&n.to_string())).collect::<Result<_,_>>()?;
    let mut prior=Vec::new();let mut target=BTreeSet::<Edge>::new();
    let mut order=Vec::new();let mut unavailable=BTreeSet::new();
    // Each disclosed candidate edge is attached to its incident pocket.
    // Harness receives potential reports, not the selector.
    let mut partial:BTreeMap<Leaf,Vec<Edge>>=BTreeMap::new();
    for line in input.lines(){
        let f:Vec<_>=line.split_ascii_whitespace().collect();
        match f.as_slice(){
            ["P",a,b]=>prior.push((p(a)?,p(b)?)),
            ["T",a,b]=>{let e=(p(a)?,p(b)?);if e.0==e.1||!target.insert(e){return Err("invalid target");}},
            ["R",a]=>order.push(p(a)?),
            ["U",a]=>{if !unavailable.insert(p(a)?){return Err("duplicate unavailable");}},
            ["V",s,a,b]=>partial.entry(p(s)?).or_default().push((p(a)?,p(b)?)),
            _=>return Err("bad fixture row"),
        }
    }
    for (&s,edges) in &partial{
        if edges.iter().any(|e|!target.contains(e)||(e.0!=s&&e.1!=s))||
            edges.iter().copied().collect::<BTreeSet<_>>().len()!=edges.len(){return Err("invalid fixture disclosure");}
    }
    let mut out=String::new();
    for budget in [3,6,9]{
        for (name,policy) in [("fixed",Policy::Fixed),("random",Policy::Random),
            ("degree",Policy::Degree),("coverage",Policy::Coverage),("frontier",Policy::Frontier),
            ("alternating",Policy::Alternating),("continuity",Policy::Continuity)]{
            let mut s=PartialSelector::new(&scope,&prior,&order,policy,budget,budget*2)?;
            let mut picks=Vec::new();let mut modes=Vec::new();
            let mut states=Vec::new();
            loop{
                let exploration=s.uses_exploration();
                let state=match s.prior_state(){PriorState::Insufficient=>"insufficient",PriorState::LowAgreement=>"low",PriorState::HighAgreement=>"high"};
                let Some(r)=s.next()? else{break;};
                modes.push(if exploration{"explore"}else{"base"});
                states.push(state);
                picks.push(id(r.pocket));
                let reply=if unavailable.contains(&r.pocket){Observation::Unavailable}
                    else{Observation::Reported(partial.get(&r.pocket).into_iter().flatten().take(r.max_records).copied().collect())};
                s.observe(r,reply)?;
            }
            if !s.recovered().is_subset(&target)||s.authority_granted(){return Err("invalid result");}
            out.push_str(&format!("{name}\t{budget}\t{}\t{}\t{}\t{}\t{}\n",
                picks.join(","),s.attempts(),s.available(),s.records(),s.recovered().len()));
            out.pop();
            out.push_str(&format!("\t{}\t{}\n",modes.join(","),states.join(",")));
        }
    }
    Ok(out)
}
fn main(){
    let mut b=String::new();
    let result=io::stdin().lock().take(65537).read_to_string(&mut b).map_err(|_|"read failed")
        .and_then(|_|if b.len()>65536{Err("too large")}else{run(&b)});
    match result{Ok(v)=>print!("{v}"),Err(e)=>{eprintln!("REJECT: {e}");std::process::exit(2);}}
}
