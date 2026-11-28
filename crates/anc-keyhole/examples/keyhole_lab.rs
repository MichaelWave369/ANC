#![forbid(unsafe_code)]
//! Trusted synthetic fixture harness. Hidden target stays here, not in Selector.
use anc_core::Leaf;
use anc_keyhole::{Edge,Observation,Selector,Strategy};
use std::collections::BTreeSet;
use std::io::{self,Read};

fn p(s:&str)->Result<Leaf,&'static str>{
    let i=s.parse::<u8>().map_err(|_|"bad pocket")?;
    if !(1..=18).contains(&i){return Err("outside fixture scope");}
    Leaf::new([1,(i-1)/9+1,(i-1)%9+1])
}
fn id(l:Leaf)->String{
    let path=l.ancestors()[3].to_string();
    let bytes=path.as_bytes();
    (((bytes[7]-b'1')*9)+(bytes[9]-b'0')).to_string()
}
fn run(input:&str)->Result<String,&'static str>{
    let scope:Vec<_>=(1..=18).map(|i|p(&i.to_string())).collect::<Result<_,_>>()?;
    let mut prior=Vec::new();let mut hidden=BTreeSet::<Edge>::new();
    let mut unavailable=BTreeSet::new();let mut order=Vec::new();
    for line in input.lines(){
        let parts:Vec<_>=line.split_ascii_whitespace().collect();
        match parts.as_slice(){
            ["P",a,b]=>prior.push((p(a)?,p(b)?)),
            ["T",a,b]=>{let e=(p(a)?,p(b)?);if e.0==e.1||!hidden.insert(e){return Err("bad target edge");}},
            ["U",a]=>{if !unavailable.insert(p(a)?){return Err("duplicate unavailable");}},
            ["R",a]=>order.push(p(a)?),
            _=>return Err("bad fixture row"),
        }
    }
    let mut out=String::new();
    for budget in [3,6,9]{
        for (name,strategy) in [("fixed",Strategy::Fixed),("random",Strategy::RandomOrder),
            ("degree",Strategy::Degree),("keyhole",Strategy::Keyhole)]{
            let mut s=Selector::new(&scope,&prior,&order,strategy,budget)?;
            let mut picks=Vec::new();
            while let Some(leaf)=s.next()?{
                picks.push(id(leaf));
                let response=if unavailable.contains(&leaf){Observation::Unavailable}
                    else{Observation::Reported(hidden.iter().copied().filter(|&(a,b)|a==leaf||b==leaf).collect())};
                s.observe(leaf,response)?;
            }
            if !s.recovered().is_subset(&hidden)||s.authority_granted(){return Err("invalid result");}
            out.push_str(&format!("{name}\t{budget}\t{}\t{}\t{}\t{}\t{}\n",
                picks.join(","),s.attempts(),s.available(),s.recovered().len(),s.duplicate_reports()));
        }
    }
    Ok(out)
}
fn main(){
    let mut b=String::new();
    let result=io::stdin().lock().take(65537).read_to_string(&mut b).map_err(|_|"read failed")
        .and_then(|_|if b.len()>65536{Err("too large")}else{run(&b)});
    match result{Ok(out)=>print!("{out}"),Err(e)=>{eprintln!("REJECT: {e}");std::process::exit(2);}}
}
