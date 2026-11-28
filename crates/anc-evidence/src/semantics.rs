//! Nested signed advisory semantics. Replay is deliberately not consumed.
use super::{bind,parse,s,t,BoundSignature,Trust,MAX_TIME};
const MICROS:u64=1_000_000;

#[derive(Debug)]
pub struct ValidatedAdvisory{
    binding:BoundSignature,
    posture:String,
    action:String,
    signal_count:u64,
}
impl ValidatedAdvisory{
    pub fn binding(&self)->&BoundSignature{&self.binding}
    pub fn posture(&self)->&str{&self.posture}
    pub fn recommended_action(&self)->&str{&self.action}
    pub fn signal_count(&self)->u64{self.signal_count}
    pub fn full_verifier(&self)->bool{false}
    pub fn replay_checked(&self)->bool{false}
    pub fn authority_granted(&self)->bool{false}
}

// Restricted, explicitly UTC ISO profile. Accept exactly YYYY-MM-DDTHH:MM:SS
// with optional 1..6 decimal places, followed by Z or +00:00.
// Python's more permissive ISO parser is not the native contract.
fn utc_micros(value:&str)->Result<u64,&'static str>{
    let base=value.strip_suffix("+00:00").or_else(||value.strip_suffix('Z'))
        .ok_or("explicit UTC required")?;
    let (date,fraction)=match base.split_once('.'){
        Some((d,f))=>{
            if f.is_empty()||f.len()>6||!f.bytes().all(|b|b.is_ascii_digit()){
                return Err("invalid fractional seconds");
            }
            let n=f.parse::<u64>().map_err(|_|"invalid fraction")?;
            (d,n*10u64.pow(6-f.len() as u32))
        },
        None=>(base,0),
    };
    let b=date.as_bytes();
    if b.len()!=19||!b.is_ascii()||b[4]!=b'-'||b[7]!=b'-'||b[10]!=b'T'||b[13]!=b':'||b[16]!=b':'{
        return Err("invalid timestamp shape");
    }
    let number=|lo:usize,hi:usize|->Result<u64,&'static str>{
        if !b[lo..hi].iter().all(u8::is_ascii_digit){return Err("invalid timestamp digits");}
        date[lo..hi].parse().map_err(|_|"invalid timestamp number")
    };
    let y=number(0,4)?;let m=number(5,7)?;let d=number(8,10)?;
    let h=number(11,13)?;let min=number(14,16)?;let sec=number(17,19)?;
    if !(1970..=9999).contains(&y)||!(1..=12).contains(&m)||h>=24||min>=60||sec>=60{
        return Err("timestamp out of range");
    }
    let leap=|yr:u64|yr%4==0&&(yr%100!=0||yr%400==0);
    let days=[31,if leap(y){29}else{28},31,30,31,30,31,31,30,31,30,31];
    if d==0||d>days[(m-1) as usize]{return Err("invalid calendar day");}
    let before=|yr:u64|{let n=yr-1;365*n+n/4-n/100+n/400};
    let elapsed=before(y)-before(1970)+days[..(m-1) as usize].iter().sum::<u64>()+d-1;
    let epoch=elapsed*86400+h*3600+min*60+sec;
    if epoch>MAX_TIME{return Err("timestamp overflow");}
    Ok(epoch*MICROS+fraction)
}

/// Reuse binding validation before reading nested semantics from the same
/// immutable wire. Success is not durable acceptance: no replay journal.
pub fn validate(wire:&[u8],proposal:&[u8],trust:&Trust<'_>)->Result<ValidatedAdvisory,&'static str>{
    let binding=bind(wire,proposal,trust)?;
    let env=parse(wire)?;
    let body=&env["body"];
    let risk=&body["advisory"]["risk"];
    let posture=s(&risk["posture"])?;
    let action=s(&risk["recommended_action"])?;
    let face=s(&risk["weakest_face"])?;
    if !matches!(posture,"safe"|"watch"|"degraded"|"hostile"|"quarantined"){
        return Err("invalid posture");
    }
    if !matches!(action,"allow"|"warn"|"redact"|"shadow"|"sandbox"|"quarantine"|"refuse"|"seal"){
        return Err("invalid recommended action");
    }
    if !matches!(face,"foundation"|"continuity"|"integrity"|"logic"|"memory"|"recovery"|
        "stability"|"observer"|"face_09"|"face_10"|"face_11"|"face_12"){
        return Err("invalid face");
    }
    let observed=utc_micros(s(&risk["observed_at"])?)?;
    let expires=utc_micros(s(&risk["not_after"])?)?;
    let now=trust.now*MICROS;
    let issued=t(&body["issued_at"])?*MICROS;
    let signed_end=t(&body["expires_at"])?*MICROS;
    if expires<=observed||expires-observed>120*MICROS||observed>now+5*MICROS||
        now>=expires||observed>issued+MICROS||signed_end>expires{
        return Err("invalid nested validity interval");
    }
    Ok(ValidatedAdvisory{binding,posture:posture.into(),action:action.into(),
        signal_count:risk["signal_count"].as_u64().ok_or("invalid signal count")?})
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn utc_calendar_boundaries(){
        assert_eq!(utc_micros("1970-01-01T00:00:00Z"),Ok(0));
        assert_eq!(utc_micros("1970-01-01T00:00:00.1+00:00"),Ok(100000));
        assert_eq!(utc_micros("2000-02-29T00:00:00Z"),Ok(951782400000000));
        assert_eq!(utc_micros("9999-12-31T23:59:59Z"),Ok(MAX_TIME*MICROS));
        for bad in ["1900-01-01T00:00:00Z","2100-02-29T00:00:00Z",
            "2026-04-31T00:00:00Z","2026-01-01T24:00:00Z",
            "2026-01-01T00:00:60Z","2026-01-01T00:00:00.1234567Z",
            "2026-01-01T00:00:00+01:00","2026-01-01T00:00:00",
            "2026-01-01T00:00:00.Z","2026-01-01T00:00:0aZ"]{
            assert!(utc_micros(bad).is_err(),"{bad}");
        }
    }
}
