#![forbid(unsafe_code)]
//! R6c2: local durable one-use acceptance of restricted ANC evidence.
//! Not a payment idempotency service, distributed ledger or authority grant.
use anc_evidence::{Trust,semantics::{validate,ValidatedAdvisory}};
use rusqlite::{params,Connection,OpenFlags,TransactionBehavior};
use std::{path::Path,time::Duration};

const TABLE:&str="CREATE TABLE anc_evidence_seen (
    issuer TEXT NOT NULL, nonce TEXT NOT NULL,
    audience TEXT NOT NULL, proposal_digest TEXT NOT NULL,
    PRIMARY KEY (issuer, nonce),
    UNIQUE (issuer, audience, proposal_digest)
)";
const INIT:&str="CREATE TABLE IF NOT EXISTS anc_evidence_seen (
    issuer TEXT NOT NULL, nonce TEXT NOT NULL,
    audience TEXT NOT NULL, proposal_digest TEXT NOT NULL,
    PRIMARY KEY (issuer, nonce),
    UNIQUE (issuer, audience, proposal_digest)
)";

#[derive(Debug)]
pub enum Error{
    InvalidEvidence(&'static str),
    InvalidJournal,
    Replay,
    Storage(rusqlite::Error),
}
impl From<rusqlite::Error> for Error{
    fn from(e:rusqlite::Error)->Self{Self::Storage(e)}
}

#[derive(Debug)]
pub struct AcceptedEvidence{advisory:ValidatedAdvisory}
impl AcceptedEvidence{
    pub fn advisory(&self)->&ValidatedAdvisory{&self.advisory}
    pub fn replay_checked(&self)->bool{true}
    pub fn authority_granted(&self)->bool{false}
    pub fn real_funds(&self)->bool{false}
}

pub struct Journal{db:Connection}

// Strictly accept the known Python/Rust table definition. This is not
// a migration or a general SQLite schema compatibility check.
fn normalized(s:&str)->String{
    s.chars().filter(|c|!c.is_ascii_whitespace()).map(|c|c.to_ascii_lowercase()).collect()
}
fn check_schema(db:&Connection)->Result<(),Error>{
    let sql:String=db.query_row(
        "SELECT sql FROM main.sqlite_schema WHERE type='table' AND name='anc_evidence_seen'",
        [],|r|r.get(0))?;
    if normalized(&sql)!=normalized(TABLE){return Err(Error::InvalidJournal);}
    let triggers:i64=db.query_row(
        "SELECT count(*) FROM main.sqlite_schema WHERE type='trigger' AND tbl_name='anc_evidence_seen'",
        [],|r|r.get(0))?;
    if triggers!=0{return Err(Error::InvalidJournal);}
    Ok(())
}
fn check_durability(db:&Connection)->Result<(),Error>{
    let mode:String=db.query_row("PRAGMA main.journal_mode",[],|r|r.get(0))?;
    let synchronous:i64=db.query_row("PRAGMA main.synchronous",[],|r|r.get(0))?;
    if !matches!(mode.as_str(),"delete"|"truncate"|"persist"|"wal")||synchronous<2{
        return Err(Error::InvalidJournal);
    }
    Ok(())
}
fn connection(path:&Path,create:bool)->Result<Connection,Error>{
    // No in-memory fallback, URI parameters or implicit creation at acceptance.
    if path.as_os_str().is_empty()||path==Path::new(":memory:"){return Err(Error::InvalidJournal);}
    let mut flags=OpenFlags::SQLITE_OPEN_READ_WRITE|OpenFlags::SQLITE_OPEN_NO_MUTEX;
    if create{flags|=OpenFlags::SQLITE_OPEN_CREATE;}
    let db=Connection::open_with_flags(path,flags)?;
    db.busy_timeout(Duration::from_secs(5))?;
    db.pragma_update(None,"synchronous","FULL")?;
    check_durability(&db)?;
    Ok(db)
}
impl Journal{
    /// Explicit trusted setup only. Never call automatically after failure.
    /// An existing compatible Python journal is preserved.
    pub fn initialize(path:&Path)->Result<(),Error>{
        let mut db=connection(path,true)?;
        let tx=db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(INIT)?;
        check_schema(&tx)?;
        tx.commit()?;
        Ok(())
    }
    /// A missing file or incompatible schema is an error, not a reset.
    pub fn open_existing(path:&Path)->Result<Self,Error>{
        let db=connection(path,false)?;
        check_schema(&db)?;
        Ok(Self{db})
    }
    /// Validate exact immutable wire + independent proposal and trust first.
    /// Return only after a successful durable local transaction. The clock
    /// is the caller's captured instant, not resampled during lock waits.
    pub fn accept(&mut self,wire:&[u8],proposal:&[u8],trust:&Trust<'_>)
        ->Result<AcceptedEvidence,Error>{
        // Legacy captured-clock fixture API. Use accept_with_clock for a
        // fresh trusted time sample after writer lock acquisition.
        self.accept_with_clock(wire,proposal,trust,||Ok(trust.now))
    }
    /// Validate once before locking, then revalidate with an independently
    /// sampled integer UTC clock while holding the writer lock.
    /// The callback must be trusted, bounded, and non-reentrant. This is
    /// a claim-time check, not a guarantee at a later execution/commit time.
    pub fn accept_with_clock<F>(&mut self,wire:&[u8],proposal:&[u8],trust:&Trust<'_>,clock:F)
        ->Result<AcceptedEvidence,Error>
    where F:FnOnce()->Result<u64,&'static str>{
        validate(wire,proposal,trust).map_err(Error::InvalidEvidence)?;
        let tx=self.db.transaction_with_behavior(TransactionBehavior::Immediate)?;
        check_schema(&tx)?;
        check_durability(&tx)?;
        let now=clock().map_err(Error::InvalidEvidence)?;
        if now<trust.now{return Err(Error::InvalidEvidence("clock regressed"));}
        let fresh=Trust{issuer:trust.issuer,audience:trust.audience,key_id:trust.key_id,
            public_key:trust.public_key,not_before:trust.not_before,not_after:trust.not_after,
            revoked:trust.revoked,now};
        let advisory=validate(wire,proposal,&fresh).map_err(Error::InvalidEvidence)?;
        let b=advisory.binding();
        match tx.execute(
            "INSERT INTO main.anc_evidence_seen (issuer,nonce,audience,proposal_digest) VALUES (?1,?2,?3,?4)",
            params![b.issuer(),b.nonce(),b.audience(),b.proposal_digest()]){
            Ok(1)=>{},
            Ok(_)=>return Err(Error::InvalidJournal),
            Err(rusqlite::Error::SqliteFailure(e,_))
                if matches!(e.extended_code,1555|2067)=>return Err(Error::Replay),
            Err(e)=>return Err(Error::Storage(e)),
        }
        tx.commit()?;
        Ok(AcceptedEvidence{advisory})
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn rejects_unsafe_durability_settings(){
        let db=Connection::open_in_memory().unwrap();
        db.pragma_update(None,"synchronous","FULL").unwrap();
        assert!(matches!(check_durability(&db),Err(Error::InvalidJournal)));
    }
    #[test]
    fn rejects_ephemeral_paths(){
        assert!(matches!(Journal::open_existing(Path::new(":memory:")),Err(Error::InvalidJournal)));
        assert!(matches!(Journal::initialize(Path::new("")),Err(Error::InvalidJournal)));
    }
}
