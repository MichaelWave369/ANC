"""R6c3 re-run existing replay cases plus claim-time and contention controls."""
from __future__ import annotations
import argparse
import json
import sqlite3
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
from anc.integrations.signed_evidence import DOMAIN,sign_evidence,verify_evidence,ReplayStore,TrustedKey
from tests.test_economic_contract import NOW,proposal,advisory

def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")

def run(binary):
    binary=str(binary.resolve());t=int(NOW.timestamp())
    k1=Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
    k2=Ed25519PrivateKey.from_private_bytes(bytes(range(32,64)))
    keys={"k1":k1,"k2":k2}
    p=proposal();p2={**p,"request_id":"other-request"}
    def sign(p=p,key_id="k1",nonce="a"*32,audience="agentora",issuer="anc"):
        a=advisory(p);a["risk"]["weakest_face_score"]=0.75;a["risk"]["anchor_integrity"]=0.9
        return sign_evidence(a,p,private_key=keys[key_id],issuer=issuer,key_id=key_id,
            audience=audience,nonce=nonce,issued_at=t,expires_at=t+20,now=NOW)
    def cfg(key_id="k1",audience="agentora",issuer="anc"):
        return dict(issuer=issuer,audience=audience,key_id=key_id,
            public_key=keys[key_id].public_key().public_bytes(Encoding.Raw,PublicFormat.Raw).hex(),
            not_before=t-60,not_after=t+60,now=t,revoked=False)
    def native(db,wire,p=p,config=None):
        with tempfile.TemporaryDirectory() as d:
            c=Path(d)/"trust.json";q=Path(d)/"proposal.json"
            c.write_bytes(canonical(cfg() if config is None else config));q.write_bytes(canonical(p))
            return subprocess.run([binary,"verify",str(db),str(c),str(q)],input=wire,
                capture_output=True,timeout=20,check=False)
    def init(db):
        r=subprocess.run([binary,"init",str(db)],capture_output=True,timeout=20,check=False)
        assert r.returncode==0,r.stderr
        assert json.loads(r.stdout)==dict(status="JOURNAL_INITIALIZED",authority_granted=False)
    def accepted(r):
        assert r.returncode==0,r.stderr
        v=json.loads(r.stdout)
        assert v["status"]=="ACCEPTED_LOCAL_EVIDENCE"
        assert v["replay_checked"] is True and v["authority_granted"] is False and v["real_funds"] is False
        return v
    def rejected(r,reason=None):
        assert r.returncode==2 and not r.stdout and r.stderr.startswith(b"REJECT:"),(r.returncode,r.stdout,r.stderr)
        if reason:assert r.stderr.strip()==b"REJECT: "+reason.encode(),r.stderr
    def count(db):
        with closing(sqlite3.connect(db)) as c:
            return c.execute("SELECT count(*) FROM anc_evidence_seen").fetchone()[0]
    def python(db,wire,p=p,key_id="k1",audience="agentora",issuer="anc"):
        store=ReplayStore(db)
        try:
            return verify_evidence(wire,p,trust={(issuer,key_id):TrustedKey(keys[key_id].public_key(),t-60,t+60)},
                expected_issuer=issuer,expected_audience=audience,replay=store,now=NOW)
        finally:store.close()
    def py_reject(*args,**kw):
        try:python(*args,**kw)
        except ValueError:return
        raise AssertionError("Python unexpectedly accepted replay")
    rows=[]
    def passed(name):rows.append(name)
    wire=sign()
    with tempfile.TemporaryDirectory() as d:
        base=Path(d)
        db=base/"missing.db"
        rejected(native(db,wire),"storage error");assert not db.exists();passed("no_implicit_create")
        init(db);assert count(db)==0
        v=accepted(native(db,wire));ref=python(base/"reference.db",wire)
        for field in ("issuer","key_id","audience","proposal_digest","nonce","posture","recommended_action","signal_count"):
            assert v[field]==getattr(ref,field),field
        passed("reference_receipt_fields")
        rejected(native(db,wire),"replay");assert count(db)==1;passed("reopen_replay")
        init(db);assert count(db)==1;rejected(native(db,wire),"replay");passed("explicit_init_preserves_history")
        rejected(native(db,sign(key_id="k2",nonce="b"*32),config=cfg("k2")),"replay")
        passed("proposal_replay_across_rotation")
        rejected(native(db,sign(p2,key_id="k2"),p2,cfg("k2")),"replay")
        passed("nonce_replay_across_rotation")
        rejected(native(db,sign(p2,audience="other"),p2,cfg(audience="other")),"replay")
        passed("nonce_replay_across_audience")
        accepted(native(db,sign(audience="other",nonce="c"*32),config=cfg(audience="other")))
        accepted(native(db,sign(issuer="other"),config=cfg(issuer="other")))
        assert count(db)==3;passed("independent_issuer_and_audience_domains")
        py_reject(db,wire);passed("native_then_python")
        db2=base/"python.db";python(db2,wire)
        rejected(native(db2,wire),"replay");assert count(db2)==1;passed("python_then_native")
        db3=base/"invalid.db";init(db3)
        env=json.loads(wire);env["body"]["advisory"]["risk"]["not_after"]="invalid"
        env["signature"]=k1.sign(DOMAIN+canonical(env["body"])).hex()
        rejected(native(db3,canonical(env)),"invalid evidence")
        bad=json.loads(wire);bad["signature"]="0"*128
        rejected(native(db3,canonical(bad)),"invalid evidence")
        rejected(native(db3,wire,config={**cfg(),"revoked":True}),"invalid evidence")
        rejected(native(db3,wire,p2),"invalid evidence")
        rejected(native(db3,wire,config={**cfg(),"now":t+20}),"invalid evidence")
        assert count(db3)==0;accepted(native(db3,wire));assert count(db3)==1
        passed("invalid_evidence_never_consumes")
        db4=base/"race.db";init(db4)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a,b=list(pool.map(lambda _:native(db4,wire),range(2)))
        assert sorted([a.returncode,b.returncode])==[0,2]
        accepted(a if a.returncode==0 else b)
        rejected(b if a.returncode==0 else a,"replay")
        assert count(db4)==1;passed("concurrent_native_processes")
        db5=base/"mixed-race.db";init(db5)
        def python_race():
            try:python(db5,wire);return True
            except ValueError:return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            a=pool.submit(native,db5,wire);b=pool.submit(python_race)
            r=a.result();py_ok=b.result()
        assert (r.returncode==0)!=py_ok
        if py_ok:rejected(r,"replay")
        else:accepted(r)
        assert count(db5)==1;passed("concurrent_python_native")
        weak=base/"weak.db"
        with closing(sqlite3.connect(weak)) as c:
            c.execute("CREATE TABLE anc_evidence_seen (issuer TEXT,nonce TEXT,audience TEXT,proposal_digest TEXT)")
            c.commit()
        rejected(native(weak,wire),"invalid journal");assert count(weak)==0
        passed("reject_weakened_schema")
        trigger=base/"trigger.db";init(trigger)
        with closing(sqlite3.connect(trigger)) as c:
            c.execute("CREATE TRIGGER skip_claim BEFORE INSERT ON anc_evidence_seen BEGIN SELECT RAISE(IGNORE); END")
            c.commit()
        rejected(native(trigger,wire),"invalid journal");assert count(trigger)==0
        passed("reject_journal_trigger")
        blank=base/"blank.db";sqlite3.connect(blank).close()
        rejected(native(blank,wire),"storage error");passed("missing_table_fails_closed")
        corrupt=base/"corrupt.db";corrupt.write_bytes(b"not a database")
        rejected(native(corrupt,wire),"storage error");passed("corrupt_storage_fails_closed")
        rejected(native(base,wire),"storage error");passed("directory_not_database")
        fresh=base/"fresh-clock.db";init(fresh)
        rejected(native(fresh,wire,config={**cfg(),"claim_now":t+20}),"invalid evidence")
        assert count(fresh)==0;passed("claim_time_expiry")
        rejected(native(fresh,wire,config={**cfg(),"claim_now":t-1}),"invalid evidence")
        assert count(fresh)==0;passed("claim_clock_regression")
        rejected(native(fresh,wire,config={**cfg(),"claim_now":None}),"invalid evidence")
        assert count(fresh)==0;passed("claim_clock_unavailable")
        accepted(native(fresh,wire,config={**cfg(),"claim_now":t+19}))
        assert count(fresh)==1;passed("claim_time_before_expiry")
        locked=base/"contended.db";init(locked)
        with closing(sqlite3.connect(locked,isolation_level=None)) as owner:
            owner.execute("BEGIN IMMEDIATE")
            try:
                rejected(native(locked,wire,config={**cfg(),"claim_now":t+1}),"storage error")
                assert owner.execute("SELECT count(*) FROM anc_evidence_seen").fetchone()[0]==0
            finally:
                owner.rollback()
        accepted(native(locked,wire,config={**cfg(),"claim_now":t+1}))
        assert count(locked)==1;passed("writer_contention_fails_closed_then_retry")
    return dict(schema="phi369.anc.replay.r6c3.v1",cases=rows,comparisons=len(rows),
        local_replay_checked=True,authority_granted=False,real_funds=False,
        profile="restricted-r6c1-utc-ascii",distributed_replay=False,rollback_protection=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--binary",type=Path,required=True)
    print(json.dumps(run(p.parse_args().binary),sort_keys=True,indent=2))
