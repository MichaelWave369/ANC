"""R6c1 restricted UTC semantics differential vectors (no native replay)."""
from __future__ import annotations
import argparse
import copy
import json
import subprocess
import tempfile
from datetime import timedelta
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
from anc.integrations.signed_evidence import DOMAIN,sign_evidence,verify_evidence,ReplayStore,TrustedKey
from tests.test_economic_contract import NOW,proposal,advisory

def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")

def run(binary):
    key=Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
    p=proposal();t=int(NOW.timestamp());a=advisory(p)
    a["risk"]["weakest_face_score"]=0.75;a["risk"]["anchor_integrity"]=0.9
    wire=sign_evidence(a,p,private_key=key,issuer="anc",key_id="k1",audience="agentora",
        nonce="a"*32,issued_at=t,expires_at=t+20,now=NOW)
    body=json.loads(wire)["body"]
    config=dict(issuer="anc",audience="agentora",key_id="k1",
        public_key=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw).hex(),
        not_before=t-60,not_after=t+60,now=t,revoked=False)
    def stamp(seconds):return (NOW+timedelta(seconds=seconds)).isoformat()
    def signed(b):return canonical({"body":b,"signature":key.sign(DOMAIN+canonical(b)).hex()})
    def reference(raw):
        store=ReplayStore(":memory:")
        try:
            return verify_evidence(raw,p,trust={("anc","k1"):TrustedKey(key.public_key(),t-60,t+60)},
                expected_issuer="anc",expected_audience="agentora",replay=store,now=NOW)
        except ValueError:return None
        finally:store.close()
    def invoke(raw):
        with tempfile.TemporaryDirectory() as d:
            c=Path(d)/"trust.json";q=Path(d)/"proposal.json"
            c.write_bytes(canonical(config));q.write_bytes(canonical(p))
            return subprocess.run([str(binary.resolve()),str(c),str(q)],input=raw,
                capture_output=True,timeout=15,check=False)
    rows=[]
    def compare(name,raw,expected,*,stricter=False):
        ref=reference(raw);r=invoke(raw)
        assert (ref is not None)==(expected or stricter),name
        if expected:
            assert r.returncode==0,(name,r.stderr)
            v=json.loads(r.stdout)
            assert v==dict(status="VALIDATED_ADVISORY_ONLY",proposal_digest=ref.proposal_digest,
                issuer=ref.issuer,audience=ref.audience,key_id=ref.key_id,nonce=ref.nonce,
                posture=ref.posture,recommended_action=ref.recommended_action,signal_count=ref.signal_count,
                full_verifier=False,replay_checked=False,authority_granted=False,real_funds=False),name
        else:assert r.returncode==2 and not r.stdout and r.stderr.startswith(b"REJECT:"),(name,r.stderr)
        rows.append(dict(case=name,native=expected,python=ref is not None))
    compare("valid",wire,True)
    compare("repeat_not_acceptance",wire,True)
    def risk_case(name,changes,expected,**kw):
        b=copy.deepcopy(body);b["advisory"]["risk"].update(changes)
        compare(name,signed(b),expected,**kw)
    for posture in ("safe","watch","degraded","hostile","quarantined"):
        risk_case("posture_"+posture,{"posture":posture},True)
    for action in ("allow","warn","redact","shadow","sandbox","quarantine","refuse","seal"):
        risk_case("action_"+action,{"recommended_action":action},True)
    for face in ("foundation","continuity","integrity","logic","memory","recovery",
                 "stability","observer","face_09","face_10","face_11","face_12"):
        risk_case("face_"+face,{"weakest_face":face},True)
    for name,changes in (
        ("unknown_posture",{"posture":"trusted"}),
        ("unknown_action",{"recommended_action":"pay"}),
        ("unknown_face",{"weakest_face":"face_13"}),
        ("expired",{"not_after":stamp(0)}),
        ("nested_shorter",{"not_after":stamp(19)}),
        ("future_observed",{"observed_at":stamp(6)}),
        ("observed_after_issuance",{"observed_at":stamp(1.5)}),
        ("lifetime_too_long",{"observed_at":stamp(-100),"not_after":stamp(30)}),
        ("invalid_calendar",{"not_after":"2026-02-30T00:00:00Z"}),
        ("naive",{"not_after":"2026-11-27T19:00:30"}),
        ("invalid_time",{"not_after":"invalid"}),
        ("reversed_interval",{"observed_at":stamp(30),"not_after":stamp(20)})):
        risk_case(name,changes,False)
    risk_case("exact_issue_skew",{"observed_at":stamp(1)},True)
    risk_case("exact_nested_expiry",{"not_after":stamp(20)},True)
    risk_case("exact_max_ttl",{"observed_at":stamp(-100),"not_after":stamp(20)},True)
    risk_case("fraction",{"observed_at":stamp(.5)},True)
    risk_case("utc_z",{"not_after":stamp(30).replace("+00:00","Z")},True)
    risk_case("alternate_offset",{"not_after":(NOW+timedelta(seconds=30)).astimezone(
        __import__("datetime").timezone(timedelta(hours=1))).isoformat()},False,stricter=True)
    return dict(schema="phi369.anc.evidence.r6c1.v1",rows=rows,comparisons=len(rows),
        replay_checked=False,full_verifier=False,authority_granted=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--binary",type=Path,required=True)
    print(json.dumps(run(p.parse_args().binary),sort_keys=True,indent=2))
