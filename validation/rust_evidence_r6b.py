"""R6b binding vectors, with explicit incomplete-verification controls."""
from __future__ import annotations
import argparse
import copy
import json
import subprocess
import tempfile
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
from anc.integrations.signed_evidence import DOMAIN,sign_evidence,verify_evidence,ReplayStore,TrustedKey
from tests.test_economic_contract import NOW,proposal,advisory

def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")

def run(binary):
    k=Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
    other=Ed25519PrivateKey.from_private_bytes(bytes(range(32,64)))
    pk=lambda x:x.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw).hex()
    p=proposal();t=int(NOW.timestamp())
    a=advisory(p)
    # Restricted interoperable decimal profile, actual R4 signer/contract.
    a["risk"]["weakest_face_score"]=0.75
    a["risk"]["anchor_integrity"]=0.9
    wire=sign_evidence(a,p,private_key=k,issuer="anc",key_id="k1",audience="agentora",
        nonce="a"*32,issued_at=t,expires_at=t+20,now=NOW)
    body=json.loads(wire)["body"]
    config=dict(issuer="anc",audience="agentora",key_id="k1",public_key=pk(k),
                not_before=t-60,not_after=t+60,now=t,revoked=False)
    def resign(b,key=k):
        return canonical({"body":b,"signature":key.sign(DOMAIN+canonical(b)).hex()})
    def invoke(raw,*,prop=p,trust=config,accept=False):
        with tempfile.TemporaryDirectory() as d:
            cp=Path(d)/"trust.json";pp=Path(d)/"proposal.json"
            cp.write_bytes(canonical(trust));pp.write_bytes(prop if isinstance(prop,bytes) else canonical(prop))
            r=subprocess.run([str(binary.resolve()),str(cp),str(pp)],input=raw,
                capture_output=True,timeout=15,check=False)
        if accept:
            assert r.returncode==0,r.stderr
            v=json.loads(r.stdout)
            assert v==dict(status="BOUND_SIGNATURE_ONLY",proposal_digest=a["proposal_digest"],
                issuer="anc",audience="agentora",key_id="k1",nonce="a"*32,full_verifier=False,
                replay_checked=False,authority_granted=False,real_funds=False),v
        else:assert r.returncode==2 and not r.stdout and r.stderr.startswith(b"REJECT:"),r.stderr
    store=ReplayStore(":memory:")
    try:
        v=verify_evidence(wire,p,trust={("anc","k1"):TrustedKey(k.public_key(),t-60,t+60)},
            expected_issuer="anc",expected_audience="agentora",replay=store,now=NOW)
        assert v.authority_granted is False
    finally:store.close()
    invoke(wire,accept=True)
    # Repetition is intentionally not acceptance/replay protection yet.
    invoke(wire,accept=True)
    cases=[]
    def reject(name,raw=wire,**kw):
        invoke(raw,**kw);cases.append(name)
    for field,value in (("issuer","other"),("audience","other"),("key_id","other"),
                        ("nonce","bad"),("issued_at",t+1),("expires_at",t+121)):
        b=copy.deepcopy(body);b[field]=value;reject(field,resign(b))
    for field,value in (("revoked",True),("public_key",pk(other)),("not_before",t+1),
                        ("not_after",t+19),("now",t+20)):
        reject("trust_"+field,trust={**config,field:value})
    for field,value in (("amount_atomic","1"),("payee","other"),("expires_at",t+1),
                        ("amount_atomic","0"),("amount_atomic",str(2**256))):
        reject("proposal_"+field+"_"+value,prop={**p,field:value})
    for layer,field,value in (("advisory","authority_granted",True),("advisory","proposal_digest","b"*64),
            ("risk","authority_granted",True),("risk","request_id","b"*64),("risk","scope","post_service"),
            ("risk","signal_count",True),("risk","anchor_integrity",2)):
        b=copy.deepcopy(body);target=b["advisory"] if layer=="advisory" else b["advisory"]["risk"]
        target[field]=value;reject(layer+"_"+field,resign(b))
    reject("whitespace",b" "+wire)
    reject("duplicate_key",wire.replace(b'{"body":',b'{"signature":"bad","body":',1))
    reject("unknown_envelope",canonical({**json.loads(wire),"extra":1}))
    reject("wrong_signature",resign(body,other))
    reject("noncanonical_proposal",prop=b" "+canonical(p))
    # Validly bound but invalid nested time/posture: Python full verifier
    # must reject; R6b must never claim it performed these checks.
    b=copy.deepcopy(body);b["advisory"]["risk"]["not_after"]="invalid"
    partial=resign(b);invoke(partial,accept=True)
    store=ReplayStore(":memory:")
    try:
        try:verify_evidence(partial,p,trust={("anc","k1"):TrustedKey(k.public_key(),t-60,t+60)},
            expected_issuer="anc",expected_audience="agentora",replay=store,now=NOW)
        except ValueError:pass
        else:raise AssertionError("Python accepted invalid nested timestamp")
    finally:store.close()
    return dict(schema="phi369.anc.evidence.r6b.v1",rejections=cases,
        positive=["valid_binding","repeat_signature_only","invalid_nested_time_binding_only"],
        full_verifier=False,replay_checked=False,authority_granted=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--binary",type=Path,required=True)
    print(json.dumps(run(p.parse_args().binary),sort_keys=True,indent=2))
