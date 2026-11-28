"""Cross-language R4 body-signature vectors; NOT full verifier parity."""
from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
from anc.integrations.signed_evidence import DOMAIN,sign_evidence,verify_evidence,ReplayStore,TrustedKey
from tests.test_economic_contract import NOW,proposal,advisory

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")

def run(binary):
    # Public deterministic TEST keys only; never use these for real signing.
    key=Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
    other=Ed25519PrivateKey.from_private_bytes(bytes(range(32,64)))
    pub=lambda k:k.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    pk=pub(key);p=proposal();t=int(NOW.timestamp())
    wire=sign_evidence(advisory(p),p,private_key=key,issuer="anc",key_id="k1",
        audience="agentora",nonce="a"*32,issued_at=t,expires_at=t+20,now=NOW)
    env=json.loads(wire);body=canonical(env["body"]);sig=bytes.fromhex(env["signature"])
    store=ReplayStore(":memory:")
    try:
        result=verify_evidence(wire,p,trust={("anc","k1"):TrustedKey(key.public_key(),t-60,t+60)},
            expected_issuer="anc",expected_audience="agentora",replay=store,now=NOW)
        assert result.authority_granted is False
    finally:store.close()
    def invoke(b,k,s,accepted):
        r=subprocess.run([str(binary.resolve()),k.hex(),s.hex()],input=b,
            capture_output=True,timeout=10,check=False)
        if accepted:
            assert r.returncode==0 and r.stdout.strip()==b"SIGNATURE_ONLY authority_granted=false",r.stderr
        else:assert r.returncode==2 and not r.stdout and r.stderr.startswith(b"REJECT:"),r.stderr
    invoke(body,pk,sig,True)
    bad=bytearray(sig);bad[0]^=1
    cases=[
        ("modified_body",body+b" ",pk,sig),
        ("modified_signature",body,pk,bytes(bad)),
        ("wrong_key",body,pub(other),sig),
        ("wrong_domain",body,pk,key.sign(b"other\\x00"+body)),
        ("missing_domain",body,pk,key.sign(body)),
        ("short_key",body,pk[:-1],sig),
        ("short_signature",body,pk,sig[:-1]),
        ("zero_signature",body,pk,bytes(64)),
        ("weak_key",body,bytes([1])+bytes(31),sig),
        ("empty_body",b"",pk,key.sign(DOMAIN)),
        ("oversized",b"x"*16385,pk,key.sign(DOMAIN+b"x"*16385)),
        ("non_ascii",bytes([255]),pk,key.sign(DOMAIN+bytes([255]))),
    ]
    for _,b,k,s in cases:invoke(b,k,s,False)
    # Intentionally valid crypto over invalid evidence: primitive must not
    # advertise full validation. Python's complete verifier rejects it.
    arbitrary=b"{}";arbitrary_sig=key.sign(DOMAIN+arbitrary)
    invoke(arbitrary,pk,arbitrary_sig,True)
    store=ReplayStore(":memory:")
    try:
        try:verify_evidence(canonical({"body":{},"signature":arbitrary_sig.hex()}),p,
            trust={("anc","k1"):TrustedKey(key.public_key(),t-60,t+60)},
            expected_issuer="anc",expected_audience="agentora",replay=store,now=NOW)
        except ValueError:pass
        else:raise AssertionError("invalid evidence unexpectedly accepted")
    finally:store.close()
    return dict(schema="phi369.anc.signature.r6a.v1",positive=["python_r4_body","signature_only_invalid_evidence"],
        rejected=[x[0] for x in cases],authority_granted=False,full_verifier=False,
        replay_checked_by_rust=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--binary",type=Path,required=True)
    print(json.dumps(run(p.parse_args().binary),sort_keys=True,indent=2))
