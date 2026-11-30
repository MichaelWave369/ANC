"""R5: actual PhiMemory9 governed metadata receipt reuse, synthetic store only.

No source content, token arrays, model state, personal memory or real identity
is stored. Fixture metadata commitments are derived from public R4 results.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import tempfile

MEMORY_PIN="d6e5ab1bead458d9af37636d2e81782bf4314276"
REPORT_SHA="c2c3cee0c2f32a2fa0206a31dcae6d56f565cf86737c24d8a4480c2d0a99ef16"
SOURCE_PIN="1b0833692aa48f87c566a23044aa944ab0f17832"
GRAPH_SHA="126fa6bc7f1e8a08bc38a2ce3f37a9dd301f95347bcd76e6ad26afd6f10fc77c"
STREAM_PIN="a9ca0c9c77585b8b5e01f629a718dbf41456e125"
ARMS={
    "lexical":("edd6857a64f575b51c0833c522f19f0c8deee778f98faa86b59bfbe24cc3e414","b05a33816a5c616f57ad2f894e9a1c75f196600aa9ff59efaea9affdeaa418d0",53243),
    "observed_full":("f4bd6ba42a67d5763ed87f5c0acbf682410fecd3aa69bdf2fb3aa1b5db54f468","4ed1cecbef4d03d8391107cadaa0165b72a44fc5bfe1cfe254902c4f973ab5cf",26430),
    "test_keyhole_9":("e9ddceaa75c57aaf8631938860988018ab84ce1523a6e33a76e2f72a3bc09351","472a5236bf481b8e660b68e789844d17d62a91cb4de2412632942f84c6bcf902",4056),
}

def binding(arm):
    packed,tokens,count=ARMS[arm]
    return dict(schema="phi369.anc.semantic-receipt-fixture.r5.v1",arm=arm,
        report_sha256=REPORT_SHA,source_commit=SOURCE_PIN,graph_sha256=GRAPH_SHA,
        stream_commit=STREAM_PIN,tokenizer="cl100k_base",tokenizer_version="0.12.0",
        packed_sha256=packed,token_ids_sha256=tokens,token_count=count,
        scanner_source_commit=None)

def key(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),
        ensure_ascii=True,allow_nan=False).encode("ascii")).hexdigest()

def require_binding(expected,actual):
    if expected!=actual or key(expected)!=key(actual):
        raise PermissionError("context evidence binding mismatch")

def exercise(arm):
    from phimemory9.living_contract import Context,LocalIdentity,MemoryToken
    from phimemory9.living_store import LivingStore
    from phimemory9.living_transport import pack,admit,verify_receipt
    expected=binding(arm);digest=key(expected)
    # Fixed public fixture keys, deliberately not real credentials.
    owner=LocalIdentity("fixture:owner",b"o"*32)
    sender=LocalIdentity("fixture:sender",b"s"*32)
    dest=LocalIdentity("fixture:destination",b"d"*32)
    gid="fixture:gene:"+digest
    scope=Context("harbor-r5","anc","research",("research",),dest.principal_id)
    checks={}
    def denied(name,call):
        try:call()
        except PermissionError:checks[name]=True
        else:raise AssertionError("expected denial: "+name)
    with tempfile.TemporaryDirectory(prefix="anc-semantic-r5-") as tmp:
        root=Path(tmp);db=root/"main.db";guard=root/"guard.db"
        with LivingStore.create(db,guard,owner) as store:
            store.register_identity(sender);store.register_identity(dest)
            policy=store.set_policy(1)
            metadata=dict(gene_id=gid,project="harbor-r5",privacy="public",
                consent="ask_first",repair="clean",confidence="high",claim="fact",
                source_refs=["fixture:binding:"+digest],activate=["research"],suppress=[])
            store.add_gene(gid,"Synthetic context binding "+digest,metadata,
                MemoryToken("fixture:token:"+digest,"synthetic","fixture:harbor-r5",digest,SOURCE_PIN))
            denied("missing_consent",lambda:pack(store,[gid],sender,dest,scope,now=100,
                expires_at=190,expected_policy=policy))
            consent=store.grant(gid,sender,scope,"transfer",now=100,expires_at=200)
            packet=pack(store,[gid],sender,dest,scope,now=110,expires_at=190,expected_policy=policy)
            first=admit(store,packet,sender,dest,now=111)
            if not verify_receipt(first,dest,packet=packet):raise AssertionError("receipt authentication")
            if first["body"]["authority"]!="NONE":raise AssertionError("authority escalation")
            if admit(store,packet,sender,dest,now=112)!=first:raise AssertionError("same-session receipt mismatch")
            checks["same_session_receipt_reuse"]=True
            other=pack(store,[gid],sender,dest,scope,now=113,expires_at=190,expected_policy=policy)
            fresh=admit(store,other,sender,dest,now=114)
            if fresh==first or verify_receipt(first,dest,packet=other):raise AssertionError("fresh packet confused with cached receipt")
            checks["fresh_packet_is_distinct"]=True
        # No raw source content was handed to the fixture store.
        with LivingStore.open(db,guard,owner) as store:
            if admit(store,packet,sender,dest,now=115)!=first:raise AssertionError("restart receipt mismatch")
            checks["restart_receipt_reuse"]=True
            require_binding(expected,binding(arm))
            for field,value in (("source_commit","0"*40),("graph_sha256","0"*64),
                                ("packed_sha256","0"*64),("token_ids_sha256","0"*64),
                                ("tokenizer","different"),("token_count",0)):
                denied("binding_"+field,lambda:require_binding(expected,dict(expected,**{field:value})))
            denied("expired_packet",lambda:admit(store,packet,sender,dest,now=190))
            denied("future_dated_cached_receipt",lambda:admit(store,packet,sender,dest,now=110))
            tampered=copy.deepcopy(packet);tampered["body"]["purpose"]="changed"
            denied("tampered_packet",lambda:admit(store,tampered,sender,dest,now=116))
            store.withdraw_consent(consent.consent_id)
            denied("withdrawn_consent",lambda:admit(store,packet,sender,dest,now=117))
        with LivingStore.open(db,guard,owner) as store:
            denied("withdrawal_survives_restart",lambda:admit(store,packet,sender,dest,now=118))
            store.grant(gid,sender,scope,"transfer",now=120,expires_at=200)
            newer=pack(store,[gid],sender,dest,scope,now=121,expires_at=190,expected_policy=policy)
            admit(store,newer,sender,dest,now=122)
            policy2=store.set_policy(2)
            denied("stale_policy",lambda:admit(store,newer,sender,dest,now=123))
            store.grant(gid,sender,scope,"transfer",now=124,expires_at=200)
            newest=pack(store,[gid],sender,dest,scope,now=125,expires_at=190,expected_policy=policy2)
            admit(store,newest,sender,dest,now=126)
            store.repair(gid,"revoke")
            denied("revoked_gene",lambda:admit(store,newest,sender,dest,now=127))
        with LivingStore.open(db,guard,owner) as store:
            denied("revocation_survives_restart",lambda:admit(store,newest,sender,dest,now=128))
    return dict(arm=arm,binding_sha256=digest,fixture_checks=checks,checks_passed=len(checks),
        token_count=expected["token_count"],receipt_authority="NONE")

def run():
    results=[exercise(arm) for arm in ARMS]
    return dict(schema="phi369.anc.semantic-memory-r5.v1",phimemory9_source_pin=MEMORY_PIN,
        r4_report_sha256=REPORT_SHA,results=results,checks_passed=sum(r["checks_passed"] for r in results),
        synthetic_fixture=True,scanner_source_commit=None,source_revision_match_verified=False,
        context_payload_cached=False,tokenization_skipped=False,model_state_cached=False,
        execution_authorized=False,authorization_granted=False,model_execution=False,gpu_execution=False)

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,indent=2))
