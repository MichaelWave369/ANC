"""S5b isolated, sequential reuse lab. Not a production cache or auth service."""
from __future__ import annotations
import hashlib
import json
import time
import statistics
from collections import OrderedDict
from dataclasses import asdict

from phios.mandala import AuthorityContext
from phios.services import anc_projection as svc
from validation.economic_mesh_p3 import fixture

PHIOS_PIN = "b85e3db7a2be3da10d9935f09cba98d557f13562"
ANC_BASE = "965e2c2681348de49c16fdd7ea6728449277da31"
FLAGS = ("authority_granted","evidence_verified","real_funds",
         "execution_authority","payment_authority")

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True,
                      allow_nan=False).encode("ascii")

def admission(authority,pin,wire,context,prefixes,backend):
    # Repeat admission independently on every request, before cache lookup.
    if type(authority) is not AuthorityContext or not authority.allows(svc.PERMISSION):
        raise PermissionError("projection admission required")
    selected=svc._selection(prefixes)
    if not all(authority.allows(svc.prefix_permission(p)) for p in selected):
        raise PermissionError("exact prefix admission required")
    if type(pin) is not svc.ProjectionInputPin:
        raise PermissionError("trusted input pin required")
    if type(backend) is not str or backend not in ("python","rust"):
        raise ValueError("explicit backend required")
    svc._bounded(wire,svc.MAX_WIRE)
    svc._bounded(context,svc.MAX_CONTEXT)
    if sha(wire)!=pin.wire_sha256 or sha(context)!=pin.context_sha256:
        raise PermissionError("input admission mismatch")
    return selected

class SessionLab:
    """One trusted host-owned session, one principal, no concurrent access.

    A new session/epoch or dependency revision requires a new instance.
    Never expose this class as an untrusted request endpoint.
    """
    def __init__(self, *, entries=9, byte_limit=262144, reuse=True):
        if type(entries) is not int or not 1<=entries<=27:
            raise ValueError("bounded entry count")
        if type(byte_limit) is not int or not 1<=byte_limit<=1048576:
            raise ValueError("bounded byte budget")
        if type(reuse) is not bool:raise ValueError("explicit reuse switch")
        self.entries=entries;self.byte_limit=byte_limit;self.reuse=reuse
        self.cache=OrderedDict();self.bytes=0
        self.calls=0;self.hits=0;self.evictions=0;self.denials=0

    def clear(self):
        self.cache.clear();self.bytes=0

    def request(self,*,authority,input_pin,wire,context,prefixes,backend):
        try:
            selected=admission(authority,input_pin,wire,context,prefixes,backend)
        except PermissionError:
            self.denials+=1
            raise
        # Exact raw input, exact normalized disclosure, entire authority
        # context and explicitly selected backend. Source labels are not
        # runtime attestation. Dependency replacement requires new session.
        key=sha(canonical(dict(wire=input_pin.wire_sha256,
            context=input_pin.context_sha256,prefixes=selected,backend=backend,
            ceiling=authority.ceiling,grants=authority.grants,
            anc=ANC_BASE,phios=PHIOS_PIN,contract=svc.SCHEMA)))
        if self.reuse and key in self.cache:
            raw,expected=self.cache.pop(key)
            self.bytes-=len(raw)
            if sha(raw)!=expected:raise RuntimeError("cached receipt corrupted")
            receipt=json.loads(raw)
            self._check(receipt,input_pin,selected,backend)
            self.cache[key]=(raw,expected);self.bytes+=len(raw)
            self.hits+=1
            return receipt
        self.calls+=1
        receipt=svc.project_observation(authority=authority,input_pin=input_pin,
            wire=wire,context=context,prefixes=selected,backend=backend)
        self._check(receipt,input_pin,selected,backend)
        raw=canonical(receipt)
        if self.reuse and len(raw)<=self.byte_limit:
            while len(self.cache)>=self.entries or self.bytes+len(raw)>self.byte_limit:
                _,(old,_)=self.cache.popitem(last=False)
                self.bytes-=len(old);self.evictions+=1
            self.cache[key]=(raw,sha(raw));self.bytes+=len(raw)
        return receipt

    @staticmethod
    def _check(receipt,pin,selected,backend):
        if (receipt["schema"]!=svc.SCHEMA or receipt["backend"]!=backend
                or receipt["reference_source_pin"]!=svc.SOURCE_PIN
                or receipt["wire_sha256"]!=pin.wire_sha256
                or receipt["context_sha256"]!=pin.context_sha256
                or receipt["selection_sha256"]!=sha(canonical(list(selected)))
                or receipt["report_sha256"]!=sha(canonical(receipt["report"]))
                or receipt["snapshot_digest"]!=receipt["report"]["snapshot_digest"]
                or receipt["promotion_status"]!="not_promoted"
                or any(receipt[k] is not False for k in FLAGS)):
            raise RuntimeError("receipt binding mismatch")
        svc._validate_report(receipt["report"],selected)

def args(seed,scoped,count,selected=("root",),backend="python"):
    wire,ctx=fixture(seed,scoped=scoped,count=count)
    context=canonical(asdict(ctx))
    grants=(svc.PERMISSION,*(svc.prefix_permission(p) for p in selected))
    return dict(authority=AuthorityContext(ceiling=grants,grants=grants),
        input_pin=svc.ProjectionInputPin(wire_sha256=sha(wire),context_sha256=sha(context)),
        wire=wire,context=context,prefixes=selected,backend=backend)

def controls():
    a=args(936,9,9);lab=SessionLab(entries=2);original=lab.request(**a)
    # Caller mutation cannot change stored bytes.
    original["report"]["prefixes"].clear()
    restored=lab.request(**a)
    assert restored["report"]["prefixes"] and lab.hits==1 and lab.calls==1
    for changed in (dict(authority=AuthorityContext()),dict(wire=a["wire"]+b" "),
                    dict(context=a["context"]+b" "),dict(prefixes=("root/1",))):
        try:lab.request(**(a|changed))
        except PermissionError:pass
        else:raise AssertionError("reuse bypassed admission")
    assert lab.denials==4 and lab.hits==1 and lab.calls==1
    extra=(*a["authority"].grants,"unrelated.permission")
    lab.request(**(a|dict(authority=AuthorityContext(ceiling=extra,grants=extra))))
    assert lab.calls==2
    lab.request(**args(369,9,9))
    assert lab.evictions==1 and len(lab.cache)==2
    lab.request(**a);assert lab.calls==4
    lab.clear();assert lab.bytes==0 and not lab.cache
    lab.request(**a);assert lab.calls==5
    # A different authorized dataset or selection cannot alias a prior result.
    lab.request(**args(936,9,9,("root/1",)));assert lab.calls==6
    tiny=SessionLab(byte_limit=1);tiny.request(**a);tiny.request(**a)
    assert tiny.calls==2 and tiny.hits==0 and tiny.bytes==0
    # Same exact data but incompatible backend selection is a miss.
    native=SessionLab();p=native.request(**a);r=native.request(**(a|dict(backend="rust")))
    assert p["report"]==r["report"] and native.calls==2 and native.hits==0
    native.request(**(a|dict(backend="rust")));assert native.hits==1
    # Malformed admitted input never creates a cache entry.
    bad=a|dict(wire=b"{}",input_pin=svc.ProjectionInputPin(
        wire_sha256=sha(b"{}"),context_sha256=sha(a["context"])))
    broken=SessionLab()
    for _ in range(2):
        try:broken.request(**bad)
        except ValueError:pass
        else:raise AssertionError("invalid input accepted")
    assert broken.calls==2 and not broken.cache
    # Corrupt internal bytes fail closed rather than returning them.
    corrupt=SessionLab();corrupt.request(**a)
    k=next(iter(corrupt.cache));raw,expected=corrupt.cache[k]
    corrupt.cache[k]=(raw[:-1]+b"x",expected)
    try:corrupt.request(**a)
    except RuntimeError:pass
    else:raise AssertionError("corrupt cache accepted")
    assert not corrupt.cache and corrupt.bytes==0
    return ["caller_mutation","fresh_permission","wire_pin","context_pin",
            "scope_denial","changed_authority","changed_dataset","lru_eviction",
            "session_clear","changed_selection","byte_budget","backend_isolation",
            "invalid_input_not_cached","corruption_rejected"]

def study():
    import _anc_native
    import inspect
    assert _anc_native.DEBUG_ASSERTIONS is False and inspect.isbuiltin(_anc_native.analyze_projection)
    checks=controls()
    rows=[]
    for scoped,count in ((9,9),(81,369),(729,4096)):
        for backend in ("python","rust"):
            a=args(936,scoped,count,backend=backend)
            b=args(369,scoped,count,backend=backend)
            # Same trace in both arms: high reuse, mixed and deliberately
            # no reuse (distinct normalized prefix grants).
            distinct=[args(936,scoped,count,(f"root/{i}",),backend)
                      for i in range(1,10)]
            for label,trace in (("repeat",[a]*9),("mixed",[a,b,a,b,a,b,a,b,a]),
                                ("unique",distinct)):
                samples={"baseline":[],"reuse":[]}
                receipts={}
                for i in range(4):
                    order=("baseline","reuse") if i%2==0 else ("reuse","baseline")
                    for arm in order:
                        lab=SessionLab(reuse=arm=="reuse")
                        start=time.perf_counter_ns()
                        out=[lab.request(**x) for x in trace]
                        elapsed=time.perf_counter_ns()-start
                        hashes=[sha(canonical(x)) for x in out]
                        if arm in receipts:assert hashes==receipts[arm]
                        receipts[arm]=hashes
                        samples[arm].append(dict(wall_ns=elapsed,calls=lab.calls,hits=lab.hits,
                                                 retained_serialized_bytes=lab.bytes))
                    assert receipts["baseline"]==receipts["reuse"]
                expected={"repeat":1,"mixed":2,"unique":9}[label]
                assert all(s["calls"]==9 and s["hits"]==0 for s in samples["baseline"])
                assert all(s["calls"]==expected and s["hits"]==9-expected for s in samples["reuse"])
                rows.append(dict(events=count,backend=backend,trace=label,
                    receipt_hashes=receipts["baseline"],samples=samples,
                    median_wall_ns={k:statistics.median(s["wall_ns"] for s in v)
                                    for k,v in samples.items()}))
    return dict(schema="phi369.anc.reuse.s5b.v1",phios_source_pin=PHIOS_PIN,
        anc_baseline=ANC_BASE,checks=checks,rows=rows,trace_executions=len(rows)*8,
        requests=len(rows)*8*9,authority_granted=False,evidence_verified=False,
        real_funds=False,network_execution=False,gpu_execution=False)

if __name__=="__main__":
    print(json.dumps(study(),sort_keys=True,indent=2))
