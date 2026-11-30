"""R3: bounded context selection on an already available dependency graph.

Keyhole-inspired policy, not a port of anc-keyhole's Rust partial-report
selector. Graph metadata is fully available to every arm. No scanner queries,
model inference, execution, or claim of complete real dependency coverage.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import json
import hashlib
from validation.semantic_graph_r2 import load, validate, canonical, MAX_BYTES
from validation.semantic_context_r1 import inventory, PIN, TARGETS

POLICIES=("breadth_first","locality","test_keyhole")
NODE_BUDGETS=(3,6,9,18,27)
BYTE_BUDGETS=(16384,32768,65536,98304)
MAX_SOURCE_BYTES=16*1024*1024

def test_named(n):
    return n["name"].split(".")[-1].startswith("test_")

def test_candidate(n):
    return n["test"] or test_named(n)

def prepare(observation, rows):
    validated=validate(observation)
    g=observation["graph"]
    nodes={n["id"]:n for n in g["nodes"]}
    root=next(i for i,n in nodes.items() if n["address"]==g["focus"])
    reverse=defaultdict(set)
    edges=set(map(tuple,g["edges"]))
    for caller,callee in edges:reverse[callee].add(caller)
    files={n["file"] for n in nodes.values()}
    if any(p not in rows or type(rows[p]) is not bytes for p in files):
        raise ValueError("missing local source bytes")
    costs={p:len(rows[p]) for p in files}
    if sum(costs.values())>MAX_SOURCE_BYTES:
        raise ValueError("source byte budget")
    # Independent fixed-point reference, not the frontier policy itself.
    reachable={root}
    while True:
        nxt=reachable|{a for a,b in edges if b in reachable}
        if nxt==reachable:break
        reachable=nxt
    if reachable!=set(nodes):raise ValueError("reference reachability mismatch")
    return dict(nodes=nodes,root=root,reverse=reverse,edges=edges,
                costs=costs,reachable=reachable,graph_sha256=validated["graph_sha256"])

def select(prepared, *, policy, node_budget, byte_budget):
    if policy not in POLICIES:raise ValueError("unknown policy")
    if type(node_budget) is not int or not 1<=node_budget<=600:
        raise ValueError("invalid node budget")
    if type(byte_budget) is not int or not 0<=byte_budget<=MAX_SOURCE_BYTES:
        raise ValueError("invalid byte budget")
    nodes=prepared["nodes"];root=prepared["root"];reverse=prepared["reverse"]
    costs=prepared["costs"];edges=prepared["edges"]
    selected=[];selected_set=set();files=set();used=0
    frontier={root:0}
    scored=0;expanded_edges=0
    while frontier and len(selected)<node_budget:
        eligible=[]
        for i,dist in frontier.items():
            n=nodes[i];new_cost=0 if n["file"] in files else costs[n["file"]]
            scored+=1
            if used+new_cost>byte_budget:continue
            if policy=="breadth_first":
                score=(dist,n["address"])
            elif policy=="locality":
                score=(new_cost!=0,new_cost,dist,n["address"])
            else:
                # Fixed task preference, no oracle labels or future graph degree.
                # Scanner test flag and lexical test name are separate evidence.
                score=(not test_candidate(n),new_cost!=0,dist,new_cost,n["address"])
            eligible.append((score,i))
        if not eligible:break
        _,i=min(eligible)
        dist=frontier.pop(i);n=nodes[i]
        selected.append(i);selected_set.add(i)
        if n["file"] not in files:
            files.add(n["file"]);used+=costs[n["file"]]
        for caller in reverse[i]:
            expanded_edges+=1
            if caller not in selected_set:
                frontier[caller]=min(frontier.get(caller,dist+1),dist+1)
    if len(selected)==len(nodes):stop="OBSERVED_GRAPH_EXHAUSTED"
    elif len(selected)==node_budget:stop="NODE_BUDGET"
    elif frontier:stop="BYTE_BUDGET"
    else:stop="FRONTIER_EXHAUSTED"
    missing=set(nodes)-selected_set
    missing_files=set(costs)-files
    retained_edges={(a,b) for a,b in edges if a in selected_set and b in selected_set}
    # A selected node must have a known path to an earlier selected node.
    earlier=set()
    for i in selected:
        if i!=root and not any((i,b) in edges for b in earlier):
            raise AssertionError("disconnected selection")
        earlier.add(i)
    if len(selected)>node_budget or used>byte_budget or (selected and selected[0]!=root):
        raise AssertionError("budget or root violation")
    def addresses(ids):return sorted(nodes[i]["address"] for i in ids)
    return dict(policy=policy,node_budget=node_budget,byte_budget=byte_budget,
        selected_order=[nodes[i]["address"] for i in selected],
        selected_nodes=len(selected),observed_nodes=len(nodes),
        selected_dependents=len(selected_set-{root}),
        selected_files=sorted(files),selected_source_bytes=used,
        omitted_observed_nodes=addresses(missing),omitted_observed_files=sorted(missing_files),
        retained_observed_edges=len(retained_edges),omitted_observed_edges=len(edges-retained_edges),
        selected_scanner_test_flags=sum(nodes[i]["test"] for i in selected_set-{root}),
        selected_test_named=sum(test_named(nodes[i]) for i in selected_set-{root}),
        selected_test_candidates=sum(test_candidate(nodes[i]) for i in selected_set-{root}),
        omitted_test_candidates=addresses(i for i in missing-{root} if test_candidate(nodes[i])),
        frontier_unselected=addresses(frontier),stop=stop,
        scoring_evaluations=scored,reverse_edges_examined=expanded_edges,
        observed_graph_complete_selected=not missing,
        real_dependency_coverage_known=False)

def study(observation, rows):
    p=prepare(observation,rows)
    total=sum(p["costs"].values())
    full=select(p,policy="breadth_first",node_budget=len(p["nodes"]),byte_budget=total)
    if not full["observed_graph_complete_selected"]:raise AssertionError("reference incomplete")
    cases=[]
    for budget in NODE_BUDGETS:
        for policy in POLICIES:
            cases.append(dict(experiment="node_only",**select(p,policy=policy,node_budget=budget,byte_budget=total)))
    for budget in BYTE_BUDGETS:
        for policy in POLICIES:
            cases.append(dict(experiment="byte_only",**select(p,policy=policy,node_budget=len(p["nodes"]),byte_budget=budget)))
    for policy in POLICIES:
        end=select(p,policy=policy,node_budget=len(p["nodes"]),byte_budget=total)
        if (not end["observed_graph_complete_selected"] or end["selected_files"]!=full["selected_files"]
                or end["retained_observed_edges"]!=full["retained_observed_edges"]):
            raise AssertionError("full budget parity failure")
    anchors=TARGETS["fixture"][1]
    for r in cases:
        r["missing_reviewed_anchor_files"]=sorted(set(anchors)-set(r["selected_files"]))
    return dict(schema="phi369.anc.semantic-keyhole-r3.v1",graph_sha256=p["graph_sha256"],
        scanner_source_commit=None,comparison_source_commit=PIN,
        source_revision_match_verified=False,policies=list(POLICIES),reference=full,cases=cases,
        graph_metadata_preloaded=True,graph_discovery_cost_measured=False,
        context_cost_unit="whole unique local Python file bytes",
        complete_dependency_recall_verified=False,token_savings_measured=False,
        gpu_savings_measured=False,execution_authorized=False,authorization_granted=False)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--observation",type=Path,required=True)
    a=parser.parse_args()
    if a.observation.is_symlink() or not a.observation.is_file():raise ValueError("regular observation required")
    with a.observation.open("rb") as f:observation=load(f.read(MAX_BYTES+1))
    print(json.dumps(study(observation,inventory(a.repo)),sort_keys=True,indent=2))

if __name__=="__main__":main()
