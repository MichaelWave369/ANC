"""Active-tree scope guard. Historical Git objects are deliberately out of scope."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess

# Split the historical spellings so this guard does not itself reintroduce
# obsolete project terminology into text search results.
TERMS = ("hema"+"vit", "hema"+"wit", "tie"+"kat", "hqr"+"ma")
RETIRED = (
    "anchor_"+"sim_v0", "anc/"+"continuity.py", "anc/"+"parallax_bridge.py",
    "anc/"+"report.py", "anc."+"continuity", "anc."+"parallax_bridge",
    "anc."+"report", "test_anc_"+"v02", "test_anc_"+"v03",
    "docs/"+"infographics/", "ANC_"+"Whitepaper", "__"+"tiekat_version__",
)
NOTICE = "LICENSE_HISTORY.md"

def hits(path, raw):
    violations = []
    for term in TERMS:
        if term in path.casefold():
            violations.append("retired-name-in-path")
    for term in RETIRED:
        if term.casefold() in path.casefold():
            violations.append("retired-path")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return violations + ["unreviewed-binary"]
    for n, line in enumerate(text.splitlines(), 1):
        low = line.casefold()
        if path != NOTICE and any(term in low for term in TERMS):
            violations.append(f"retired-name:{n}")
        if any(term.casefold() in low for term in RETIRED):
            violations.append(f"retired-reference:{n}")
    return violations

def scan(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], timeout=30)
    entries = git("ls-tree", "-r", "-z", "--full-tree", "HEAD")
    problems = []
    count = 0
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        mode, kind, oid = meta.decode("ascii").split()
        name = path.decode("utf-8")
        count += 1
        if kind != "blob" or mode not in ("100644", "100755"):
            problems.append((name, ["unreviewed-tree-entry"]))
            continue
        raw = git("cat-file", "blob", oid)
        found = hits(name, raw)
        if found:
            problems.append((name, found))
    return count, problems

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    a = p.parse_args()
    count, problems = scan(a.repo)
    for name, findings in problems:
        print(name, ", ".join(findings))
    print(f"Checked {count} tracked HEAD entries; {len(problems)} files flagged.")
    if problems:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
