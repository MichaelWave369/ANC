"""Deterministic, local-only review snapshot of the pinned HARBOR study corpus."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

from validation.harbor_clean_baseline import PIN, TREE, inventory
from validation.harbor_controlled_p0 import git, sha, MAX_BLOB, MAX_TOTAL
from validation.active_scope_guard import hits

NOTICES = ("LICENSE", "LICENSE_HISTORY.md")
MANIFEST = "review/manifest.json"
MAX_ARCHIVE = MAX_TOTAL + 2 * MAX_BLOB + 1024 * 1024
SEGMENT = re.compile(r"[A-Za-z0-9_.-]+", re.ASCII)
RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
            *(f"lpt{i}" for i in range(1, 10))}

def check_path(path):
    if type(path) is not str or not path or len(path) > 240:
        raise ValueError("invalid snapshot path")
    for part in path.split("/"):
        if (not SEGMENT.fullmatch(part) or part.endswith(".") or
                part.casefold() == ".git" or part.split(".")[0].casefold() in RESERVED):
            raise ValueError("unsafe snapshot path")

def notice(root, path):
    entry = git(root, "ls-tree", PIN, "--", path).decode("ascii").strip()
    meta, name = entry.split("\t", 1)
    mode, kind, oid = meta.split()
    if name != path or kind != "blob" or mode not in ("100644", "100755"):
        raise ValueError("notice identity mismatch")
    size = int(git(root, "cat-file", "-s", oid))
    if not 0 <= size <= MAX_BLOB:
        raise ValueError("notice size bound")
    raw = git(root, "cat-file", "blob", oid)
    if len(raw) != size or hashlib.sha1(b"blob " + str(size).encode() + b"\0" + raw).hexdigest() != oid:
        raise ValueError("notice blob mismatch")
    if hits(path, raw):
        raise ValueError("notice scope violation")
    return raw

def build(rows, notices):
    if set(notices) != set(NOTICES) or not rows:
        raise ValueError("snapshot scope")
    files = {}
    seen = set()
    for prefix, mapping in (("source", rows), ("review", notices)):
        for path, raw in sorted(mapping.items()):
            check_path(path)
            name = prefix + "/" + path
            if name.casefold() in seen or (prefix == "source" and not path.endswith(".py")):
                raise ValueError("snapshot collision or non-Python source")
            seen.add(name.casefold())
            if type(raw) is not bytes or len(raw) > MAX_BLOB or hits(path, raw):
                raise ValueError("snapshot blob scope")
            files[name] = raw
    if sum(map(len, rows.values())) > MAX_TOTAL:
        raise ValueError("snapshot corpus bound")
    manifest = dict(
        schema="phi369.anc.harbor.clean-snapshot.v1",
        source_repository="MichaelWave369/ANC", source_commit=PIN, source_tree=TREE,
        scope="pinned Python study corpus only; review notices outside scanner root",
        scanner_root="source", source_files=len(rows),
        source_bytes=sum(map(len, rows.values())),
        entries=[dict(path=p, bytes=len(b), sha256=sha(b)) for p, b in sorted(files.items())],
        full_repository=False, git_history_included=False, publication_approved=False,
        external_import_verified=False, rights_review_complete=False,
        joint_protocol_approved=False, quality_measured=False)
    files[MANIFEST] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        for path, raw in sorted(files.items()):
            entry = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, raw)
    data = out.getvalue()
    if len(data) > MAX_ARCHIVE:
        raise ValueError("snapshot archive bound")
    return data, manifest

def snapshot(root):
    rows, _, _ = inventory(root)
    return build(rows, {p: notice(root, p) for p in NOTICES})

def verify(path, expected):
    # Never extract or trust a supplied manifest; compare all canonical bytes.
    with path.open("rb") as f:
        actual = f.read(MAX_ARCHIVE + 1)
    if actual != expected:
        raise ValueError("snapshot differs from pinned canonical bytes")
    return sha(actual)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--verify", type=Path)
    a = p.parse_args()
    data, manifest = snapshot(a.repo)
    if a.out:
        with a.out.open("xb") as f:
            f.write(data)
        target = a.out
    else:
        target = a.verify
    digest = verify(target, data)
    print(json.dumps(dict(archive_sha256=digest, archive_bytes=len(data),
                          source_commit=PIN, source_tree=TREE,
                          source_files=manifest["source_files"],
                          source_bytes=manifest["source_bytes"],
                          local_snapshot_verified=True, external_import_verified=False,
                          publication_approved=False), sort_keys=True, indent=2))

if __name__ == "__main__":
    main()
