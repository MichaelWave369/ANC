"""Prepare a local, history-free ANC publication candidate. Never connects to MuseHub."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from validation.active_scope_guard import hits
from validation.harbor_controlled_p0 import git, sha, MAX_FILES, MAX_BLOB, MAX_TOTAL
from validation.harbor_clean_snapshot import check_path

PIN = "3e39616c5b446a797ffe309811cec0cc3828af08"
SCHEMA = "phi369.anc.musehub-release-review.v1"
MAX_MANIFEST = 1024 * 1024

def inventory(root, pin=PIN):
    tree = git(root, "rev-parse", pin+"^{tree}").decode("ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", tree):
        raise ValueError("expected SHA-1 Git tree")
    rows = {}
    names = {}
    total = 0
    for entry in git(root, "ls-tree", "-r", "-z", "--full-tree", pin).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        mode, kind, oid = meta.decode("ascii").split()
        name = path.decode("utf-8")
        check_path(name)
        # Detect case collisions at every path component, including directories.
        parts = name.split("/")
        for i in range(1, len(parts)+1):
            prefix = "/".join(parts[:i])
            if names.setdefault(prefix.casefold(), prefix) != prefix:
                raise ValueError("case-colliding release path")
        if (kind != "blob" or mode not in ("100644", "100755")
                or name in rows or len(rows) >= MAX_FILES):
            raise ValueError("unreviewed release tree entry")
        size = int(git(root, "cat-file", "-s", oid))
        if not 0 <= size <= MAX_BLOB or total+size > MAX_TOTAL:
            raise ValueError("release source bound")
        raw = git(root, "cat-file", "blob", oid)
        if (len(raw) != size or hashlib.sha1(b"blob "+str(size).encode()+b"\0"+raw).hexdigest() != oid):
            raise ValueError("Git object identity mismatch")
        if hits(name, raw) or raw.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            raise ValueError("unreviewed release content: "+name)
        rows[name] = (mode, oid, raw)
        total += size
    if not {"README.md", "LICENSE", "LICENSE_HISTORY.md"} <= rows.keys():
        raise ValueError("required release notices missing")
    manifest = dict(schema=SCHEMA, source_repository="MichaelWave369/ANC",
        source_commit=pin, source_tree=tree, files=len(rows), source_bytes=total,
        entries=[dict(path=p, mode=m, git_blob=o, bytes=len(b), sha256=sha(b))
                 for p,(m,o,b) in sorted(rows.items())],
        rights_review_complete=False, external_import_verified=False,
        publication_performed=False, historical_git_objects_included=False,
        scope="entire pinned tracked active tree; not the HARBOR study subset")
    return rows, manifest

def manifest_bytes(manifest):
    raw = (json.dumps(manifest, sort_keys=True, indent=2)+"\n").encode("utf-8")
    if len(raw) > MAX_MANIFEST:
        raise ValueError("manifest size")
    return raw

def prepare(root, manifest_path, approved_digest, out, name, email, pin=PIN):
    rows, manifest = inventory(root, pin)
    expected = manifest_bytes(manifest)
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("regular review manifest required")
    with manifest_path.open("rb") as stream:
        supplied = stream.read(MAX_MANIFEST+1)
    if supplied != expected or approved_digest != sha(expected):
        raise ValueError("review manifest or explicit approval digest mismatch")
    if any(type(x) is not str or not x.strip() or len(x)>256 or
           any(c in x for c in "\r\n\0<>") for x in (name, email)):
        raise ValueError("explicit Git author identity required")
    out = out.resolve()
    source = root.resolve()
    if out == source or source in out.parents:
        raise ValueError("release directory must be outside source checkout")
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    # Ignore inherited Git redirection/config injection. Do not clone or
    # copy the source .git directory; only write verified active blobs.
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    def local(*args, data=None):
        return subprocess.run(["git", "--no-replace-objects", "-C", str(out), *args],
            input=data, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, timeout=60).stdout
    local("init", "--template=", "--object-format=sha1", "--initial-branch=main")
    local("config", "core.autocrlf", "false")
    index = []
    for path,(mode,oid,raw) in sorted(rows.items()):
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(raw)
        if os.name != "nt":
            target.chmod(0o755 if mode == "100755" else 0o644)
        if local("hash-object", "-w", "--stdin", data=raw).decode().strip() != oid:
            raise ValueError("local blob differs")
        index.append(f"{mode} {oid}\t{path}\0".encode("utf-8"))
    local("update-index", "-z", "--index-info", data=b"".join(index))
    tree = local("write-tree").decode().strip()
    if tree != manifest["source_tree"]:
        raise ValueError("fresh tree differs")
    commit = local("-c", "user.name="+name, "-c", "user.email="+email,
                   "-c", "commit.gpgsign=false", "commit-tree", tree,
                   data=b"ANC research preview: reviewed active source snapshot\n").decode().strip()
    local("update-ref", "refs/heads/main", commit)
    if local("rev-list", "--count", "--all").strip() != b"1":
        raise ValueError("fresh repository history differs")
    if local("remote").strip() or local("status", "--porcelain", "--untracked-files=all").strip():
        raise ValueError("unexpected remote or working tree drift")
    return dict(source_commit=pin, source_tree=tree, release_commit=commit,
        review_manifest_sha256=sha(expected), files=manifest["files"],
        source_bytes=manifest["source_bytes"], operator_review_digest_supplied=True,
        independently_verified_rights=False, root_commits=1,
        external_import_verified=False, publication_performed=False)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    sub = p.add_subparsers(dest="action", required=True)
    review = sub.add_parser("review")
    review.add_argument("--manifest", type=Path, required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--approve-reviewed-manifest-sha256", required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--author-name", required=True)
    prep.add_argument("--author-email", required=True)
    a = p.parse_args()
    if a.action == "review":
        _, manifest = inventory(a.repo)
        raw = manifest_bytes(manifest)
        with a.manifest.open("xb") as stream:
            stream.write(raw)
        result = dict(manifest_sha256=sha(raw), files=manifest["files"],
                      source_bytes=manifest["source_bytes"], source_tree=manifest["source_tree"],
                      rights_review_complete=False, publication_performed=False)
    else:
        result = prepare(a.repo, a.manifest, a.approve_reviewed_manifest_sha256,
                         a.out, a.author_name, a.author_email)
    print(json.dumps(result, sort_keys=True, indent=2))

if __name__ == "__main__":
    main()
