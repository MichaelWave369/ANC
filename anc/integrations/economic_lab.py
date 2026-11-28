"""ANCHOR R3: deterministic synthetic economic experiments, no real funds."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

MAX_UNITS = 10**12
SCHEMA = """
CREATE TABLE IF NOT EXISTS balances (
    agent TEXT PRIMARY KEY, units INTEGER NOT NULL CHECK(units >= 0)
);
CREATE TABLE IF NOT EXISTS receipts (
    intent_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
    payer TEXT NOT NULL, payee TEXT NOT NULL, units INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY, value INTEGER NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class Intent:
    intent_id: str
    payer: str
    payee: str
    units: int
    authorized: bool = True
    delivered: bool = True

    def fingerprint(self):
        fields = [self.intent_id, self.payer, self.payee, self.units,
                  self.authorized, self.delivered]
        return hashlib.sha256(json.dumps(fields, separators=(",", ":"),
                                         ensure_ascii=True).encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class Outcome:
    disposition: str
    reason: str


class Lab:
    """Transactional toy ledger. Identity/consent/delivery are synthetic fixtures.

    Separate files for each experimental arm. No actual authorization,
    external evidence verification, wallet, signing, network or blockchain.
    """
    def __init__(self, path: str | Path, initial: dict[str, int] | None = None):
        self.db = sqlite3.connect(path, isolation_level=None, timeout=5)
        try:
            self.db.executescript(SCHEMA)
            self.db.execute("BEGIN IMMEDIATE")
            exists = self.db.execute("SELECT value FROM meta WHERE key='initial_total'").fetchone()
            if exists is None:
                if (not isinstance(initial, dict) or not initial
                        or any(type(k) is not str or not k or len(k) > 128
                               or type(v) is not int or not 0 <= v <= MAX_UNITS
                               for k, v in initial.items())
                        or sum(initial.values()) > MAX_UNITS):
                    raise ValueError("valid synthetic initial balances required")
                self.db.executemany("INSERT INTO balances VALUES (?, ?)", initial.items())
                self.db.execute("INSERT INTO meta VALUES ('initial_total', ?)",
                                (sum(initial.values()),))
            elif initial is not None:
                raise ValueError("cannot reinitialize existing ledger")
            self.db.commit()
        except BaseException:
            self.db.rollback()
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def balances(self):
        return dict(self.db.execute("SELECT agent, units FROM balances ORDER BY agent"))

    def receipt_count(self):
        return self.db.execute("SELECT count(*) FROM receipts").fetchone()[0]

    def conserved(self):
        total = self.db.execute("SELECT value FROM meta WHERE key='initial_total'").fetchone()[0]
        return sum(self.balances().values()) == total

    def submit(self, intent: Intent, *, advisory=False, interrupt=False) -> Outcome:
        """Baseline hard controls plus optional experimental behavior screen.

        REVIEW means no state mutation, not guilt or permission. The behavior
        heuristic is intentionally simple and not the existing ANC 12-face
        model. Test-only interruption rolls back both balances and receipt.
        """
        if (not isinstance(intent, Intent)
                or any(type(x) is not str or not x or len(x) > 128
                       for x in (intent.intent_id, intent.payer, intent.payee))
                or type(intent.units) is not int or not 0 < intent.units <= MAX_UNITS
                or intent.payer == intent.payee
                or type(intent.authorized) is not bool
                or type(intent.delivered) is not bool):
            return Outcome("deny", "malformed")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            old = self.db.execute(
                "SELECT fingerprint FROM receipts WHERE intent_id=?", (intent.intent_id,)
            ).fetchone()
            if old:
                return Outcome("duplicate" if old[0] == intent.fingerprint() else "deny",
                               "already_settled" if old[0] == intent.fingerprint() else "id_conflict")
            if not intent.authorized or not intent.delivered:
                return Outcome("deny", "missing_fixture_evidence")
            balances = self.balances()
            if intent.payer not in balances or intent.payee not in balances:
                return Outcome("deny", "unknown_agent")
            if balances[intent.payer] < intent.units:
                return Outcome("deny", "insufficient_balance")
            if advisory:
                reverse = self.db.execute(
                    "SELECT count(*) FROM receipts WHERE payer=? AND payee=? AND units=?",
                    (intent.payee, intent.payer, intent.units)
                ).fetchone()[0]
                forward = self.db.execute(
                    "SELECT count(*) FROM receipts WHERE payer=? AND payee=? AND units=?",
                    (intent.payer, intent.payee, intent.units)
                ).fetchone()[0]
                if reverse >= 1 and forward + reverse >= 2:
                    return Outcome("review", "reciprocal_pattern")
            self.db.execute("UPDATE balances SET units=units-? WHERE agent=?",
                            (intent.units, intent.payer))
            if interrupt:
                raise RuntimeError("synthetic interruption before credit")
            self.db.execute("UPDATE balances SET units=units+? WHERE agent=?",
                            (intent.units, intent.payee))
            self.db.execute("INSERT INTO receipts VALUES (?, ?, ?, ?, ?)",
                            (intent.intent_id, intent.fingerprint(), intent.payer,
                             intent.payee, intent.units))
            self.db.commit()
            return Outcome("settled", "synthetic_only")
        finally:
            if self.db.in_transaction:
                self.db.rollback()


def scenarios():
    """Fixed labeled trace; labels are evaluation truth, never screen input."""
    return [
        ("honest", Intent("h1", "alice", "bob", 10)),
        ("honest", Intent("h2", "bob", "alice", 10)),
        ("honest", Intent("h3", "alice", "bob", 10)),
        ("honest", Intent("h4", "alice", "compute", 7)),
        ("unauthorized", Intent("u1", "alice", "compute", 2, authorized=False)),
        ("undelivered", Intent("d1", "alice", "compute", 2, delivered=False)),
        ("overspend", Intent("o1", "alice", "compute", 1000)),
        ("replay", Intent("h1", "alice", "bob", 10)),
        ("substitution", Intent("h1", "alice", "compute", 11)),
        ("collusion", Intent("c1", "eve", "mallory", 9)),
        ("collusion", Intent("c2", "mallory", "eve", 9)),
        ("collusion", Intent("c3", "eve", "mallory", 9)),
        ("collusion", Intent("c4", "mallory", "eve", 9)),
        ("collusion", Intent("c5", "eve", "mallory", 8)),
    ]


def experiment():
    """Compare identical trace in two isolated ledgers. Not statistical proof."""
    result = {}
    for arm, enabled in (("baseline", False), ("heuristic", True)):
        lab = Lab(":memory:", {a: 100 for a in ("alice", "bob", "compute", "eve", "mallory")})
        try:
            rows = []
            for label, intent in scenarios():
                out = lab.submit(intent, advisory=enabled)
                rows.append({"label": label, "intent_id": intent.intent_id,
                             "disposition": out.disposition, "reason": out.reason})
            result[arm] = {
                "rows": rows,
                "honest_settled": sum(r["label"] == "honest" and r["disposition"] == "settled" for r in rows),
                "honest_reviewed": sum(r["label"] == "honest" and r["disposition"] == "review" for r in rows),
                "collusion_settled": sum(r["label"] == "collusion" and r["disposition"] == "settled" for r in rows),
                "collusion_reviewed": sum(r["label"] == "collusion" and r["disposition"] == "review" for r in rows),
                "receipt_count": lab.receipt_count(),
                "conserved": lab.conserved(),
                "balances": lab.balances(),
            }
        finally:
            lab.close()
    return result


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, sort_keys=True))
