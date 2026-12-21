"""Diff mach-o-xide's Rizin-compatible output against golden Rizin dumps
(scripts/rizin_golden.py). Run in the machoxide venv:

    python -I golden_compare.py izz <golden.json.gz>... [--cpus N]

`izz` compares izzj entry by entry, emulating Rizin's per-CPU interval split
with --cpus (the CPU count of the host that made the dump).
`iij` compares imports position by position on every field.
`icj` compares classes position by position: whole records, the classname
sequence (first occurrence of each name, as consumers dedupe), each class's
ordered method names, and every other field.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os

import machoxide


def rizin_interval(size: int, cpus: int):
    align, max_region = 0x10000, 0xA00000
    sz = size // cpus
    if sz & (align - 1):
        sz = (sz + align) & ~(align - 1)
    return (sz or align) if sz <= max_region else None


KEYS = ("vaddr", "paddr", "size", "length", "section", "type", "string")


def cmp_izz(golden: dict, cpus: int) -> dict:
    path = golden["binary"]
    m = machoxide.MachO.open(path)
    interval = rizin_interval(os.path.getsize(path), cpus)
    ours = m.rz_izzj(interval=interval) if interval else []
    rz = golden["izzj"] or []
    a = {s["paddr"]: s for s in rz}
    b = {s["paddr"]: s for s in ours}
    field = collections.Counter()
    examples = []
    for p in a.keys() & b.keys():
        for k in KEYS:
            if a[p].get(k) != b[p].get(k):
                field[k] += 1
                if len(examples) < 6:
                    examples.append({"paddr": p, "field": k, "rizin": a[p].get(k), "ours": b[p].get(k)})
    only_rz = sorted(a.keys() - b.keys())
    only_us = sorted(b.keys() - a.keys())
    return {
        "binary": os.path.basename(path), "rizin": len(rz), "ours": len(ours),
        "exact": sum(1 for p in a.keys() & b.keys() if all(a[p].get(k) == b[p].get(k) for k in KEYS)),
        "field_mismatch": dict(field), "only_rizin": len(only_rz), "only_ours": len(only_us),
        "only_rizin_ex": [a[p] for p in only_rz[:3]], "only_ours_ex": [b[p] for p in only_us[:3]],
        "examples": examples,
    }


def load(path: str) -> dict:
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    return json.load(gzip.open(path) if gz else open(path))


IIJ_KEYS = ("ordinal", "bind", "type", "name", "dname", "plt")


def cmp_iij(golden: dict) -> dict:
    m = machoxide.MachO.open(golden["binary"])
    rz, ours = golden["iij"] or [], m.rz_iij()
    field = collections.Counter()
    examples = collections.defaultdict(list)
    for a, b in zip(rz, ours):
        for k in IIJ_KEYS:
            if a.get(k) != b.get(k):
                field[k] += 1
                if len(examples[k]) < 4:
                    examples[k].append({"rizin": a, "ours": b})
    exact = sum(all(a.get(k) == b.get(k) for k in IIJ_KEYS) for a, b in zip(rz, ours))
    return {
        "binary": os.path.basename(golden["binary"]), "lang": m.rz_lang(), "rizin": len(rz), "ours": len(ours),
        "exact": exact, "field_mismatch": dict(field), "examples": dict(examples),
    }


ICJ_KEYS = ("classname", "addr", "visibility", "super", "methods", "fields")


def first_names(classes: list) -> list:
    seen, out = set(), []
    for c in classes:
        if c["classname"] not in seen:
            seen.add(c["classname"])
            out.append(c["classname"])
    return out


def cmp_icj(golden: dict) -> dict:
    m = machoxide.MachO.open(golden["binary"])
    rz, ours = golden["icj"] or [], m.rz_icj()
    field = collections.Counter()
    examples = collections.defaultdict(list)
    for i, (a, b) in enumerate(zip(rz, ours)):
        keys = set(a) | set(b)
        for k in ICJ_KEYS + tuple(sorted(keys - set(ICJ_KEYS))):
            if a.get(k) != b.get(k):
                field[k] += 1
                if len(examples[k]) < 3:
                    if k in ("methods", "fields"):
                        ea, eb = a.get(k) or [], b.get(k) or []
                        j = next((j for j, (x, y) in enumerate(zip(ea, eb)) if x != y), min(len(ea), len(eb)))
                        examples[k].append({"i": i, "class": a["classname"], "n": [len(ea), len(eb)],
                                            "at": j, "rizin": ea[j:j + 2], "ours": eb[j:j + 2]})
                    else:
                        examples[k].append({"i": i, "rizin": a.get(k), "ours": b.get(k)})
        if [x.get("name") for x in a.get("methods", [])] != [x.get("name") for x in b.get("methods", [])]:
            field["method_names"] += 1
    exact = sum(a == b for a, b in zip(rz, ours))
    return {
        "binary": os.path.basename(golden["binary"]), "lang": m.rz_lang(), "rizin": len(rz), "ours": len(ours),
        "exact": exact, "names_seq_equal": first_names(rz) == first_names(ours),
        "field_mismatch": dict(field), "examples": dict(examples),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["izz", "iij", "icj"])
    ap.add_argument("golden", nargs="+")
    ap.add_argument("--cpus", type=int, default=os.cpu_count())
    a = ap.parse_args()
    for g in a.golden:
        golden = load(g)
        if a.what == "izz":
            print(json.dumps(cmp_izz(golden, a.cpus), default=str)[:1500])
        elif a.what == "icj":
            print(json.dumps(cmp_icj(golden), default=str)[:3000])
        else:
            print(json.dumps(cmp_iij(golden), default=str))


if __name__ == "__main__":
    main()
