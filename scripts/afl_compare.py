#!/usr/bin/env python3
"""Compare our `aflj` / `afij` (spike rzafl) with Rizin golden dumps.

    python3 -I scripts/afl_compare.py [--spike target/release/spike] [name ...]

For every testdata/golden/<name>.json.gz with a binary at testdata/bin/<name>:
- splits Rizin's functions into "code" (offset in a code section other than
  __stub_helper, name not str./aav.) and "artefact" (everything else: data in
  executable segments, lazy-binding trampolines);
- recall per name family, by offset, against the code functions;
- our extras (offsets Rizin has no function at), classified;
- exact-match rates of name, size, realsz, cc, nbbs, edges, type, nargs on
  offsets both list, with examples of mismatches;
- afij agreement (set of function offsets) on the addresses the dump sampled.

Binaries are only parsed by spike, never executed.
"""

import argparse
import collections
import gzip
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["name", "size", "realsz", "cc", "nbbs", "edges", "type", "nargs", "signature"]
FAMILIES = ["sym.imp.", "sym.func.", "sym.", "method.", "fcn.", "stub.", "entry", "main", "other"]


def family(name):
    for f in FAMILIES[:-1]:
        if name.startswith(f):
            return f
    return "other"


def run_spike(spike, binary, addrs, save=None):
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(save or d, os.path.basename(binary) + ".afl.json")
        subprocess.run([spike, "rzafl", binary, out, ",".join(addrs)], check=True, stderr=subprocess.DEVNULL)
        with open(out) as f:
            return json.load(f)


def compare(name, spike, totals, save):
    with gzip.open(os.path.join(ROOT, "testdata", "golden", name + ".json.gz")) as f:
        g = json.load(f)
    binary = os.path.join(ROOT, "testdata", "bin", name)
    gold = g.get("aflj") or []
    gafij = g.get("afij") or {}
    ours = run_spike(spike, binary, list(gafij), save)
    code = [(s["addr"], s["addr"] + s["size"]) for s in ours["sections"] if s["code"] and not s["name"].endswith("__stub_helper")]

    def in_code(a):
        return any(lo <= a < hi for lo, hi in code)

    def is_code_fn(r):
        return in_code(r["offset"]) and not r["name"].startswith(("str.", "aav."))

    gcode = {r["offset"]: r for r in gold if is_code_fn(r)}
    nart = sum(1 for r in gold if not is_code_fn(r))
    mine = {r["offset"]: r for r in ours["aflj"]}
    t = totals
    t["rizin"] += len(gold)
    t["artefact"] += nart
    t["code"] += len(gcode)
    t["ours"] += len(mine)
    rec = collections.Counter()
    tot = collections.Counter()
    missing = collections.defaultdict(list)
    for off, r in gcode.items():
        fam = family(r["name"])
        tot[fam] += 1
        if off in mine:
            rec[fam] += 1
        else:
            missing[fam].append(r)
    for fam in tot:
        t["fam_tot"][fam] += tot[fam]
        t["fam_rec"][fam] += rec[fam]
        t["missing_ex"][fam].extend((name, hex(r["offset"]), r["name"], r["size"]) for r in missing[fam][:2])
    gall = {r["offset"] for r in gold}
    extras = [r for o, r in mine.items() if o not in gall]
    for r in extras:
        t["extra"][family(r["name"])] += 1
        if len(t["extra_ex"][family(r["name"])]) < 6:
            t["extra_ex"][family(r["name"])].append((name, hex(r["offset"]), r["name"], r["size"]))
    both = [o for o in gcode if o in mine]
    for fld in FIELDS:
        bad = [o for o in both if gcode[o].get(fld) != mine[o].get(fld)]
        t["fld_n"][fld] += len(both)
        t["fld_ok"][fld] += len(both) - len(bad)
        for o in bad[:3]:
            if len(t["fld_ex"][fld]) < 40:
                t["fld_ex"][fld].append((name, hex(o), gcode[o]["name"], gcode[o].get(fld), mine[o].get(fld)))
    # afij: compare the sets of offsets, restricted to code functions.
    agree = 0
    for a, recs in gafij.items():
        exp = sorted(r["offset"] for r in recs if is_code_fn(r))
        got = sorted(r["offset"] for r in ours["afij"].get(hex(int(a, 16)), []))
        if exp == got:
            agree += 1
        elif len(t["afij_ex"]) < 20:
            t["afij_ex"].append((name, a, [hex(x) for x in exp], [hex(x) for x in got]))
    t["afij_n"] += len(gafij)
    t["afij_ok"] += agree
    rc = sum(rec.values()) / max(1, sum(tot.values()))
    names_ok = sum(1 for o in both if gcode[o]["name"] == mine[o]["name"]) / max(1, len(both))
    size_ok = sum(1 for o in both if gcode[o]["size"] == mine[o]["size"]) / max(1, len(both))
    cc_ok = sum(1 for o in both if gcode[o]["cc"] == mine[o]["cc"]) / max(1, len(both))
    print(
        f"{name[:52]:52} rizin {len(gold):7} code {len(gcode):7} ours {len(mine):7} recall {rc:6.2%} "
        f"extra {len(extras):6} name {names_ok:6.2%} size {size_ok:6.2%} cc {cc_ok:6.2%} "
        f"afij {agree}/{len(gafij)} {ours['seconds']:.2f}s"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spike", default=os.path.join(ROOT, "target", "release", "spike"))
    ap.add_argument("-v", action="store_true", help="more examples")
    ap.add_argument("--save", help="keep our JSON output in this directory")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    names = a.names or sorted(
        f[: -len(".json.gz")]
        for f in os.listdir(os.path.join(ROOT, "testdata", "golden"))
        if f.endswith(".json.gz") and os.path.exists(os.path.join(ROOT, "testdata", "bin", f[: -len(".json.gz")]))
    )
    dd = lambda: collections.defaultdict(list)  # noqa: E731
    t = collections.defaultdict(int)
    for k in ["fam_tot", "fam_rec", "extra", "fld_n", "fld_ok"]:
        t[k] = collections.Counter()
    for k in ["missing_ex", "extra_ex", "fld_ex"]:
        t[k] = dd()
    t["afij_ex"] = []
    for n in names:
        compare(n, a.spike, t, a.save)
    print()
    print(f"Rizin functions {t['rizin']}: in code {t['code']}, artefacts {t['artefact']}; ours {t['ours']}")
    print("recall by family (code functions):")
    for fam in FAMILIES:
        if t["fam_tot"][fam]:
            print(f"  {fam:10} {t['fam_rec'][fam]:8}/{t['fam_tot'][fam]:8} {t['fam_rec'][fam] / t['fam_tot'][fam]:7.2%}")
            for ex in t["missing_ex"][fam][:4 if a.v else 2]:
                print("      missing", ex)
    tr = sum(t["fam_rec"].values()) / max(1, sum(t["fam_tot"].values()))
    print(f"  total      {sum(t['fam_rec'].values()):8}/{sum(t['fam_tot'].values()):8} {tr:7.2%}")
    print("our extras (no Rizin function at that offset):")
    for fam, n in t["extra"].most_common():
        print(f"  {fam:10} {n:8}")
        for ex in t["extra_ex"][fam][:4 if a.v else 2]:
            print("      ", ex)
    print("field exact match on common offsets:")
    for fld in FIELDS:
        print(f"  {fld:7} {t['fld_ok'][fld] / max(1, t['fld_n'][fld]):8.3%}")
        for ex in t["fld_ex"][fld][: 12 if a.v else 3]:
            print("      ", ex)
    print(f"afij agreement {t['afij_ok']}/{t['afij_n']}")
    for ex in t["afij_ex"][: 10 if a.v else 3]:
        print("      ", ex)


if __name__ == "__main__":
    sys.exit(main())
