#!/usr/bin/env python3
"""Compare mach-o-xide's aa-only profile (`spike rzaa`) with Rizin's `aa`
run to completion under the settings the reference is recorded with
(testdata/golden-aa/*.json.gz, scripts/rizin_golden_aa.py).

    python3 -I scripts/aa_compare.py [--spike target/release/spike] [--golden DIR] [-v] [name ...]

Per binary: Rizin's function count, its code functions (offset in a code
section other than __stub_helper, name not str./aav.), our count, recall of
the code functions, our extras, exact agreement of name/size/realsz/cc/nbbs/
edges/type on the offsets both list, and afbj agreement on the sampled
functions: whole records, the (jump, fail) sequence, and the same over
the functions with cc > 80. `icj` is compared by
`golden_compare.py icj` on the same dumps.

Binaries are only parsed by spike, never executed.
"""

import argparse
import collections
import gzip
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD = os.path.join(ROOT, "testdata", "golden-aa")
FIELDS = ["name", "size", "realsz", "cc", "nbbs", "edges", "type"]


def ours(spike, binary, addrs):
    r = subprocess.run([spike, "rzaa", binary, "-", "-"], input="\n".join(addrs), capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def edges(blocks):
    return [(b.get("jump"), b.get("fail"), b["addr"]) for b in blocks or []]


def short(ex):
    return tuple(str(x)[:90] for x in ex)


def compare(name, spike, golden, t, verbose):
    with gzip.open(os.path.join(golden, name + ".json.gz"), "rt") as f:
        g = json.load(f)
    gold = g.get("aflj") or []
    gafbj = g.get("afbj") or {}
    doc = ours(spike, os.path.join(ROOT, "testdata", "bin", name), list(gafbj))
    code = [(s["addr"], s["addr"] + s["size"]) for s in doc["sections"] if s["code"] and not s["name"].endswith("__stub_helper")]

    def is_code_fn(r):
        return any(lo <= r["offset"] < hi for lo, hi in code) and not r["name"].startswith(("str.", "aav."))

    gcode = {r["offset"]: r for r in gold if is_code_fn(r)}
    gall = {r["offset"]: r for r in gold}
    mine = {r["offset"]: r for r in doc["aflj"]}
    missed = [r for o, r in gcode.items() if o not in mine]
    extras = [r for o, r in mine.items() if o not in gall]
    both = [o for o in gcode if o in mine]
    row = {"bin": name, "rizin": len(gold), "code": len(gcode), "ours": len(mine), "missed": len(missed),
           "extras": len(extras), "both": len(both), "aa_s": g["timing"]["aa_s"], "ours_s": doc["seconds"]}
    for fld in FIELDS:
        bad = [o for o in both if gcode[o].get(fld) != mine[o].get(fld)]
        row[fld] = len(both) - len(bad)
        t["fld_ex"][fld].extend((name, hex(o), gcode[o]["name"], gcode[o].get(fld), mine[o].get(fld)) for o in bad[:3])
    ab = collections.Counter()
    for a, blocks in gafbj.items():
        if int(a, 16) not in gcode:
            continue
        got = doc["afbj"].get(hex(int(a, 16)), [])
        hot = gall[int(a, 16)].get("cc", 0) > 80
        ab["n"] += 1
        ab["exact"] += blocks == got
        ab["edges"] += edges(blocks) == edges(got)
        ab["hot_n"] += hot
        ab["hot_exact"] += hot and blocks == got
        ab["hot_edges"] += hot and edges(blocks) == edges(got)
        if edges(blocks) != edges(got) and len(t["afbj_ex"]) < 40:
            t["afbj_ex"].append((name, a, gall[int(a, 16)]["name"], len(blocks), len(got)))
    row.update({"afbj_" + k: v for k, v in ab.items()})
    for r in missed:
        t["missed_ex"].append((name, hex(r["offset"]), r["name"], r["size"]))
    for r in extras:
        t["extra_ex"].append((name, hex(r["offset"]), r["name"], r["size"]))
    t["rows"].append(row)
    n = max(1, len(both))
    print(f"{name[:56]:56} rizin {len(gold):7} code {len(gcode):7} ours {len(mine):7} missed {len(missed):5} "
          f"extra {len(extras):5} name {row['name'] / n:7.3%} size {row['size'] / n:7.3%} "
          f"cc {row['cc'] / n:7.3%} nbbs {row['nbbs'] / n:7.3%} afbj {ab['exact']}/{ab['edges']}/{ab['n']} "
          f"hot {ab['hot_exact']}/{ab['hot_edges']}/{ab['hot_n']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spike", default=os.path.join(ROOT, "target", "release", "spike"))
    ap.add_argument("--golden", default=GOLD, help="the reference dumps (default testdata/golden-aa)")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--json", help="write the per-binary rows here")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    names = a.names or sorted(f[:-8] for f in os.listdir(a.golden) if f.endswith(".json.gz"))
    t = {"rows": [], "fld_ex": collections.defaultdict(list), "afbj_ex": [], "missed_ex": [], "extra_ex": []}
    for n in names:
        compare(n, a.spike, a.golden, t, a.v)
    tot = collections.Counter()
    for r in t["rows"]:
        for k, v in r.items():
            if isinstance(v, (int, float)):
                tot[k] += v
    print()
    print(f"binaries {len(t['rows'])}: Rizin {tot['rizin']} (code {tot['code']}), ours {tot['ours']}, "
          f"missed {tot['missed']}, extras {tot['extras']}")
    for fld in FIELDS:
        print(f"  {fld:7} {tot[fld]}/{tot['both']} {tot[fld] / max(1, tot['both']):8.4%}")
        for ex in t["fld_ex"][fld][: 12 if a.v else 3]:
            print("      ", short(ex))
    print(f"afbj sampled {tot['afbj_n']}: exact {tot['afbj_exact']}, jump/fail/order {tot['afbj_edges']}; "
          f"cc>80 {tot['afbj_hot_n']}: exact {tot['afbj_hot_exact']}, jump/fail/order {tot['afbj_hot_edges']}")
    for ex in t["afbj_ex"][: 20 if a.v else 5]:
        print("      ", short(ex))
    print("missed examples:")
    for ex in t["missed_ex"][: 30 if a.v else 8]:
        print("      ", short(ex))
    print("extra examples:")
    for ex in t["extra_ex"][: 30 if a.v else 8]:
        print("      ", short(ex))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(t, f)


if __name__ == "__main__":
    sys.exit(main())
