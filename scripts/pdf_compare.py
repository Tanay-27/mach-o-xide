"""Compare our `pdfj` (spike rzpdf) with Rizin's (testdata/golden/*.json.gz).

    python -I scripts/pdf_compare.py [name ...] [--examples N] [--xrefs]

For every sampled function in a golden: whether we find a function, header
agreement (name/size/addr), and whether the op list has the same offsets in
the same order. Then, over the ops at matching positions, the exact-match
rate of each JSON field (a field absent on one side counts as a mismatch,
absent on both as a match), overall and per binary, with the commonest
mismatches by mnemonic.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPIKE = os.path.join(ROOT, "target", "release", "spike")
FIELDS = (
    "offset", "size", "bytes", "opcode", "type", "type_num", "type2_num", "jump", "fail", "family",
    "ptr", "val", "refptr", "fcn_addr", "fcn_last", "reloc", "disasm", "esil", "flags", "comment", "xrefs_to", "xrefs_from",
)


def ours(binp, addrs, xrefs):
    args = [SPIKE, "rzpdf", binp, "/dev/stdout"] + (["xrefs"] if xrefs else [])
    r = subprocess.run(args, input="\n".join(hex(a) for a in addrs), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"spike rzpdf {binp}: {r.stderr.strip()}")
    return json.loads(r.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--xrefs", action="store_true", help="also fill xrefs_to (builds the xref table)")
    a = ap.parse_args()
    gdir = os.path.join(ROOT, "testdata", "golden")
    names = a.names or sorted(n[: -len(".json.gz")] for n in os.listdir(gdir) if n.endswith(".json.gz"))
    tot = collections.Counter()
    per_bin = {}
    field_ok = collections.Counter()
    field_n = collections.Counter()
    bad = collections.defaultdict(collections.Counter)
    exs = collections.defaultdict(list)
    times = []
    for name in names:
        binp = os.path.join(ROOT, "testdata", "bin", name)
        if not os.path.exists(binp):
            continue
        with gzip.open(os.path.join(gdir, name + ".json.gz"), "rt") as f:
            g = json.load(f).get("pdfj") or {}
        if not g:
            continue
        doc = ours(binp, [int(k, 16) for k in g], a.xrefs)
        mine = doc["pdfj"]
        times.extend(doc["query_us"].values())
        c = collections.Counter()
        fo = collections.Counter()
        fn = collections.Counter()
        for k, r in g.items():
            o = mine.get(hex(int(k, 16)))
            c["functions"] += 1
            if r is None or o is None:
                c["both_none" if r is None and o is None else "presence_mismatch"] += 1
                continue
            for h in ("name", "size", "addr"):
                c[f"hdr_{h}"] += r.get(h) == o.get(h)
            ro, oo = r["ops"], o["ops"]
            c["rz_ops"] += len(ro)
            c["our_ops"] += len(oo)
            same = [x["offset"] for x in ro] == [x["offset"] for x in oo]
            c["same_offsets"] += same
            pairs = zip(ro, oo) if same else (
                (x, y) for x, y in ((x, {p["offset"]: p for p in oo}.get(x["offset"])) for x in ro) if y is not None)
            for x, y in pairs:
                c["paired_ops"] += 1
                for f in FIELDS:
                    ok = x.get(f) == y.get(f)
                    fn[f] += 1
                    fo[f] += ok
                    if not ok:
                        m = (x.get("opcode") or "").split(" ")[0]
                        bad[f][m] += 1
                        if len(exs[(f, m)]) < a.examples:
                            exs[(f, m)].append((name, hex(x["offset"]), x.get("opcode"), x.get(f), y.get(f)))
        per_bin[name] = (c, fo, fn)
        tot.update(c)
        field_ok.update(fo)
        field_n.update(fn)
    print(f"functions {tot['functions']}  presence mismatch {tot['presence_mismatch']}  both none {tot['both_none']}")
    print(f"header name {tot['hdr_name']}  size {tot['hdr_size']}  addr {tot['hdr_addr']}  same op offsets {tot['same_offsets']}")
    print(f"ops rizin {tot['rz_ops']}  ours {tot['our_ops']}  paired {tot['paired_ops']}")
    print("\nfield           match%    mismatches")
    for f in FIELDS:
        n = field_n[f]
        print(f"{f:14s} {100 * field_ok[f] / max(1, n):8.3f}  {n - field_ok[f]:8d}")
    print("\nper binary (functions, same offsets, opcode%, type%, jump%, fail%):")
    for name, (c, fo, fn) in per_bin.items():
        pct = lambda f: 100 * fo[f] / max(1, fn[f])
        print(f"  {name[:60]:60s} {c['functions']:3d} {c['same_offsets']:3d}  {pct('opcode'):7.2f} {pct('type'):7.2f} {pct('jump'):7.2f} {pct('fail'):7.2f}")
    if times:
        times.sort()
        print(f"\nper-call us: median {times[len(times) // 2]:.0f}  p95 {times[int(len(times) * 0.95)]:.0f}  max {times[-1]:.0f}")
    print("\ncommonest mismatches:")
    for f in FIELDS:
        if not bad[f]:
            continue
        print(f" {f}:")
        for m, n in bad[f].most_common(5):
            print(f"   {n:6d} {m:10s} {exs[(f, m)][:2]}")


if __name__ == "__main__":
    main()
