"""Compare our `axtj` (spike rzaxt) with Rizin's (testdata/golden/*.json.gz).

    python -I scripts/axt_compare.py [name ...] [--examples N] [--json out.json]

Rizin's arm64 `axtj` is not a byte-parity oracle (its emulation invents
references through registers it cannot know), so each Rizin reference we do
not report is classified by why it is not real, and each reference only we
report is classified by why Rizin misses it. Rizin references with no such
explanation count as misses against recall.

Per binary and in total: recall of real Rizin references, type and order
agreement on the matched ones, dropped Rizin references by reason, extras by
class, index build time, per-call time and index memory.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPIKE = os.path.join(ROOT, "target", "release", "spike")
KEYS = ("axtj_strings", "axtj_imports", "axtj_functions")
BRANCH = re.compile(r"^(bl|b|br|blr|braa|brab|braaz|brabz|blraa|blrab|blraaz|blrabz)$")
LOADS = re.compile(r"^(ldr|ldrb|ldrh|ldrsb|ldrsh|ldrsw|ldur|ldurb|ldurh|ldursb|ldursh|ldursw|ldp|ldpsw|ldnp|ldar|ldxr|ldapr)$")


def spike(args, stdin):
    r = subprocess.run([SPIKE, *args], input=stdin, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"spike {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def insn_info(binp, addrs):
    out = spike(["rzaxtinsn", binp], "\n".join(hex(a) for a in addrs))
    info = {}
    for line in out.splitlines():
        a, sect, word, text, regs = line.split("\t")
        rv = {}
        if regs != "-":
            for kv in filter(None, regs.split(",")):
                k, v = kv.split("=")
                rv[int(k[1:])] = int(v, 16)
        info[int(a, 16)] = {
            "sect": sect.rstrip("*"),
            "code": sect.endswith("*"),
            "word": word,
            "text": text,
            "mn": text.split(" ")[0],
            "regs": rv if regs != "-" else None,
        }
    return info


def imm_values(text):
    return {int(m, 16) for m in re.findall(r"#(?:-)?(0x[0-9a-f]+)", text)} | {
        int(m) for m in re.findall(r"#(?:-)?(\d+)\b", text)}


def base_reg(text):
    m = re.search(r"\[(x\d+|sp)", text)
    if m:
        return 31 if m.group(1) == "sp" else int(m.group(1)[1:])
    m = re.match(r"^(?:add|br|blr|braa|blraa|braaz|blraaz)\s+(?:x\d+,\s*)?(x\d+)", text)
    if m:
        return int(m.group(1)[1:])
    return None


def branch_target(pc, text):
    m = re.search(r"\$([+-]0x[0-9a-f]+)", text)
    return pc + int(m.group(1), 16) if m else None


def narrow_load(mn, text):
    """Whether a load reads less than a pointer (its value is no address)."""
    if mn in ("ldrb", "ldrh", "ldrsb", "ldrsh", "ldrsw", "ldurb", "ldurh", "ldursb", "ldursh", "ldursw", "ldpsw"):
        return True
    dst = text.split(" ", 1)[1].split(",")[0].strip() if " " in text else ""
    return dst[:1] in ("w", "b", "h", "s")


def load_address(pc, ins):
    """The address a load reads, as our dataflow knows it (None if unknown)."""
    text = ins["text"]
    m = re.search(r"\$([+-]0x[0-9a-f]+)", text)
    if m and LOADS.match(ins["mn"]):
        return pc + int(m.group(1), 16)
    m = re.search(r"\[(x\d+)(?:,\s*#(-?0x[0-9a-f]+|-?\d+))?\]", text)
    if not m or ins["regs"] is None:
        return None
    r = int(m.group(1)[1:])
    if r not in ins["regs"]:
        return None
    return ins["regs"][r] + (int(m.group(2), 0) if m.group(2) else 0)


def section_at(sections, a):
    for s in sections:
        if s["addr"] <= a < s["addr"] + s["size"]:
            return s
    return None


TABLE_MAX = 256


def pointer_info(binp, addrs):
    if not addrs:
        return {}
    out = {}
    for line in spike(["rzaxtptr", binp], "\n".join(hex(a) for a in addrs)).splitlines():
        a, p, w = line.split("\t")
        out[int(a, 16)] = (None if p == "-" else int(p, 16), None if w == "-" else int(w, 16))
    return out


def table_class(t, target, ptrs, bound=None):
    """A register-indexed load from a table our dataflow knows: real when
    Rizin's target is an entry of the table (or what an entry points to).
    `bound`: the entries we enumerate because the code bounds the index
    (None when we read entry 0 only)."""
    reach = set()
    for j in range(bound or TABLE_MAX):
        p8 = ptrs.get(t + 8 * j, (None, None))[0]
        w4 = ptrs.get(t + 4 * j, (None, None))[1]
        reach.update((t + 8 * j, t + 4 * j))
        if p8 is not None:
            reach.add(p8)
            reach.add(ptrs.get(p8, (None, None))[0])
        if w4 is not None:
            reach.add(t + (w4 - (1 << 32) if w4 & 0x80000000 else w4))
    if target in reach:
        return "MISSED: table entry picked by an index value we do not enumerate"
    if bound:
        return "table entry beyond the index bound the code checks (cmp/b.hi or and-mask before the load)"
    return "table lookup with a made-up index (target is no entry of the table)"


def slot_readers(binp, addrs):
    if not addrs:
        return {}
    doc = json.loads(spike(["rzaxt", binp], "\n".join(hex(a) for a in addrs)))
    return {int(a, 16): {x["from"] for x in v} for a, v in doc["axtj"].items()}


CONTROL = re.compile(r"^(b|br|ret|retaa|retab|braa|brab|braaz|brabz|b\.\w+|cbz|cbnz|tbz|tbnz)$")


def jumped_only(binp, f, info):
    """Whether the block holding `f` is entered only by jumps: walking back,
    the first control transfer is an unconditional `b`/`ret`/`br` (so no
    fall-through reaches it, and register values before that instruction do
    not flow into the block)."""
    back = [f - 4 * i for i in range(1, 33)]
    ins = insn_info(binp, back)
    for a in back:
        i = ins.get(a)
        if i is None or not i["code"]:
            return False
        if CONTROL.match(i["mn"]):
            return i["mn"] in ("b", "br", "ret", "retaa", "retab", "braa", "brab", "braaz", "brabz")
    return False


def classify_dropped(ref, ins, ours_from, sections, ours_to=None):
    """Why a Rizin reference is not one our analysis reports."""
    f, t, ty = ref
    mn, text = ins["mn"], ins["text"]
    if ins["code"] and LOADS.match(mn):
        la = load_address(f, ins)
        s = section_at(sections, la) if la is not None else None
        if s and s["zerofill"] and t != la:
            return "value read from zero-fill memory (no file bytes there)"
    if ty == "UNKNOWN":
        return "aav: __TEXT value read as pointer (" + ("Mach header" if ins["sect"] == "-" else "data section") + ")"
    if not ins["code"]:
        return "data decoded as code (" + ("Mach header" if ins["sect"] == "-" else ins["sect"].split(".")[-1]) + ")"
    if mn in ("bl", "b") and branch_target(f, text) not in (None, t):
        return "branch whose encoded target is another address"
    if ty == "CODE" and not BRANCH.match(mn):
        return "ObjC selector->IMP guess on a non-branch"
    if mn == "adrp":
        if any(f < g <= f + 64 for g in ours_to.get(t, ())):
            return "ADRP@ZERO"
        return "ADRP page base (the add/ldr after it makes the real reference)"
    if mn == "adr" and ty == "STRING":
        return "UNCLASSIFIED"
    if (t in imm_values(text) or (t & 0xFFFFFFFF) in imm_values(text)) and not (
            ins["regs"] and base_reg(text) in ins["regs"] and ins["regs"][base_reg(text)] == 0):
        return "immediate/displacement taken as an absolute address"
    if mn == "invalid" or mn.startswith("udf"):
        return "undecodable word inside a code section (data in code)"
    if re.search(r"\bsp\b", text) and not LOADS.match(mn):
        return "stack access emulated with a made-up SP"
    base = base_reg(text)
    regs = ins["regs"]
    literal = "$" in text
    if LOADS.match(mn) and narrow_load(mn, text) and (literal or (regs and base in regs)):
        return "value of a non-pointer (<= 32-bit) load taken as an address"
    if re.match(r"^(add|sub)\s+x\d+,\s*x\d+,\s*[xw]\d+", text) or re.search(r"\[x\d+,\s*[xw]\d+", text):
        m = re.search(r"\[x(\d+),", text)
        if m and regs is not None and int(m.group(1)) in regs:
            return "TABLE:" + hex(regs[int(m.group(1))])
        return "index register value made up (register + register address)"
    if base == 31:
        return "stack access emulated with a made-up SP"
    if base is not None and regs is not None:
        if base in regs:
            return "MISSED: base register differs from our dataflow's (path-dependent value)"
        return "register not set by any path to the instruction (emulation leftover)"
    if regs is None:
        return "outside our analysed code regions"
    if not LOADS.match(mn) and not BRANCH.match(mn) and mn not in ("adr", "adrp"):
        return "arithmetic on registers the code never set to an address"
    return "UNCLASSIFIED"


def classify_extra(ref, ins, rz_fcns):
    f, t, ty = ref
    mn = ins["mn"]
    if not in_ranges(rz_fcns, f) and not BRANCH.match(mn):
        return "outside every Rizin function (Rizin emulates only functions)"
    if LOADS.match(mn):
        return "load through a register Rizin's emulation path lost"
    if mn == "add":
        return "add on a register Rizin's emulation path lost"
    if mn == "adr":
        return "adr Rizin's emulation skipped"
    if mn in ("br", "blr", "braa", "blraa", "braaz", "blraaz"):
        return "indirect branch to a loaded pointer"
    return "UNCLASSIFIED"


def ranges_of(aflj):
    rs = sorted((f["offset"], f["offset"] + max(f.get("size", 0), 1)) for f in aflj or [])
    return rs


def in_ranges(rs, a):
    import bisect
    i = bisect.bisect_right(rs, (a, float("inf"))) - 1
    # functions may overlap; check a few back
    for j in range(i, max(-1, i - 8), -1):
        if rs[j][0] <= a < rs[j][1]:
            return True
    return False


def compare(name, examples):
    gz = os.path.join(ROOT, "testdata", "golden", name + ".json.gz")
    with gzip.open(gz, "rt") as fh:
        d = json.load(fh)
    binp = os.path.join(ROOT, "testdata", "bin", name)
    queries = {}
    for k in KEYS:
        for a, lst in (d.get(k) or {}).items():
            if isinstance(lst, dict):
                continue
            queries.setdefault(int(a, 16), (k, lst or []))
    ours_doc = json.loads(spike(["rzaxt", binp], "\n".join(hex(a) for a in queries)))
    ours = {int(a, 16): v for a, v in ours_doc["axtj"].items()}
    rz_fcns = ranges_of(d.get("aflj"))

    res = collections.Counter()
    dropped = collections.Counter()
    extras = collections.Counter()
    ex_drop = collections.defaultdict(list)
    ex_extra = collections.defaultdict(list)
    type_mis = collections.Counter()
    pending_drop, pending_extra, pending_type = [], [], []
    for q, (k, rz) in queries.items():
        mine = ours.get(q, [])
        rz_by = {x["from"]: x for x in rz}
        my_by = {x["from"]: x for x in mine}
        res["rizin"] += len(rz)
        res["ours"] += len(mine)
        if [x["from"] for x in rz] != sorted(x["from"] for x in rz):
            res["rizin_unsorted_lists"] += 1
        for f, x in rz_by.items():
            if f in my_by:
                res["matched"] += 1
                if my_by[f]["type"] == x["type"]:
                    res["type_ok"] += 1
                else:
                    type_mis[(x["type"], my_by[f]["type"])] += 1
                    pending_type.append((k, (f, q, x["type"] + "->" + my_by[f]["type"])))
            else:
                pending_drop.append((k, (f, q, x["type"])))
        for f, x in my_by.items():
            if f not in rz_by:
                pending_extra.append((k, (f, q, x["type"])))
        common = [f for f in (x["from"] for x in mine) if f in rz_by]
        if common == [f for f in (x["from"] for x in rz) if f in my_by]:
            res["order_ok_lists"] += 1
        res["lists"] += 1
    froms_ours = collections.defaultdict(set)
    for q, v in ours.items():
        for x in v:
            froms_ours[x["from"]].add(x["to"])
    info = insn_info(binp, sorted({r[1][0] for r in pending_drop + pending_extra + pending_type}))
    ex_type = collections.defaultdict(list)
    for k, r in pending_type:
        if len(ex_type[r[2]]) < examples:
            ex_type[r[2]].append(f"{name[:14]} {k[5:]} {r[0]:#x}->{r[1]:#x} `{info[r[0]]['text']}` [{info[r[0]]['sect']}]")
    ours_to = {q: {x["from"] for x in v} for q, v in ours.items()}
    classes = [classify_dropped(r, info[r[0]], froms_ours.get(r[0]), ours_doc["sections"], ours_to) for _, r in pending_drop]
    tables = sorted({int(c[6:], 16) for c in classes if c.startswith("TABLE:")})
    ptrs = pointer_info(binp, sorted({t + i * w for t in tables for i in range(TABLE_MAX) for w in (4, 8)}))
    slot_from = slot_readers(binp, sorted({t + 8 * i for t in tables for i in range(TABLE_MAX)}))
    second = sorted({p for p, _ in ptrs.values() if p is not None} - set(ptrs))
    ptrs.update(pointer_info(binp, second))
    for i, (k, r) in enumerate(pending_drop):
        c = classes[i]
        if c.startswith("TABLE:"):
            t = int(c[6:], 16)
            n = sum(1 for j in range(TABLE_MAX) if r[0] in slot_from.get(t + 8 * j, ()))
            c = classes[i] = table_class(t, r[1], ptrs, n if n > 1 else None)
    # Loads whose base register Rizin knows differently: either it came from
    # a table read Rizin made up an index for (the instruction before), or
    # Rizin carried it linearly into a block only jumps reach.
    made_up = {(r[0], r[1]) for (_, r), c in zip(pending_drop, classes) if c.startswith(("table lookup", "table entry beyond"))}
    for i, (k, r) in enumerate(pending_drop):
        c = classes[i]
        if c.startswith("MISSED: base register"):
            if (r[0] - 4, r[1]) in made_up:
                c = "load through a pointer Rizin read from a made-up table entry"
            elif jumped_only(binp, r[0], info):
                c = "register value carried across an unconditional branch (block only jumped to; every jump sets it otherwise)"
        dropped[c] += 1
        if len(ex_drop[c]) < examples:
            ex_drop[c].append(f"{name[:14]} {k[5:]} {r[0]:#x}->{r[1]:#x} {r[2]} `{info[r[0]]['text']}` [{info[r[0]]['sect']}]")
    for k, r in pending_extra:
        c = classify_extra(r, info[r[0]], rz_fcns)
        extras[c] += 1
        if len(ex_extra[c]) < examples:
            ex_extra[c].append(f"{name[:14]} {k[5:]} {r[0]:#x}->{r[1]:#x} {r[2]} `{info[r[0]]['text']}` [{info[r[0]]['sect']}]")
    return {
        "name": name,
        "res": res,
        "dropped": dropped,
        "extras": extras,
        "type_mis": type_mis,
        "ex_drop": ex_drop,
        "ex_extra": ex_extra,
        "ex_type": ex_type,
        "build_s": ours_doc["build_s"],
        "query_us": ours_doc["query_us"],
        "memory_mb": ours_doc["memory_bytes"] / 1e6,
        "refs": ours_doc["refs"],
    }


def pct(a, b):
    return f"{100.0 * a / b:6.2f}%" if b else "   n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--json")
    a = ap.parse_args()
    gold = os.path.join(ROOT, "testdata", "golden")
    names = a.names or sorted(f[:-8] for f in os.listdir(gold) if f.endswith(".json.gz"))
    tot = collections.Counter()
    tdrop, textra, ttype = collections.Counter(), collections.Counter(), collections.Counter()
    exd, exe, ext = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    rows = []
    print(f"{'binary':44} {'rizin':>8} {'ours':>8} {'match':>8} {'missed':>6} {'recall':>8} {'type':>8} {'order':>8} "
          f"{'dropped':>8} {'extra':>7} {'build':>7} {'us/q':>6} {'MB':>6}")
    for n in names:
        r = compare(n, a.examples)
        res = r["res"]
        missed = sum(v for c, v in r["dropped"].items() if c.startswith(("MISSED", "UNCLASSIFIED")))
        real = res["matched"] + missed
        print(f"{n[:44]:44} {res['rizin']:8} {res['ours']:8} {res['matched']:8} {missed:6} {pct(res['matched'], real):>8} "
              f"{pct(res['type_ok'], res['matched']):>8} {pct(res['order_ok_lists'], res['lists']):>8} "
              f"{sum(r['dropped'].values()) - missed:8} {sum(r['extras'].values()):7} {r['build_s']:6.2f}s "
              f"{r['query_us']:6.1f} {r['memory_mb']:6.1f}")
        sys.stdout.flush()
        tot.update(res)
        tdrop.update(r["dropped"])
        textra.update(r["extras"])
        ttype.update(r["type_mis"])
        for c, v in r["ex_drop"].items():
            exd[c].extend(v[: max(0, a.examples - len(exd[c]))])
        for c, v in r["ex_type"].items():
            ext[c].extend(v[: max(0, a.examples - len(ext[c]))])
        for c, v in r["ex_extra"].items():
            exe[c].extend(v[: max(0, a.examples - len(exe[c]))])
        rows.append({k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in r.items()
                     if k not in ("ex_drop", "ex_extra", "ex_type", "type_mis")})
    missed = sum(v for c, v in tdrop.items() if c.startswith(("MISSED", "UNCLASSIFIED")))
    real = tot["matched"] + missed
    print(f"\nTOTAL rizin {tot['rizin']} ours {tot['ours']} matched {tot['matched']} missed-real {missed} "
          f"recall {pct(tot['matched'], real)} type {pct(tot['type_ok'], tot['matched'])} "
          f"order {pct(tot['order_ok_lists'], tot['lists'])} (rizin lists unsorted: {tot['rizin_unsorted_lists']})")
    print("\nType disagreements (rizin, ours):")
    for (x, y), n in ttype.most_common():
        print(f"  {n:8}  {x} -> {y}")
        for e in ext[f"{x}->{y}"]:
            print(f"              {e}")
    print("\nRizin references dropped, by reason:")
    for c, n in tdrop.most_common():
        print(f"  {n:8}  {c}")
        for e in exd[c]:
            print(f"              {e}")
    print("\nOur extra references, by class:")
    for c, n in textra.most_common():
        print(f"  {n:8}  {c}")
        for e in exe[c]:
            print(f"              {e}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"binaries": rows, "dropped": dict(tdrop), "extras": dict(textra)}, fh, indent=1)


if __name__ == "__main__":
    main()
