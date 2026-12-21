"""Compare machoxide against Rizin `aaa` on real binaries.

Two steps, because Rizin and machoxide usually live in different environments:

    # 1. In an environment with the `rizin` Python bindings (e.g. the consuming application's):
    python parity_rizin.py dump  <macho> <out.json> [--max-strings N]
    # 2. In an environment with machoxide installed:
    python parity_rizin.py compare <macho> <out.json>

The dump uses the Rizin settings the consuming application uses, then records
imports, ObjC classes, functions, strings and, for a sample of strings and every
import stub, the references `axtj` reports plus the opcode at each source.

Parity is NOT "identical to Rizin": Rizin reports references from loads through
registers it cannot resolve. The bar is (a) every Rizin reference whose source
instruction actually computes the target is found, and (b) every other
difference is listed so it can be explained.
"""

from __future__ import annotations

import collections
import json
import random
import re
import sys

RIZIN_SETTINGS = [
    "log.level=5", "analysis.jmp.ref=false", "analysis.cc=arm64", "analysis.strings=false",
    "analysis.calls=false", "analysis.timeout=300", "analysis.esil=false", "asm.cmt.esil=false",
    "analysis.arch=arm", "asm.arch=arm",
]
STRING_SECTIONS = ("__cstring", "__objc_methname", "__objc_classname", "__objc_methtype", "__oslogstring")


def _j(core, cmd):
    out = core.cmd_str(cmd)
    try:
        return json.loads(out) if out else []
    except json.JSONDecodeError:
        return []


def dump(path: str, out_path: str, max_strings: int = 1500) -> None:
    import rizin  # noqa: PLC0415 - only needed for this step

    core = rizin.RzCore()
    for s in RIZIN_SETTINGS:
        core.cmd_str("e " + s)
    core.file_open_load(path)
    core.cmd_str("aaa")
    imports = _j(core, "iij")
    classes = _j(core, "icj")
    functions = _j(core, "aflj")
    strings = [s for s in _j(core, "izzj") if any(str(s.get("section", "")).endswith(x) for x in STRING_SECTIONS)]
    rng = random.Random(1234)
    sample = strings if len(strings) <= max_strings else rng.sample(strings, max_strings)

    def refs_to(addr):
        out = []
        for x in _j(core, f"axtj @ {addr}"):
            op = _j(core, f"pdj 1 @ {x['from']}")
            out.append({"from": x["from"], "type": x.get("type"), "opcode": (op[0].get("opcode") if op else None)})
        return out

    string_refs = [{"vaddr": s["vaddr"], "string": s.get("string", ""), "refs": refs_to(s["vaddr"])} for s in sample]
    import_refs = [{"name": i.get("name"), "plt": i.get("plt"), "refs": refs_to(i["plt"])} for i in imports if i.get("plt")]
    json.dump({
        "imports": [{"name": i.get("name"), "plt": i.get("plt"), "lib": i.get("libname")} for i in imports],
        "classes": [{"name": c.get("classname"), "methods": [m.get("name") for m in c.get("methods", [])]} for c in classes],
        "functions": [{"offset": f.get("offset"), "name": f.get("name"), "size": f.get("size"), "cc": f.get("cc")} for f in functions],
        "strings": [{"vaddr": s["vaddr"], "section": s.get("section"), "string": s.get("string")} for s in strings],
        "string_refs": string_refs,
        "import_refs": import_refs,
    }, open(out_path, "w"))


_IMM_TAIL = re.compile(r",\s*(0x[0-9a-f]+|\d+)$")


def classify(opcode: str | None) -> str:
    """Rizin reference source → "real" (the instruction computes the target),
    "noise" (it cannot: ADRP page alone, stack/register forms), or "ambiguous"
    (register-based load/store whose base may or may not hold a computed page)."""
    if not opcode:
        return "noise"
    mnem = opcode.split()[0]
    if mnem in ("adr", "bl", "b"):
        return "real"
    if mnem == "add":
        return "real" if _IMM_TAIL.search(opcode) and "sp," not in opcode else "noise"
    if mnem.startswith(("ldr", "str", "ldur", "stur")):
        if "[" not in opcode:
            return "real"  # literal load
        base = opcode.split("[", 1)[1].split(",")[0].split("]")[0].strip()
        if base in ("sp", "x29", "fp"):
            return "noise"
        return "ambiguous"
    return "noise"


def _norm_ours(n):
    """Our raw symbol name in Rizin's spelling: class-ref prefix dropped, then one
    leading underscore stripped (Rizin strips exactly one)."""
    n = n.replace("_OBJC_CLASS_$_", "").replace("_OBJC_METACLASS_$_", "")
    return n[1:] if n.startswith("_") else n


def compare(path: str, dump_path: str) -> int:
    import machoxide  # noqa: PLC0415

    rz = json.load(open(dump_path))
    m = machoxide.MachO.open(path)
    m.prewarm()
    report: dict = {}

    ours_imp = {_norm_ours(i["name"]) for i in m.imports()}
    rz_names = {i["name"] for i in rz["imports"] if i["name"]}
    # Rizin demangles Swift symbols; we keep them mangled (`$s...`).
    swift_demangled = {n for n in rz_names if "." in n or "(" in n or " " in n or (n[:1].isupper() and n not in ours_imp)}
    rz_plain = rz_names - swift_demangled
    report["imports"] = {"rizin": len(rz_names), "ours": len(ours_imp), "rizin_swift_demangled": len(swift_demangled),
                         "missing": sorted(rz_plain - ours_imp)[:20], "missing_count": len(rz_plain - ours_imp)}

    ours_cls = {c["name"]: c for c in m.objc_classes()}
    rz_cls = {c["name"]: c for c in rz["classes"] if c["name"]}
    missing_cls = sorted(set(rz_cls) - set(ours_cls))
    meth_missing = meth_total = 0
    meth_examples = []
    for name, c in rz_cls.items():
        if name not in ours_cls:
            continue
        ours_m = {x["name"] for x in ours_cls[name]["instance_methods"] + ours_cls[name]["class_methods"]}
        for meth in c["methods"]:
            meth_total += 1
            if meth not in ours_m:
                meth_missing += 1
                if len(meth_examples) < 10:
                    meth_examples.append(f"{name} {meth}")
    report["objc"] = {"rizin_classes": len(rz_cls), "ours_classes": len(ours_cls), "missing_classes": missing_cls[:20],
                      "missing_count": len(missing_cls), "rizin_methods": meth_total, "missing_methods": meth_missing,
                      "missing_method_examples": meth_examples}

    ours_fns = {f["addr"]: f for f in m.functions(with_cc=True)}
    code = [s for s in m.sections if s["name"] in ("__TEXT.__text",)]
    in_text = lambda a: any(s["addr"] <= a < s["addr"] + s["size"] for s in code)
    rz_fn = {f["offset"]: f for f in rz["functions"] if not str(f["name"]).startswith(("sym.imp.", "reloc."))}
    rz_text_starts = {a for a in rz_fn if in_text(a)}
    cc_same = cc_cmp = 0
    cc_diff = []
    for a, f in rz_fn.items():
        o = ours_fns.get(a)
        if o and f.get("size") == o["size"] and f.get("cc") is not None:
            cc_cmp += 1
            if f["cc"] == o["cc"]:
                cc_same += 1
            elif len(cc_diff) < 5:
                cc_diff.append((hex(a), f["cc"], o["cc"]))
    report["functions"] = {"rizin": len(rz_fn), "ours": len(ours_fns), "both": len(set(rz_fn) & set(ours_fns)),
                           "rizin_only_outside_text": len(set(rz_fn) - set(ours_fns) - rz_text_starts),
                           "rizin_only_in_text": len(rz_text_starts - set(ours_fns)),
                           "ours_only": len(set(ours_fns) - set(rz_fn)),
                           "cc_compared": cc_cmp, "cc_equal": cc_same, "cc_diff_examples": cc_diff}

    ours_list = sorted((s["vaddr"], s["length"]) for s in m.strings())
    ours_str = {a for a, _ in ours_list}
    rz_str = {s["vaddr"] for s in rz["strings"]}
    import bisect
    starts = [a for a, _ in ours_list]

    def inside_ours(a):
        i = bisect.bisect_right(starts, a) - 1
        return i >= 0 and a < ours_list[i][0] + max(1, ours_list[i][1])

    absent = [s for s in rz["strings"] if s["vaddr"] not in ours_str]
    truly = [s for s in absent if not inside_ours(s["vaddr"])]
    report["strings"] = {"rizin": len(rz_str), "ours": len(ours_str), "rizin_start_not_ours": len(absent),
                         "of_which_inside_one_of_ours": len(absent) - len(truly), "missing": len(truly),
                         "missing_examples": [s["string"][:60] for s in truly][:10]}

    def ref_recall(groups):
        """groups: iterable of (target addr, rizin refs, our from-set, label)."""
        c = collections.Counter()
        missed, amb_missed, extra = [], [], 0
        for _, refs, ours, label in groups:
            rz_from = set()
            for r in refs:
                rz_from.add(r["from"])
                k = classify(r["opcode"])
                hit = r["from"] in ours
                c[(k, hit)] += 1
                if not hit and k == "real" and len(missed) < 12:
                    missed.append(f"{hex(r['from'])} {r['opcode']} -> {label}")
                if not hit and k == "ambiguous" and len(amb_missed) < 6:
                    amb_missed.append(f"{hex(r['from'])} {r['opcode']} -> {label}")
            extra += len(ours - rz_from)
        real = c[("real", True)] + c[("real", False)]
        return {"rizin_real": real, "found_real": c[("real", True)],
                "recall_real": round(c[("real", True)] / real, 4) if real else None,
                "rizin_ambiguous": c[("ambiguous", True)] + c[("ambiguous", False)], "found_ambiguous": c[("ambiguous", True)],
                "rizin_noise": c[("noise", True)] + c[("noise", False)], "noise_we_also_report": c[("noise", True)],
                "ours_not_in_rizin": extra, "missed_real": missed, "missed_ambiguous": amb_missed}

    report["string_xrefs"] = ref_recall(
        (s["vaddr"], s["refs"], {x["from"] for x in m.string_xrefs_at(s["vaddr"])}, repr(s["string"][:40])) for s in rz["string_refs"])
    report["import_xrefs"] = ref_recall(
        (i["plt"], i["refs"], {x["from"] for x in m.xrefs_to(i["plt"])}, i["name"]) for i in rz["import_refs"])
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "dump":
        n = int(sys.argv[sys.argv.index("--max-strings") + 1]) if "--max-strings" in sys.argv else 1500
        dump(sys.argv[2], sys.argv[3], n)
    elif len(sys.argv) == 4 and sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    else:
        print(__doc__)
        sys.exit(2)
