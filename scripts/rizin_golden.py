"""Record what Rizin answers, under the settings of the application being
replaced, for every command that application sends. The output is the
reference mach-o-xide is diffed against (scripts/golden_compare.py).

Run in an environment with the Rizin bindings, naming a factory that opens a
Rizin core configured exactly as that application does:

    python -I rizin_golden.py <macho> <out.json.gz> --core-factory pkg.mod:func [--timeout 300]

The factory is called as `func(path, analysis_timeout=seconds)` and must
return an object with `cmd_str(command)` and `cons.is_breaked()`.

Full results: iij, icj, izzj, aflj. Sampled (deterministically, by stride):
afij, pdfj, pdc, pdd, and axtj at strings, import stubs and functions.
"""

from __future__ import annotations

import argparse
import gzip
import json
import resource
import sys
import time


def stride(items, n):
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("macho")
    ap.add_argument("out")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--core-factory", required=True,
                    help="module:function returning a configured Rizin core for a path")
    ap.add_argument("--axt-strings", type=int, default=3000)
    ap.add_argument("--axt-functions", type=int, default=400)
    a = ap.parse_args()

    import importlib

    module_name, _, func_name = a.core_factory.partition(":")
    if not module_name or not func_name:
        ap.error("--core-factory must look like module:function")
    _rz_core_for_file = getattr(importlib.import_module(module_name), func_name)

    def js(core, cmd):
        raw = core.cmd_str(cmd)
        try:
            return json.loads(raw) if raw else None
        except json.JSONDecodeError:
            return {"_unparsed": raw[:2000]}

    out: dict = {"binary": a.macho, "timing": {}}
    t = time.monotonic()
    core = _rz_core_for_file(a.macho, analysis_timeout=a.timeout)
    out["timing"]["load_s"] = time.monotonic() - t
    t = time.monotonic()
    core.cmd_str("aaa")
    out["timing"]["aaa_s"] = time.monotonic() - t
    out["timing"]["timed_out"] = bool(core.cons.is_breaked())

    t = time.monotonic()
    for cmd in ("iij", "icj", "izzj", "aflj"):
        out[cmd] = js(core, cmd)
    out["timing"]["lists_s"] = time.monotonic() - t

    fns = sorted(out["aflj"] or [], key=lambda f: f["offset"])
    out["afij"] = {hex(f["offset"]): js(core, f"afij @ {hex(f['offset'])}") for f in stride(fns, 60)}
    small = [f for f in fns if 0 < f.get("size", 0) <= 2000]
    out["pdfj"] = {hex(f["offset"]): js(core, f"pdfj @ {hex(f['offset'])}") for f in stride(small, 25)}
    out["pdc"] = {hex(f["offset"]): core.cmd_str(f"pdc @ {hex(f['offset'])}") for f in stride(small, 5)}
    out["pdd"] = {hex(f["offset"]): core.cmd_str(f"pdd @ {hex(f['offset'])}") for f in stride(small, 2)}

    t = time.monotonic()
    strings = sorted(out["izzj"] or [], key=lambda s: s.get("vaddr", 0))
    out["axtj_strings"] = {hex(s["vaddr"]): js(core, f"axtj @ {hex(s['vaddr'])}")
                           for s in stride(strings, a.axt_strings) if s.get("vaddr")}
    stubs = sorted({i["plt"] for i in (out["iij"] or []) if i.get("plt")})
    out["axtj_imports"] = {hex(p): js(core, f"axtj @ {hex(p)}") for p in stubs}
    out["axtj_functions"] = {hex(f["offset"]): js(core, f"axtj @ {hex(f['offset'])}")
                             for f in stride(fns, a.axt_functions)}
    out["timing"]["axt_s"] = time.monotonic() - t
    out["timing"]["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024)
    with gzip.open(a.out, "wt") as f:
        json.dump(out, f)
    print(f"{a.macho}: aaa {out['timing']['aaa_s']:.1f}s rss {out['timing']['peak_rss_bytes']/1e9:.2f}GB "
          f"fns {len(fns)} strings {len(strings)} imports {len(out['iij'] or [])}")


if __name__ == "__main__":
    main()
