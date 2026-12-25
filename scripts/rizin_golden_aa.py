"""Record what Rizin's `aa` alone, run to completion, answers for a Mach-O:
the reference for mach-o-xide's aa-only profile (scripts/aa_compare.py).

The core is opened with the settings below, the settings this reference is
recorded with; then `aa`, `icj`, `aflj` (and `aaa` + `aflj` again when `aa`
found fewer than 10 functions), then `afbj @ addr` for the most complex
functions and a sample of the rest. A nonzero `analysis.timeout` makes the
result depend on machine speed; here the timeout is 0, which Rizin treats as
"no limit", so the dump is the deterministic end state.

    python -I rizin_golden_aa.py <macho> <out.json.gz> [--sample 300]

Recorded: timing (load, aa), icj, aflj, and afbj for every function with
cc > 80 plus a random sample (seeded by the file name, so reruns pick the
same functions). With fewer than 10 functions after `aa`, the same again
after `aaa` under "aaa".
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import resource
import sys
import time

SETTINGS = (
    "e log.level=5",
    "e analysis.jmp.ref=false",
    "e analysis.cc=arm64",
    "e analysis.strings=false",
    "e analysis.calls=false",
    "e analysis.timeout={timeout}",
    "e analysis.esil=false",
    "e asm.cmt.esil=false",
    "e analysis.arch=arm",
    "e asm.arch=arm",
    "e asm.parser=arm.pseudo",
)


def open_core(path: str, timeout: int):
    import rizin

    core = rizin.RzCore()
    for e in SETTINGS:
        core.cmd_str(e.format(timeout=timeout))
    core.file_open_load(path)
    return core


def js(core, cmd):
    raw = core.cmd_str(cmd)
    try:
        return json.loads(raw) if raw else None
    except json.JSONDecodeError:
        return {"_unparsed": raw[:2000]}


def blocks(core, fns, name, n):
    """afbj for every function with cc > 80 and `n` sampled others."""
    hot = [f for f in fns if f.get("cc", 0) > 80]
    rest = [f for f in fns if f.get("cc", 0) <= 80]
    rng = random.Random(name)
    pick = hot + (rng.sample(rest, n) if len(rest) > n else rest)
    return {hex(f["offset"]): js(core, f"afbj @ {hex(f['offset'])}") for f in sorted(pick, key=lambda f: f["offset"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("macho")
    ap.add_argument("out")
    ap.add_argument("--timeout", type=int, default=0)
    ap.add_argument("--sample", type=int, default=300)
    a = ap.parse_args()
    name = os.path.basename(a.macho)

    out: dict = {"binary": a.macho, "settings": [e.format(timeout=a.timeout) for e in SETTINGS], "timing": {}}
    t = time.monotonic()
    core = open_core(a.macho, a.timeout)
    out["timing"]["load_s"] = time.monotonic() - t
    t = time.monotonic()
    core.cmd_str("aa")
    out["timing"]["aa_s"] = time.monotonic() - t
    out["timing"]["timed_out"] = bool(core.cons.is_breaked())
    out["icj"] = js(core, "icj")
    out["aflj"] = js(core, "aflj")
    fns = out["aflj"] or []
    out["afbj"] = blocks(core, fns, name, a.sample)
    if len(fns) < 10:
        t = time.monotonic()
        core.cmd_str("aaa")
        out["timing"]["aaa_s"] = time.monotonic() - t
        fl = js(core, "aflj") or []
        out["aaa"] = {"aflj": fl, "afbj": blocks(core, fl, name, a.sample)}
    out["timing"]["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024)
    with gzip.open(a.out, "wt") as f:
        json.dump(out, f)
    print(f"{name}: aa {out['timing']['aa_s']:.1f}s rss {out['timing']['peak_rss_bytes']/1e9:.2f}GB "
          f"fns {len(fns)} afbj {len(out['afbj'])} timed_out {out['timing']['timed_out']}", flush=True)


if __name__ == "__main__":
    main()
