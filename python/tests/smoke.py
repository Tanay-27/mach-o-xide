"""Import smoke test for an installed machoxide wheel.

Builds a tiny synthetic arm64 Mach-O in memory (no third-party binaries in the
repo), opens it, and checks strings, functions and references. Any paths given
on the command line are opened too and summarised (local testdata).

usage: python -I python/tests/smoke.py [macho ...]
"""

import os
import struct
import sys
import tempfile

import machoxide

BASE = 0x1_0000_0000
TEXT_OFF, CSTR_OFF, STARTS_OFF, FILE_SIZE = 0x200, 0x240, 0x280, 0x300
STARTS = bytes([0x80, 0x04, 0x00])  # ULEB deltas from __TEXT: one function at +0x200
MESSAGE = b"mach-o-xide smoke string\0"


def synthetic_macho() -> bytes:
    def section(sect, seg, off, size, flags):
        return struct.pack("<16s16sQQIIIIIIII", sect, seg, BASE + off, size, off, 2, 0, 0, flags, 0, 0, 0)

    code = struct.pack(
        "<III",
        0x90000000,  # adrp x0, 0x100000000
        0x91000000 | (CSTR_OFF << 10),  # add x0, x0, #0x240
        0xD65F03C0,  # ret
    )
    sects = section(b"__text", b"__TEXT", TEXT_OFF, len(code), 0x80000400) + section(
        b"__cstring", b"__TEXT", CSTR_OFF, len(MESSAGE), 0x2
    )
    seg = struct.pack("<II16sQQQQiiII", 0x19, 72 + len(sects), b"__TEXT", BASE, 0x4000, 0, FILE_SIZE, 5, 5, 2, 0) + sects
    main = struct.pack("<IIQQ", 0x80000028, 24, TEXT_OFF, 0)  # LC_MAIN
    starts = struct.pack("<IIII", 0x26, 16, STARTS_OFF, len(STARTS))  # LC_FUNCTION_STARTS
    cmds = seg + main + starts
    header = struct.pack("<IiiIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 3, len(cmds), 0x200085, 0)
    out = bytearray(FILE_SIZE)
    out[: len(header) + len(cmds)] = header + cmds
    out[TEXT_OFF : TEXT_OFF + len(code)] = code
    out[CSTR_OFF : CSTR_OFF + len(MESSAGE)] = MESSAGE
    out[STARTS_OFF : STARTS_OFF + len(STARTS)] = STARTS
    return bytes(out)


def check_synthetic() -> None:
    data = synthetic_macho()
    assert machoxide.looks_like_macho(data)
    assert not machoxide.looks_like_macho(b"not a mach-o")
    try:
        machoxide.MachO.from_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 8)
    except machoxide.MachOError:
        pass
    else:
        raise AssertionError("a truncated header must raise MachOError")

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "smoke")
        with open(path, "wb") as f:
            f.write(data)
        m = machoxide.MachO.open(path)
        strings = [s["string"] for s in m.strings()]
        assert MESSAGE.rstrip(b"\0").decode() in strings, strings
        assert m.function_count >= 1, m.function_count
        refs = m.xrefs_to(BASE + CSTR_OFF)
        assert any(x["from"] in (BASE + TEXT_OFF, BASE + TEXT_OFF + 4) for x in refs), refs
        rz = m.rz_strings()
        assert len(rz) >= 1
        assert len(m.rz_functions()) >= 1
        check_table_filters(rz, m.rz_functions())
        afij = m.rz_afij(BASE + TEXT_OFF)
        assert afij and all(f["signature"] == f["name"] + "();" for f in afij), afij
        assert isinstance(m.rz_axtj(BASE + CSTR_OFF), list)
        m.prewarm()
        print(f"synthetic ok: {len(strings)} string(s), {m.function_count} function(s), refs {refs}")


def check_table_filters(rz, fns) -> None:
    """`in_sections` and `filtered` select exactly what a scan of `rows` does."""
    rows = rz.rows(0, len(rz))
    labels = rz.section_labels()
    assert all(r[3] in labels or r[3] == "" for r in rows), (labels, rows)
    for wanted in [[], labels, labels[:1], labels[1:], ["no.such.section"]]:
        for unlabelled in (False, True):
            got = rz.in_sections(wanted, unlabelled)
            want = [i for i, r in enumerate(rows) if r[3] in wanted or (unlabelled and r[3] == "")]
            assert got == want, (wanted, unlabelled, got, want)

    frows = fns.rows(0, len(fns))

    def sample(values):
        values = sorted(values)
        return values[:: max(1, len(values) // 16)] + values[-1:]

    assert fns.filtered() == list(range(len(frows)))
    for size in sample({r[2] for r in frows}) + [0, 2**64, -1]:
        assert fns.filtered(min_size=size) == [i for i, r in enumerate(frows) if r[2] >= size]
        assert fns.filtered(max_size=size) == [i for i, r in enumerate(frows) if r[2] <= size]
    for cc in sample({r[3] for r in frows}) + [-(2**63) - 1, 2**63]:
        assert fns.filtered(min_cc=cc) == [i for i, r in enumerate(frows) if r[3] >= cc]
        assert fns.filtered(max_cc=cc) == [i for i, r in enumerate(frows) if r[3] <= cc]
    for nbbs in sample({r[4] for r in frows}) + [0, 2**32]:
        assert fns.filtered(min_nbbs=nbbs, max_nbbs=nbbs) == [i for i, r in enumerate(frows) if r[4] == nbbs]


def summarise(path: str) -> None:
    m = machoxide.MachO.open(path)
    st, fn = m.rz_strings(), m.rz_functions()
    check_table_filters(st, fn)
    m.prewarm()
    print(f"{os.path.basename(path)}: {len(st)} rz strings, {len(fn)} rz functions, stats {m.stats}")


if __name__ == "__main__":
    print(f"machoxide {machoxide.__version__} from {machoxide.__file__}")
    check_synthetic()
    for p in sys.argv[1:]:
        summarise(p)
