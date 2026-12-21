"""Generate core/src/rizin/unicode_tables.rs from public Unicode data.

Inputs (pinned by SHA-256; pass the directory holding them):

    DerivedGeneralCategory-16.0.0.txt  https://www.unicode.org/Public/16.0.0/ucd/extracted/DerivedGeneralCategory.txt
    Blocks-16.0.0.txt                  https://www.unicode.org/Public/16.0.0/ucd/Blocks.txt
    CP037.TXT                          https://www.unicode.org/Public/MAPPINGS/VENDORS/MICSFT/EBCDIC/CP037.TXT

Usage (from the repository root):

    python3 -I scripts/ucd_tables.py <input-dir> > core/src/rizin/unicode_tables.rs

The tables:
- PRIVATE_RANGES / FORMAT_RANGES / UNDEFINED_RANGES: maximal runs of code
  points with General_Category Co / Cf / Cn (code points the file does not
  list count as Cn); UNDEFINED_RANGES ends with 0x110000..=0xFFFFFFFF.
- BLOCKS: every Blocks.txt entry in file order.
- IBM037_TO_UNI: CP037 with the control area 0x00-0x1F kept as identity,
  0x20-0x3F unmapped (0) and 0xFF mapped to DEL.
- LATIN1_CLASS: a 7-way character class of each Latin-1 byte.
LATIN1_SCORE is not generated: it is re-exported from latin1_score.rs.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

PINNED = {
    "DerivedGeneralCategory-16.0.0.txt": "7676ab755a41ef82108460238569e60ad65c191ddafe61b36c6765ec1353f293",
    "Blocks-16.0.0.txt": "f3907b395d410f1b97342292ca6bc83dd12eb4b205f2a0c48efdef99e517d7b0",
    "CP037.TXT": "794ec1593c5bc95c2df9efb388ba8943b770db163a1076002cde647a268566b1",
}
LAST = 0x10FFFF


def read_pinned(d: str, name: str) -> str:
    with open(os.path.join(d, name), "rb") as f:
        raw = f.read()
    got = hashlib.sha256(raw).hexdigest()
    if got != PINNED[name]:
        sys.exit(f"{name}: SHA-256 {got} does not match the pinned {PINNED[name]}")
    return raw.decode("utf-8")


def data_lines(text: str):
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            yield line


def parse_range(field: str) -> tuple[int, int]:
    if ".." in field:
        a, b = field.split("..")
        return int(a, 16), int(b, 16)
    v = int(field, 16)
    return v, v


def general_categories(text: str) -> list[str]:
    gc = ["Cn"] * (LAST + 1)
    for line in data_lines(text):
        rng, cat = (p.strip() for p in line.split(";")[:2])
        a, b = parse_range(rng)
        for cp in range(a, b + 1):
            gc[cp] = cat
    return gc


def runs(gc: list[str], cat: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = None
    for cp, c in enumerate(gc):
        if c == cat:
            if start is None:
                start = cp
        elif start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, LAST))
    return out


def blocks(text: str) -> list[tuple[int, int, str]]:
    out = []
    for line in data_lines(text):
        rng, name = (p.strip() for p in line.split(";", 1))
        a, b = parse_range(rng)
        out.append((a, b, name))
    return out


def ibm037(text: str) -> list[int]:
    table: dict[int, int] = {}
    for line in data_lines(text):
        cols = line.split()
        if len(cols) >= 2 and cols[0].startswith("0x") and cols[1].startswith("0x"):
            table[int(cols[0], 16)] = int(cols[1], 16)
    if sorted(table) != list(range(256)):
        sys.exit("CP037.TXT does not map all 256 bytes")
    out = [table[b] for b in range(256)]
    for b in range(0x00, 0x20):
        out[b] = b
    for b in range(0x20, 0x40):
        out[b] = 0
    out[0xFF] = 0x7F
    return out


def latin1_class(b: int) -> int:
    if b in (0x09, 0x0A, 0x0D, 0x20, 0xA0):
        return 1
    if 0x30 <= b <= 0x39:
        return 2
    if 0x41 <= b <= 0x5A:
        return 3
    if 0x61 <= b <= 0x7A:
        return 4
    if 0xC0 <= b <= 0xFF and b not in (0xDF, 0xF7):
        return 5
    if 0x21 <= b <= 0x7E or 0xA1 <= b <= 0xBF or b in (0xDF, 0xF7):
        return 6
    return 0


def rust_ranges(name: str, rs: list[tuple[int, int]]) -> str:
    body = "".join(f"    (0x{a:x}, 0x{b:x}),\n" for a, b in rs)
    return f"pub(crate) const {name}: &[(u32, u32)] = &[\n{body}];\n"


TESTS = """
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_ends() {
        assert_eq!(PRIVATE_RANGES, &[(0xe000, 0xf8ff), (0xf0000, 0xffffd), (0x100000, 0x10fffd)]);
        assert_eq!(FORMAT_RANGES.len(), 21);
        assert_eq!(FORMAT_RANGES[0], (0xad, 0xad));
        assert_eq!(FORMAT_RANGES[20], (0xe0020, 0xe007f));
        assert_eq!(UNDEFINED_RANGES.len(), 732);
        assert_eq!(UNDEFINED_RANGES[730], (0x10fffe, 0x10ffff));
        assert_eq!(UNDEFINED_RANGES[731], (0x110000, 0xffff_ffff));
        assert!(UNDEFINED_RANGES.contains(&(0xfdd0, 0xfdef)));
        assert!(!UNDEFINED_RANGES.iter().any(|&(a, b)| a <= 0xd800 && 0xd800 <= b));
        assert_eq!(BLOCKS.len(), 338);
        assert_eq!(BLOCKS[0], (0x0, 0x7f, "Basic Latin"));
        assert_eq!(BLOCKS[337], (0x100000, 0x10ffff, "Supplementary Private Use Area-B"));
        for t in [PRIVATE_RANGES, FORMAT_RANGES, UNDEFINED_RANGES] {
            assert!(t.windows(2).all(|w| w[0].1 < w[1].0));
        }
    }

    #[test]
    fn ibm037() {
        for (b, &u) in IBM037_TO_UNI.iter().enumerate().take(0x20) {
            assert_eq!(u, b as u32);
        }
        assert!(IBM037_TO_UNI[0x20..0x40].iter().all(|&v| v == 0));
        for (b, u) in [(0x40, 0x20), (0x4b, 0x2e), (0x81, 0x61), (0xc1, 0x41), (0xf0, 0x30), (0x5a, 0x21), (0xe0, 0x5c), (0xff, 0x7f)] {
            assert_eq!(IBM037_TO_UNI[b], u);
        }
    }

    #[test]
    fn latin1_classes() {
        for (b, c) in [(0x0b, 0), (0x0c, 0), (0x09, 1), (0xa0, 1), (0x35, 2), (0x51, 3), (0x71, 4), (0xd7, 5), (0xdf, 6), (0xf7, 6), (0xff, 5), (0x7f, 0), (0x40, 6), (0xbf, 6)] {
            assert_eq!(LATIN1_CLASS[b], c, "byte {b:#x}");
        }
    }
}
"""


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = sys.argv[1]
    gc = general_categories(read_pinned(d, "DerivedGeneralCategory-16.0.0.txt"))
    private = runs(gc, "Co")
    fmt = runs(gc, "Cf")
    undefined = runs(gc, "Cn") + [(0x110000, 0xFFFFFFFF)]
    blk = blocks(read_pinned(d, "Blocks-16.0.0.txt"))
    ebc = ibm037(read_pinned(d, "CP037.TXT"))
    cls = [latin1_class(b) for b in range(256)]

    out = [
        "// @generated by scripts/ucd_tables.py from the Unicode Character Database 16.0\n",
        "// (DerivedGeneralCategory.txt, Blocks.txt) and the Unicode.org CP037.TXT mapping\n",
        "// (Unicode License v3). Do not edit by hand.\n",
        "//! Character tables for the `izzj` string scanner.\n\n",
        "pub(crate) use super::latin1_score::LATIN1_SCORE;\n\n",
        "/// General_Category Co (private use), maximal runs.\n",
        rust_ranges("PRIVATE_RANGES", private),
        "\n/// General_Category Cf (format), maximal runs.\n",
        rust_ranges("FORMAT_RANGES", fmt),
        "\n/// General_Category Cn (unassigned, noncharacters included), maximal runs,\n",
        "/// then everything above U+10FFFF.\n",
        rust_ranges("UNDEFINED_RANGES", undefined),
        "\n/// Unicode blocks in Blocks.txt order: (first, last, name).\n",
        "pub(crate) const BLOCKS: &[(u32, u32, &str)] = &[\n",
        "".join(f"    (0x{a:x}, 0x{b:x}, {json.dumps(name)}),\n" for a, b, name in blk),
        "];\n",
        "\n/// EBCDIC code page 037 to Unicode; 0 means no mapping (except for byte 0).\n",
        "/// The control area keeps its byte value for 0x00-0x1F and has no mapping for\n",
        "/// 0x20-0x3F; 0xFF (EO) maps to DEL.\n",
        "pub(crate) const IBM037_TO_UNI: [u32; 256] = [\n",
        "".join("    " + ", ".join(f"0x{v:04x}" for v in ebc[i:i + 8]) + ",\n" for i in range(0, 256, 8)),
        "];\n",
        "\n/// Class of each Latin-1 byte: 0 control/other, 1 whitespace, 2 digit,\n",
        "/// 3 ASCII uppercase, 4 ASCII lowercase, 5 Latin-1 letter (and U+00D7),\n",
        "/// 6 punctuation/symbol.\n",
        "pub(crate) const LATIN1_CLASS: [u8; 256] = [\n",
        "".join("    " + ", ".join(str(v) for v in cls[i:i + 16]) + ",\n" for i in range(0, 256, 16)),
        "];\n",
        TESTS,
    ]
    sys.stdout.write("".join(out))


if __name__ == "__main__":
    main()
