//! `pdfj @ addr`: the function containing `addr`, disassembled block by
//! block as Rizin prints it.

mod a64;
mod anal;
mod sysregs;

use yaxpeax_arm::armv8::a64::InstDecoder;

use super::axt::RzXref;
use super::fcn_cfg::Code;
use crate::binary::MachOBinary;

/// `pdfj @ addr`'s object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RzPdf {
    pub name: String,
    /// Sum of the block sizes (`rz_analysis_function_realsize`).
    pub size: u64,
    pub addr: u64,
    pub ops: Vec<RzPdfOp>,
}

/// One `pdfj` op. Fields mirror Rizin's JSON keys; `None` means the key is
/// absent from Rizin's object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RzPdfOp {
    pub offset: u64,
    /// 4, or 1 for an invalid word (Rizin prints `size: 1` then).
    pub size: u32,
    /// Lowercase hex of the instruction bytes in file order.
    pub bytes: String,
    /// capstone's text; `"invalid"` when the word does not decode. An
    /// invalid op carries only `offset`, `size`, `bytes` and `opcode`.
    pub opcode: String,
    pub invalid: bool,
    pub ptr: Option<u64>,
    pub val: Option<u64>,
    pub refptr: bool,
    /// Rizin's op type name (`"mov"`, `"cjmp"`, …) and its numeric value.
    pub kind: &'static str,
    pub type_num: u64,
    pub family: &'static str,
    pub jump: Option<u64>,
    /// Only present when `jump` is.
    pub fail: Option<u64>,
    /// The first function with a block containing the op (0 when none) and
    /// its last instruction (`max_addr - size`, 0 when none).
    pub fcn_addr: u64,
    pub fcn_last: u64,
    /// `xrefs_to`, when asked for (see [`pdfj`]); Rizin omits the key when
    /// the list is empty.
    pub xrefs_to: Vec<RzXref>,
}

fn hex_bytes(word: u32) -> String {
    let b = word.to_le_bytes();
    format!("{:02x}{:02x}{:02x}{:02x}", b[0], b[1], b[2], b[3])
}

fn op_with(word: u32, pc: u64, decoder: &InstDecoder) -> RzPdfOp {
    let mut op = RzPdfOp {
        offset: pc,
        size: 1,
        bytes: hex_bytes(word),
        opcode: "invalid".into(),
        invalid: true,
        ptr: None,
        val: None,
        refptr: false,
        kind: "ill",
        type_num: anal::ty::ILL,
        family: "cpu",
        jump: None,
        fail: None,
        fcn_addr: 0,
        fcn_last: 0,
        xrefs_to: Vec::new(),
    };
    if let Some(d) = a64::decode(word, pc, decoder) {
        let a = anal::analyze(word, &d, pc);
        op.size = 4;
        op.opcode = d.text;
        op.invalid = false;
        op.ptr = a.ptr;
        op.val = a.val;
        op.refptr = a.refptr;
        op.kind = anal::type_name(a.ty);
        op.type_num = a.ty;
        op.family = a.family;
        op.jump = a.jump;
        op.fail = if a.jump.is_some() { a.fail } else { None };
    }
    op
}

/// The op for one instruction word at `pc`, without any binary context
/// (no function, flags, references or variable names).
pub fn op_for_word(word: u32, pc: u64) -> RzPdfOp {
    op_with(word, pc, &InstDecoder::default())
}

/// `pdfj @ addr`: the function Rizin's `pdf` picks for `addr` (the one
/// starting there among those with a block containing it, else the first of
/// those), its blocks in address order, each disassembled linearly over its
/// size. `None` when no function has a block containing `addr` (Rizin
/// prints "Cannot find function" and no JSON).
///
/// `xrefs` fills [`RzPdfOp::xrefs_to`] from the binary's cross-reference
/// table, building it on first use (a whole-binary pass).
///
/// Not reproduced: `esil`, `flags`, `comment`, `xrefs_from`, and the flag /
/// variable substitution in `disasm` (see the module tests for what is).
pub fn pdfj(bin: &MachOBinary, addr: u64, xrefs: bool) -> Option<RzPdf> {
    let t = bin.rz_functions();
    let hits = t.containing(bin, addr);
    let f = *hits.iter().find(|&&i| t.offset(i) == addr).or(hits.first())?;
    let row = t.get(f);
    let mut blocks = super::functions::afbj(bin, row.offset);
    blocks.sort_by_key(|b| b.0);
    let owners = Owners::new(bin, f, &blocks);
    let code = Code::new(bin.data(), &bin.lc);
    let decoder = InstDecoder::default();
    let xt = xrefs.then(|| bin.rz_xrefs());
    let mut ops = Vec::new();
    for &(start, size, _, _) in &blocks {
        let end = start.saturating_add(size);
        let mut pc = start;
        while pc < end {
            let mut op = op_with(code.word(pc), pc, &decoder);
            if !op.invalid {
                if let Some((o, max)) = owners.at(pc) {
                    op.fcn_addr = t.offset(o);
                    op.fcn_last = max.wrapping_sub(u64::from(op.size));
                }
                if let Some(x) = xt {
                    op.xrefs_to = super::axt::merged(x.to(pc), t.computed_xrefs_to(pc));
                }
            }
            ops.push(op);
            pc = pc.saturating_add(4);
        }
    }
    Some(RzPdf { name: row.name, size: row.realsz, addr: row.offset, ops })
}

/// The function `pdj` reports per op (`rz_analysis_get_fcn_in`): of the
/// functions with a block containing the op, the one whose block starts
/// first (ties: table order), as `afij` orders them. Built once per call from
/// the blocks of other functions that overlap the printed one's blocks.
struct Owners {
    /// `(start, row, end, maxbound)` sorted by `(start, row)`.
    blocks: Vec<(u64, usize, u64, u64)>,
    /// Running maximum of `end` over `blocks`.
    prefix_end: Vec<u64>,
}

impl Owners {
    fn new(bin: &MachOBinary, f: usize, own: &[(u64, u64, u64, u64)]) -> Owners {
        let t = bin.rz_functions();
        let max_f = t.maxbound(f);
        let ranges: Vec<(u64, u64)> = own.iter().map(|b| (b.0, b.0.saturating_add(b.1))).collect();
        let mut blocks: Vec<(u64, usize, u64, u64)> = ranges.iter().map(|&(s, e)| (s, f, e, max_f)).collect();
        // Only blocks containing one of the printed ops matter (`at` picks
        // the first block containing the address; others never win).
        blocks.extend(t.blocks_overlapping(bin, &ranges, f).into_iter().map(|(s, i, e)| (s, i, e, t.maxbound(i))));
        blocks.sort_unstable();
        let mut m = 0;
        let prefix_end = blocks.iter().map(|b| {
            m = m.max(b.2);
            m
        });
        let prefix_end = prefix_end.collect();
        Owners { blocks, prefix_end }
    }

    /// `(row, maxbound)` of the function `pdj` names at `addr`.
    fn at(&self, addr: u64) -> Option<(usize, u64)> {
        let k = self.blocks.partition_point(|b| b.0 <= addr);
        let i = self.prefix_end[..k].partition_point(|&e| e <= addr);
        self.blocks.get(i).filter(|_| i < k).map(|b| (b.1, b.3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(word, pc, opcode, type, family, ptr, val, refptr, jump, fail)` as
    /// Rizin prints them (`pDj` over the same bytes).
    #[allow(clippy::type_complexity)]
    const CASES: &[(u32, u64, &str, &str, &str, Option<u64>, Option<u64>, bool, Option<u64>, Option<u64>)] = &[
        (0xd65f03c0, 0x1_0000_0000, "ret", "ret", "cpu", None, None, false, None, None),
        (0xd503201f, 0x1_0000_0004, "nop", "nop", "cpu", None, None, false, None, None),
        (0xa8c17bfd, 0x1_0000_0038, "ldp fp, lr, [sp], 0x10", "load", "cpu", Some(0), None, true, None, None),
        (0xf2a00ffe, 0x1_0000_00c4, "movk lr, 0x7f, lsl 16", "mov", "cpu", None, None, false, None, None),
        (0xd63f0020, 0x1_0000_0294, "blr x1", "rcall", "cpu", None, None, false, None, None),
        (0xb4000040, 0x1_0000_02b0, "cbz x0, 0x1000002b8", "cjmp", "cpu", None, None, false, Some(0x1_0000_02b8), Some(0x1_0000_02b4)),
        (0xf85f83a0, 0x1_0000_02c4, "ldur x0, [fp, -8]", "load", "cpu", Some(u64::MAX - 7), None, true, None, None),
        (0x54000080, 0x1_0000_048c, "b.eq 0x10000049c", "cjmp", "cpu", None, None, false, Some(0x1_0000_049c), Some(0x1_0000_0490)),
        (0x94000005, 0x1_0000_04d4, "bl 0x1000004e8", "call", "cpu", None, None, false, Some(0x1_0000_04e8), Some(0x1_0000_04d8)),
        (0x36f80068, 0x1_0000_0584, "tbz w8, 0x1f, 0x100000590", "cjmp", "cpu", None, None, false, Some(0x1_0000_0590), Some(0x1_0000_0588)),
        (0x18000050, 0x1_0000_05a4, "ldr w16, 0x1000005ac", "load", "cpu", Some(0x5ac), None, true, None, None),
        (0x320003e0, 0x1_0000_0780, "orr w0, wzr, 1", "or", "cpu", None, Some(1), false, None, None),
        (0x4ea81d00, 0x1_0000_0fac, "mov v0.16b, v8.16b", "or", "mmx", None, None, false, None, None),
        (0x1e602008, 0x1_0000_1948, "fcmp d0, 0.0", "cmp", "fpu", None, None, false, None, None),
        (0x385ff3a8, 0x1_0000_7464, "ldurb w8, [fp, -1]", "load", "cpu", None, None, true, None, None),
        (0x914007ff, 0x1_0000_a814, "add sp, sp, 1, lsl 12", "add", "cpu", None, None, false, None, None),
        (0x4cdfa462, 0x1_0000_f2a8, "ld1 { v2.8h, v3.8h }, [x3], 32", "null", "mmx", None, None, false, None, None),
        (0x2f00e400, 0x1_0001_2d44, "movi d0, 0000000000000000", "mov", "mmx", None, None, false, None, None),
        (0xd4001001, 0x1_0001_8640, "svc 0x80", "swi", "cpu", None, Some(0x80), false, None, None),
        (0xd503233f, 0x1_0003_2a5c, "paciasp", "cmp", "sec", None, None, false, None, None),
        (0x6e205884, 0x1_0003_3930, "mvn v4.16b, v4.16b", "null", "mmx", None, None, false, None, None),
        (0xd4200000, 0x1_0008_1854, "brk 0", "trap", "cpu", None, None, false, None, None),
        (0xd53b4213, 0x1_0008_f498, "mrs x19, NZCV", "mov", "priv", None, None, false, None, None),
        (0x2e613842, 0x1_000b_7268, "shll v2.4s, v2.4h, 16", "null", "mmx", None, None, false, None, None),
        (0x6f00e63c, 0x1_0024_e4f4, "movi v28.2d, 0x0000ff000000ff", "mov", "mmx", None, None, false, None, None),
        (0x0e143cca, 0x1_0049_82c4, "mov w10, v6.s[2]", "mov", "mmx", None, None, false, None, None),
        (0xf9826357, 0x1_0083_70d8, "prfm pstslcstrm, [x26, 0x4c0]", "null", "cpu", None, None, false, None, None),
        (0x5454226f, 0x1_0083_f924, "b.nv 0x1008e7d70", "jmp", "cpu", None, None, false, Some(0x1_008e_7d70), None),
        (0xd51b4425, 0x1_0084_4e0c, "msr FPSR, x5", "mov", "priv", None, None, false, None, None),
        (0x1114d15f, 0x1_0084_c414, "add wsp, w10, 0x534", "add", "cpu", None, Some(0x534), false, None, None),
    ];

    #[test]
    fn ops_match_rizin() {
        for &(word, pc, text, kind, family, ptr, val, refptr, jump, fail) in CASES {
            let o = op_for_word(word, pc);
            let got = (o.opcode.as_str(), o.kind, o.family, o.ptr, o.val, o.refptr, o.jump, o.fail);
            assert_eq!(got, (text, kind, family, ptr, val, refptr, jump, fail), "word {word:#010x}");
            assert_eq!(o.size, 4);
            assert_eq!(o.bytes, hex_bytes(word));
        }
    }

    #[test]
    fn invalid_words() {
        for word in [0u32, 0xffff_ffff, 0x0000_dead] {
            let o = op_for_word(word, 0x1000);
            assert!(o.invalid);
            assert_eq!((o.size, o.opcode.as_str(), o.type_num), (1, "invalid", anal::ty::ILL));
        }
        assert_eq!(op_for_word(0, 0).bytes, "00000000");
    }

    #[test]
    fn type_numbers() {
        assert_eq!(op_for_word(0xb4000040, 0).type_num, 0x8000_0001);
        assert_eq!(op_for_word(0x94000005, 0).type_num, 3);
        assert_eq!(op_for_word(0x1a881128, 0).type_num, 0x8000_0009); // csel
    }

    #[test]
    fn every_word_in_a_sweep_decodes_without_panicking() {
        let mut x: u32 = 0x1234_5678;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let o = op_for_word(x, 0xffff_ffff_ffff_fff0);
            assert!(o.invalid || o.size == 4);
        }
    }
}

#[cfg(test)]
mod sweep {
    /// Every 32-bit word decodes (or is rejected) without panicking.
    /// Slow (minutes): `cargo test --release -- --ignored every_word`.
    #[test]
    #[ignore]
    fn every_word() {
        use rayon::prelude::*;
        let decoded: u64 = (0u32..=0xffff).into_par_iter().map(|hi| {
            let d = yaxpeax_arm::armv8::a64::InstDecoder::default();
            (0u32..=0xffff).filter(|lo| !super::op_with(hi << 16 | lo, 0x1_0000_0000, &d).invalid).count() as u64
        }).sum();
        assert!(decoded > 0);
    }
}
