//! One AArch64 instruction as Rizin sees it: capstone's text (Rizin strips
//! every `#`; capstone's `x29`/`x30` alias patch included, bugs and all) and
//! the "real" instruction capstone's detail describes (what Rizin's analysis
//! plugin switches on).
//!
//! The base integer ISA is decoded here from the encoding, mirroring LLVM's
//! printer and alias choices; everything else (FP, SIMD, atomics, system)
//! goes through yaxpeax-arm and is printed in capstone's operand syntax.

use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::{InstDecoder, Instruction, Opcode, Operand, SIMDSizeCode, ShiftStyle, SizeCode};

/// A register in capstone's detail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reg {
    X(u8),
    W(u8),
    Xzr,
    Wzr,
    Sp,
    Wsp,
    /// A SIMD/FP register: kind is one of `b h s d q v`.
    V(u8, u8),
}

impl Reg {
    /// capstone's register name (with its `fp`/`lr` aliases).
    pub(crate) fn name(self) -> String {
        match self {
            Reg::X(29) => "fp".into(),
            Reg::X(30) => "lr".into(),
            Reg::X(n) => format!("x{n}"),
            Reg::W(n) => format!("w{n}"),
            Reg::Xzr => "xzr".into(),
            Reg::Wzr => "wzr".into(),
            Reg::Sp => "sp".into(),
            Reg::Wsp => "wsp".into(),
            Reg::V(k, n) => format!("{}{n}", k as char),
        }
    }
}

/// One operand of capstone's (real-instruction) detail.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum DOp {
    Reg(Reg),
    Imm(i64),
    Mem { base: Option<Reg>, index: Option<Reg>, disp: i64 },
    Fp(f64),
    Other,
}

/// A decoded instruction.
#[derive(Debug, Clone)]
pub(crate) struct Dec {
    /// The text Rizin shows (no `#`).
    pub text: String,
    /// capstone's real instruction name (`orr` for `mov x0, x1`).
    pub id: &'static str,
    /// The alias mnemonic when the text uses one.
    pub alias: Option<&'static str>,
    /// The real instruction's operands.
    pub ops: Vec<DOp>,
    /// Condition code (`b.cond`, `csel`, …), 0..=15.
    pub cc: Option<u8>,
    /// Pre-indexed writeback (`[x0, 8]!`).
    pub pre: bool,
    /// Post-indexed (`[x0], 8`).
    pub post: bool,
}

impl Dec {
    fn new(text: String, id: &'static str, ops: Vec<DOp>) -> Dec {
        Dec { text, id, alias: None, ops, cc: None, pre: false, post: false }
    }
    fn alias(mut self, a: &'static str) -> Dec {
        self.alias = Some(a);
        self
    }
    fn cc(mut self, c: u32) -> Dec {
        self.cc = Some((c & 15) as u8);
        self
    }
}

/// capstone's `printInt64` (no `#`): decimal up to 9, hex above.
pub(crate) fn int(v: i64) -> String {
    if v >= 0 {
        uint(v as u64)
    } else if v < -9 {
        format!("-{:#x}", v.unsigned_abs())
    } else {
        format!("-{}", v.unsigned_abs())
    }
}

/// capstone's `printUInt64`.
pub(crate) fn uint(v: u64) -> String {
    if v > 9 { format!("{v:#x}") } else { format!("{v}") }
}

pub(crate) const COND: [&str; 16] = ["eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv"];

fn bits(w: u32, lo: u32, n: u32) -> u32 {
    (w >> lo) & ((1u32 << n) - 1)
}

fn sext(v: u64, width: u32) -> i64 {
    let s = 64 - width;
    ((v << s) as i64) >> s
}

/// GPR `n` (31 = zero register, or the stack pointer when `sp`).
fn r(sf: bool, n: u32, sp: bool) -> Reg {
    match (sf, n, sp) {
        (true, 31, true) => Reg::Sp,
        (true, 31, false) => Reg::Xzr,
        (false, 31, true) => Reg::Wsp,
        (false, 31, false) => Reg::Wzr,
        (true, n, _) => Reg::X(n as u8),
        (false, n, _) => Reg::W(n as u8),
    }
}

/// Register text before capstone's alias patch (`x29`, not `fp`).
fn rt(reg: Reg) -> String {
    match reg {
        Reg::X(n) => format!("x{n}"),
        other => other.name(),
    }
}

fn join(mnemonic: &str, ops: &[String]) -> String {
    if ops.is_empty() {
        return mnemonic.to_string();
    }
    let mut s = String::with_capacity(mnemonic.len() + 24);
    s.push_str(mnemonic);
    s.push(' ');
    for (i, o) in ops.iter().filter(|o| !o.is_empty()).enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(o);
    }
    s
}

/// capstone's `patch_cs_reg_alias`, bug for bug: every `x29`/`x30` becomes
/// `fp`/`lr` (inside hex numbers too) unless the first one is part of a
/// `0x29`/`0x30`.
fn patch_reg_alias(s: &mut String) {
    for (from, to) in [("x29", "fp"), ("x30", "lr")] {
        let Some(first) = s.find(from) else { continue };
        if first > 0 && s[..first].ends_with('0') && s.find(&format!("0{from}")) == Some(first - 1) {
            continue;
        }
        *s = s.replace(from, to);
    }
}

/// Decode `word` at `pc`. `None`: capstone does not decode it either.
pub(crate) fn decode(word: u32, pc: u64, decoder: &InstDecoder) -> Option<Dec> {
    let mut d = match base(word, pc) {
        Some(d) => d?,
        None => generic(word, pc, decoder)?,
    };
    patch_reg_alias(&mut d.text);
    d.text.retain(|c| c != '#');
    Some(d)
}

const LSL: u32 = 0;

fn shift_name(t: u32) -> &'static str {
    ["lsl", "lsr", "asr", "ror"][(t & 3) as usize]
}

/// `, <shift> #<amount>` unless it is `lsl #0`.
fn shifter(t: u32, amount: u32) -> String {
    if t == LSL && amount == 0 { String::new() } else { format!(", {} {amount}", shift_name(t)) }
}

/// The base integer ISA. `None`: not handled here; `Some(None)`: invalid.
fn base(w: u32, pc: u64) -> Option<Option<Dec>> {
    let op0 = bits(w, 25, 4);
    match op0 {
        0b1000 | 0b1001 => Some(dp_imm(w, pc)),
        0b1010 | 0b1011 => branch_sys(w, pc),
        0b0101 | 0b1101 => dp_reg(w),
        _ => None,
    }
}

fn dp_imm(w: u32, pc: u64) -> Option<Dec> {
    let sf = bits(w, 31, 1) == 1;
    let rd = bits(w, 0, 5);
    let rn = bits(w, 5, 5);
    match bits(w, 23, 3) {
        0b000 | 0b001 => {
            let lo = u64::from(bits(w, 29, 2));
            let hi = u64::from(bits(w, 5, 19));
            let imm = sext((hi << 2) | lo, 21);
            let d = r(true, rd, false);
            if bits(w, 31, 1) == 1 {
                let target = (pc & !0xfff).wrapping_add((imm << 12) as u64);
                Some(Dec::new(format!("adrp {}, {}", rt(d), uint(target)), "adrp", vec![DOp::Reg(d), DOp::Imm(target as i64)]))
            } else {
                let target = pc.wrapping_add(imm as u64);
                Some(Dec::new(format!("adr {}, {}", rt(d), uint(target)), "adr", vec![DOp::Reg(d), DOp::Imm(target as i64)]))
            }
        }
        0b010 => {
            // add/sub (immediate)
            let op = bits(w, 30, 1);
            let s = bits(w, 29, 1) == 1;
            let sh = bits(w, 22, 1);
            let imm = bits(w, 10, 12);
            let dst = r(sf, rd, !s);
            let src = r(sf, rn, true);
            let shift_txt = if sh == 1 { ", lsl 12" } else { "" };
            let id: &'static str = match (op, s) {
                (0, false) => "add",
                (0, true) => "adds",
                (1, false) => "sub",
                _ => "subs",
            };
            let ops = vec![DOp::Reg(dst), DOp::Reg(src), DOp::Imm(i64::from(imm))];
            let immt = format!("{}{shift_txt}", uint(u64::from(imm)));
            if id == "add" && sh == 0 && imm == 0 && (rd == 31 || rn == 31) {
                return Some(Dec::new(format!("mov {}, {}", rt(dst), rt(src)), id, ops).alias("mov"));
            }
            if s && rd == 31 {
                let a = if op == 0 { "cmn" } else { "cmp" };
                return Some(Dec::new(format!("{a} {}, {immt}", rt(src)), id, ops).alias(a));
            }
            Some(Dec::new(format!("{id} {}, {}, {immt}", rt(dst), rt(src)), id, ops))
        }
        0b011 => {
            // add/sub immediate with tags (MTE)
            None
        }
        0b100 => {
            // logical (immediate)
            let opc = bits(w, 29, 2);
            let n = bits(w, 22, 1);
            let immr = bits(w, 16, 6);
            let imms = bits(w, 10, 6);
            let width = if sf { 64 } else { 32 };
            let enc = (n << 12) | (immr << 6) | imms;
            if !valid_logical_imm(enc, width) {
                return None;
            }
            let value = decode_logical_imm(enc, width);
            let id: &'static str = ["and", "orr", "eor", "ands"][opc as usize];
            let dst = r(sf, rd, opc != 3);
            let src = r(sf, rn, false);
            let ops = vec![DOp::Reg(dst), DOp::Reg(src), DOp::Imm(value as i64)];
            if opc == 1 && rn == 31 && !any_movw_alias(value, width) {
                let t = format!("mov {}, {}", rt(dst), int(sext(value, width)));
                return Some(Dec::new(t, id, ops).alias("mov"));
            }
            if opc == 3 && rd == 31 {
                return Some(Dec::new(format!("tst {}, {}", rt(src), uint(value)), id, ops).alias("tst"));
            }
            Some(Dec::new(format!("{id} {}, {}, {}", rt(dst), rt(src), uint(value)), id, ops))
        }
        0b101 => {
            // move wide
            let opc = bits(w, 29, 2);
            let hw = bits(w, 21, 2);
            if opc == 1 || (!sf && hw >= 2) {
                return None;
            }
            let imm = u64::from(bits(w, 5, 16));
            let shift = hw * 16;
            let width = if sf { 64 } else { 32 };
            let dst = r(sf, rd, false);
            let sh = if shift > 0 { format!(", lsl {shift}") } else { String::new() };
            match opc {
                0 => {
                    let mut value = !(imm << shift);
                    if !sf {
                        value &= 0xffff_ffff;
                    }
                    let ops = vec![DOp::Reg(dst), DOp::Imm(imm as i64)];
                    if movn_alias(value, shift, width) {
                        let t = format!("mov {}, {}", rt(dst), int(sext(value, width)));
                        return Some(Dec::new(t, "movn", ops).alias("mov"));
                    }
                    Some(Dec::new(format!("movn {}, {}{sh}", rt(dst), int(imm as i64)), "movn", ops))
                }
                2 => {
                    let value = imm << shift;
                    let ops = vec![DOp::Reg(dst), DOp::Imm(imm as i64)];
                    if movz_alias(value, shift, width) {
                        let t = format!("mov {}, {}", rt(dst), int(sext(value, width)));
                        return Some(Dec::new(t, "movz", ops).alias("mov"));
                    }
                    Some(Dec::new(format!("movz {}, {}{sh}", rt(dst), int(imm as i64)), "movz", ops))
                }
                _ => {
                    let ops = vec![DOp::Reg(dst), DOp::Imm(imm as i64)];
                    Some(Dec::new(format!("movk {}, {}{sh}", rt(dst), int(imm as i64)), "movk", ops))
                }
            }
        }
        0b110 => bitfield(w),
        _ => {
            // extract
            let op21 = bits(w, 29, 2);
            let n = bits(w, 22, 1);
            let o0 = bits(w, 21, 1);
            let imms = bits(w, 10, 6);
            if op21 != 0 || o0 != 0 || n != u32::from(sf) || (!sf && imms >= 32) {
                return None;
            }
            let rm = bits(w, 16, 5);
            let (d, nn, m) = (r(sf, rd, false), r(sf, rn, false), r(sf, rm, false));
            let ops = vec![DOp::Reg(d), DOp::Reg(nn), DOp::Reg(m), DOp::Imm(i64::from(imms))];
            if rn == rm {
                return Some(Dec::new(format!("ror {}, {}, {}", rt(d), rt(nn), int(i64::from(imms))), "extr", ops).alias("ror"));
            }
            Some(Dec::new(format!("extr {}, {}, {}, {}", rt(d), rt(nn), rt(m), int(i64::from(imms))), "extr", ops))
        }
    }
}

fn bitfield(w: u32) -> Option<Dec> {
    let sf = bits(w, 31, 1) == 1;
    let opc = bits(w, 29, 2);
    let n = bits(w, 22, 1);
    let immr = bits(w, 16, 6);
    let imms = bits(w, 10, 6);
    if opc == 3 || n != u32::from(sf) || (!sf && (immr >= 32 || imms >= 32)) {
        return None;
    }
    let rd = bits(w, 0, 5);
    let rn = bits(w, 5, 5);
    let d = r(sf, rd, false);
    let s = r(sf, rn, false);
    let width: u32 = if sf { 64 } else { 32 };
    let (immr_i, imms_i) = (i64::from(immr), i64::from(imms));
    if opc == 1 {
        let ops = vec![DOp::Reg(d), DOp::Reg(d), DOp::Reg(s), DOp::Imm(immr_i), DOp::Imm(imms_i)];
        let lsb = (width - immr) % width;
        let wd = imms + 1;
        if rn == 31 && (immr == 0 || imms < immr) {
            return Some(Dec::new(format!("bfc {}, {lsb}, {wd}", rt(d)), "bfm", ops).alias("bfc"));
        }
        if imms < immr {
            return Some(Dec::new(format!("bfi {}, {}, {lsb}, {wd}", rt(d), rt(s)), "bfm", ops).alias("bfi"));
        }
        let wd = imms - immr + 1;
        return Some(Dec::new(format!("bfxil {}, {}, {immr}, {wd}", rt(d), rt(s)), "bfm", ops).alias("bfxil"));
    }
    let signed = opc == 0;
    let id = if signed { "sbfm" } else { "ubfm" };
    let ops = vec![DOp::Reg(d), DOp::Reg(s), DOp::Imm(immr_i), DOp::Imm(imms_i)];
    if immr == 0 {
        let ext = match (imms, signed, sf) {
            (7, true, _) => Some("sxtb"),
            (7, false, false) => Some("uxtb"),
            (15, true, _) => Some("sxth"),
            (15, false, false) => Some("uxth"),
            (31, true, true) => Some("sxtw"),
            _ => None,
        };
        if let Some(e) = ext {
            return Some(Dec::new(format!("{e} {}, {}", rt(d), rt(r(false, rn, false))), id, ops).alias(e));
        }
    }
    let top = width - 1;
    let (alias, shift) = if !signed && imms != top && imms + 1 == immr {
        (Some("lsl"), top - imms)
    } else if imms == top {
        (Some(if signed { "asr" } else { "lsr" }), immr)
    } else {
        (None, 0)
    };
    if let Some(a) = alias {
        return Some(Dec::new(format!("{a} {}, {}, {shift}", rt(d), rt(s)), id, ops).alias(a));
    }
    if immr > imms {
        let a = if signed { "sbfiz" } else { "ubfiz" };
        let t = format!("{a} {}, {}, {}, {}", rt(d), rt(s), uint(u64::from(width - immr)), int(imms_i + 1));
        return Some(Dec::new(t, id, ops).alias(a));
    }
    let a = if signed { "sbfx" } else { "ubfx" };
    let t = format!("{a} {}, {}, {}, {}", rt(d), rt(s), int(immr_i), int(imms_i - immr_i + 1));
    Some(Dec::new(t, id, ops).alias(a))
}

fn valid_logical_imm(enc: u32, width: u32) -> bool {
    let n = (enc >> 12) & 1;
    let imms = enc & 0x3f;
    if width == 32 && n != 0 {
        return false;
    }
    let x = (n << 6) | (!imms & 0x3f);
    if x == 0 {
        return false;
    }
    let len = 31 - x.leading_zeros();
    let size = 1u32 << len;
    let s = imms & (size - 1);
    s != size - 1
}

fn decode_logical_imm(enc: u32, width: u32) -> u64 {
    let n = (enc >> 12) & 1;
    let immr = (enc >> 6) & 0x3f;
    let imms = enc & 0x3f;
    let x = (n << 6) | (!imms & 0x3f);
    if x == 0 {
        return 0;
    }
    let len = 31 - x.leading_zeros();
    let mut size = 1u32 << len;
    let rr = immr & (size - 1);
    let s = imms & (size - 1);
    let mut pattern: u64 = if s + 1 >= 64 { u64::MAX } else { (1u64 << (s + 1)) - 1 };
    let mask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    for _ in 0..rr {
        pattern = ((pattern & 1) << (size - 1)) | (pattern >> 1);
        pattern &= mask;
    }
    while size != width {
        pattern |= pattern << size;
        size *= 2;
    }
    pattern
}

fn any_movz_alias(value: u64, width: u32) -> bool {
    (0..=width - 16).step_by(16).any(|s| value & !(0xffffu64 << s) == 0)
}

fn movz_alias(mut value: u64, shift: u32, width: u32) -> bool {
    if width == 32 {
        value &= 0xffff_ffff;
    }
    if value == 0 && shift != 0 {
        return false;
    }
    value & !(0xffffu64 << shift) == 0
}

fn movn_alias(value: u64, shift: u32, width: u32) -> bool {
    if any_movz_alias(value, width) {
        return false;
    }
    let mut v = !value;
    if width == 32 {
        v &= 0xffff_ffff;
    }
    movz_alias(v, shift, width)
}

fn any_movw_alias(value: u64, width: u32) -> bool {
    if any_movz_alias(value, width) {
        return true;
    }
    let mut v = !value;
    if width == 32 {
        v &= 0xffff_ffff;
    }
    any_movz_alias(v, width)
}

fn branch_sys(w: u32, pc: u64) -> Option<Option<Dec>> {
    // B / BL
    if bits(w, 26, 5) == 0b00101 {
        let target = pc.wrapping_add((sext(u64::from(bits(w, 0, 26)), 26) * 4) as u64);
        let id = if bits(w, 31, 1) == 1 { "bl" } else { "b" };
        return Some(Some(Dec::new(format!("{id} {}", uint(target)), id, vec![DOp::Imm(target as i64)])));
    }
    // CBZ / CBNZ
    if bits(w, 25, 6) == 0b011010 {
        let sf = bits(w, 31, 1) == 1;
        let target = pc.wrapping_add((sext(u64::from(bits(w, 5, 19)), 19) * 4) as u64);
        let id = if bits(w, 24, 1) == 1 { "cbnz" } else { "cbz" };
        let t = r(sf, bits(w, 0, 5), false);
        return Some(Some(Dec::new(format!("{id} {}, {}", rt(t), uint(target)), id, vec![DOp::Reg(t), DOp::Imm(target as i64)])));
    }
    // TBZ / TBNZ
    if bits(w, 25, 6) == 0b011011 {
        let b5 = bits(w, 31, 1);
        let bit = (b5 << 5) | bits(w, 19, 5);
        let target = pc.wrapping_add((sext(u64::from(bits(w, 5, 14)), 14) * 4) as u64);
        let id = if bits(w, 24, 1) == 1 { "tbnz" } else { "tbz" };
        let t = r(b5 == 1, bits(w, 0, 5), false);
        let ops = vec![DOp::Reg(t), DOp::Imm(i64::from(bit)), DOp::Imm(target as i64)];
        return Some(Some(Dec::new(format!("{id} {}, {}, {}", rt(t), int(i64::from(bit)), uint(target)), id, ops)));
    }
    // B.cond (BC.cond when bit 4 is set)
    if bits(w, 24, 8) == 0b0101_0100 {
        let cond = bits(w, 0, 4);
        let target = pc.wrapping_add((sext(u64::from(bits(w, 5, 19)), 19) * 4) as u64);
        let (mn, id) = if bits(w, 4, 1) == 1 { ("bc", "bc") } else { ("b", "b") };
        return Some(Some(Dec::new(format!("{mn}.{} {}", COND[cond as usize], uint(target)), id, vec![DOp::Imm(target as i64)]).cc(cond)));
    }
    // Unconditional branch (register)
    if bits(w, 25, 7) == 0b1101011 {
        return Some(branch_reg(w));
    }
    // System
    if bits(w, 22, 10) == 0b1101010100 {
        return system(w);
    }
    // Exception generation
    if bits(w, 24, 8) == 0b1101_0100 {
        let opc = bits(w, 21, 3);
        let ll = bits(w, 0, 2);
        let op2 = bits(w, 2, 3);
        if op2 != 0 {
            return Some(None);
        }
        let id: &'static str = match (opc, ll) {
            (0, 1) => "svc",
            (0, 2) => "hvc",
            (0, 3) => "smc",
            (1, 0) => "brk",
            (2, 0) => "hlt",
            (3, 0) => "tcancel",
            (5, 1) => "dcps1",
            (5, 2) => "dcps2",
            (5, 3) => "dcps3",
            _ => return Some(None),
        };
        let imm = i64::from(bits(w, 5, 16));
        return Some(Some(Dec::new(format!("{id} {}", int(imm)), id, vec![DOp::Imm(imm)])));
    }
    None
}

/// `HINT #n` aliases, by `n` (capstone with every feature enabled).
fn hint_name(n: u32) -> Option<&'static str> {
    Some(match n {
        0 => "nop",
        1 => "yield",
        2 => "wfe",
        3 => "wfi",
        4 => "sev",
        5 => "sevl",
        6 => "dgh",
        7 => "xpaclri",
        8 => "pacia1716",
        10 => "pacib1716",
        12 => "autia1716",
        14 => "autib1716",
        16 => "esb",
        17 => "psb csync",
        19 => "gcsb dsync",
        20 => "csdb",
        22 => "clrbhb",
        24 => "paciaz",
        25 => "paciasp",
        26 => "pacibz",
        27 => "pacibsp",
        28 => "autiaz",
        29 => "autiasp",
        30 => "autibz",
        31 => "autibsp",
        32 => "bti",
        34 => "bti c",
        36 => "bti j",
        38 => "bti jc",
        39 => "pacm",
        40 => "chkfeat x16",
        _ => return None,
    })
}

const BARRIER: [&str; 16] = ["", "oshld", "oshst", "osh", "", "nshld", "nshst", "nsh", "", "ishld", "ishst", "ish", "", "ld", "st", "sy"];

fn system(w: u32) -> Option<Option<Dec>> {
    let l = bits(w, 21, 1);
    let op0 = bits(w, 19, 2);
    let op1 = bits(w, 16, 3);
    let crn = bits(w, 12, 4);
    let crm = bits(w, 8, 4);
    let op2 = bits(w, 5, 3);
    let rt = bits(w, 0, 5);
    let plain = |t: String, id: &'static str| Some(Some(Dec::new(t, id, vec![])));
    if l == 0 && op0 == 0 && rt == 31 {
        if crn == 2 && op1 == 3 {
            let n = (crm << 3) | op2;
            if n == 18 {
                return plain("tsb csync".into(), "tsb");
            }
            return match hint_name(n) {
                Some(name) => Some(Some(Dec::new(name.into(), "hint", vec![DOp::Imm(i64::from(n))]).alias(name))),
                None => Some(Some(Dec::new(format!("hint {}", int(i64::from(n))), "hint", vec![DOp::Imm(i64::from(n))]))),
            };
        }
        if crn == 3 && op1 == 3 {
            match op2 {
                1 if crm & 3 == 2 => {
                    let opt = ["osh", "nsh", "ish", "sy"][(crm >> 2) as usize];
                    return plain(format!("dsb {opt}nxs"), "dsb");
                }
                2 => {
                    if crm == 15 {
                        return plain("clrex".into(), "clrex");
                    }
                    return Some(Some(Dec::new(format!("clrex {}", int(i64::from(crm))), "clrex", vec![DOp::Imm(i64::from(crm))])));
                }
                3 if crm == 0 => return plain("tcommit".into(), "tcommit"),
                4 => {
                    return match crm {
                        0 => plain("ssbb".into(), "dsb"),
                        4 => plain("pssbb".into(), "dsb"),
                        12 => plain("dfb".into(), "dsb"),
                        _ if !BARRIER[crm as usize].is_empty() => plain(format!("dsb {}", BARRIER[crm as usize]), "dsb"),
                        _ => plain(format!("dsb {}", int(i64::from(crm))), "dsb"),
                    };
                }
                5 => {
                    let b = BARRIER[crm as usize];
                    return if b.is_empty() { plain(format!("dmb {}", int(i64::from(crm))), "dmb") } else { plain(format!("dmb {b}"), "dmb") };
                }
                6 => {
                    return if crm == 15 { plain("isb".into(), "isb") } else { plain(format!("isb {}", int(i64::from(crm))), "isb") };
                }
                7 => return plain("sb".into(), "sb"),
                _ => {}
            }
        }
        if crn == 4 {
            let field = match (op1, op2) {
                (0, 0) if crm == 0 => return plain("cfinv".into(), "cfinv"),
                (0, 1) => return plain("xaflag".into(), "xaflag"),
                (0, 2) => return plain("axflag".into(), "axflag"),
                (0, 3) => Some("UAO"),
                (0, 4) => Some("PAN"),
                (0, 5) => Some("SPSel"),
                (1, 0) if crm <= 1 => Some("ALLINT"),
                (3, 1) => Some("SSBS"),
                (3, 2) => Some("DIT"),
                (3, 4) => Some("TCO"),
                (3, 6) => Some("DAIFSet"),
                (3, 7) => Some("DAIFClr"),
                _ => None,
            };
            if let Some(f) = field {
                return Some(Some(Dec::new(format!("msr {f}, {}", int(i64::from(crm))), "msr", vec![DOp::Other, DOp::Imm(i64::from(crm))])));
            }
        }
    }
    let x = r(true, rt, false);
    let sysreg = format!("s{op0}_{op1}_c{crn}_c{crm}_{op2}");
    if op0 == 1 {
        let crs = |v: u32| format!("c{}", uint(u64::from(v)));
        if l == 0 {
            let reg = if rt == 31 { String::new() } else { format!(", {}", rt_name(x)) };
            let t = format!("sys {op1}, {}, {}, {op2}{reg}", crs(crn), crs(crm));
            return Some(Some(Dec::new(t, "sys", vec![DOp::Imm(i64::from(op1)), DOp::Other, DOp::Other, DOp::Imm(i64::from(op2)), DOp::Reg(x)])));
        }
        let t = format!("sysl {}, {op1}, {}, {}, {op2}", rt_name(x), crs(crn), crs(crm));
        return Some(Some(Dec::new(t, "sysl", vec![DOp::Reg(x)])));
    }
    let name = if op0 >= 2 { sysreg_name(bits(w, 5, 16) as u16, l == 1) } else { None }.unwrap_or(sysreg);
    if l == 1 {
        return Some(Some(Dec::new(format!("mrs {}, {name}", rt_name(x)), "mrs", vec![DOp::Reg(x), DOp::Other])));
    }
    Some(Some(Dec::new(format!("msr {name}, {}", rt_name(x)), "msr", vec![DOp::Other, DOp::Reg(x)])))
}

fn rt_name(reg: Reg) -> String {
    rt(reg)
}

/// The architectural name capstone prints for a system register.
fn sysreg_name(enc: u16, read: bool) -> Option<String> {
    // The register whose MRS and MSR names differ at one encoding.
    if enc == 0x9828 {
        return Some(if read { "DBGDTRRX_EL0" } else { "DBGDTRTX_EL0" }.into());
    }
    let i = super::sysregs::SYSREGS.binary_search_by_key(&enc, |r| r.0).ok()?;
    let (_, r, w) = super::sysregs::SYSREGS[i];
    if read { r } else { w }.map(str::to_string)
}

fn branch_reg(w: u32) -> Option<Dec> {
    let opc = bits(w, 21, 4);
    let op2 = bits(w, 16, 5);
    let op3 = bits(w, 10, 6);
    let rn = bits(w, 5, 5);
    let op4 = bits(w, 0, 5);
    if op2 != 0b11111 {
        return None;
    }
    let n = r(true, rn, false);
    let m = r(true, op4, true);
    let one = |id: &'static str| Some(Dec::new(format!("{id} {}", rt(n)), id, vec![DOp::Reg(n)]));
    match (opc, op3, op4) {
        (0b0000, 0, 0) => one("br"),
        (0b0001, 0, 0) => one("blr"),
        (0b0010, 0, 0) => {
            if rn == 30 {
                Some(Dec::new("ret".into(), "ret", vec![DOp::Reg(n)]))
            } else {
                one("ret")
            }
        }
        (0b0100, 0, 0) if rn == 31 => Some(Dec::new("eret".into(), "eret", vec![])),
        (0b0101, 0, 0) if rn == 31 => Some(Dec::new("drps".into(), "drps", vec![])),
        (0b0000, 2, 31) => one("braaz"),
        (0b0000, 3, 31) => one("brabz"),
        (0b0001, 2, 31) => one("blraaz"),
        (0b0001, 3, 31) => one("blrabz"),
        (0b0010, 2, 31) if rn == 31 => Some(Dec::new("retaa".into(), "retaa", vec![])),
        (0b0010, 3, 31) if rn == 31 => Some(Dec::new("retab".into(), "retab", vec![])),
        (0b0100, 2, 31) if rn == 31 => Some(Dec::new("eretaa".into(), "eretaa", vec![])),
        (0b0100, 3, 31) if rn == 31 => Some(Dec::new("eretab".into(), "eretab", vec![])),
        (0b1000 | 0b1001, 2 | 3, _) => {
            let id: &'static str = match (opc, op3) {
                (0b1000, 2) => "braa",
                (0b1000, _) => "brab",
                (_, 2) => "blraa",
                _ => "blrab",
            };
            Some(Dec::new(format!("{id} {}, {}", rt(n), rt(m)), id, vec![DOp::Reg(n), DOp::Reg(m)]))
        }
        _ => None,
    }
}

fn dp_reg(w: u32) -> Option<Option<Dec>> {
    let sf = bits(w, 31, 1) == 1;
    let rd = bits(w, 0, 5);
    let rn = bits(w, 5, 5);
    let rm = bits(w, 16, 5);
    if bits(w, 24, 5) == 0b01010 {
        // logical (shifted register)
        let opc = bits(w, 29, 2);
        let nbit = bits(w, 21, 1);
        let shift = bits(w, 22, 2);
        let amount = bits(w, 10, 6);
        if !sf && amount >= 32 {
            return Some(None);
        }
        let id: &'static str = match (opc, nbit) {
            (0, 0) => "and",
            (0, _) => "bic",
            (1, 0) => "orr",
            (1, _) => "orn",
            (2, 0) => "eor",
            (2, _) => "eon",
            (3, 0) => "ands",
            _ => "bics",
        };
        let (d, n, m) = (r(sf, rd, false), r(sf, rn, false), r(sf, rm, false));
        let ops = vec![DOp::Reg(d), DOp::Reg(n), DOp::Reg(m)];
        let sh = shifter(shift, amount);
        if id == "orr" && rn == 31 && shift == 0 && amount == 0 {
            return Some(Some(Dec::new(format!("mov {}, {}", rt(d), rt(m)), id, ops).alias("mov")));
        }
        if id == "orn" && rn == 31 {
            return Some(Some(Dec::new(format!("mvn {}, {}{sh}", rt(d), rt(m)), id, ops).alias("mvn")));
        }
        if id == "ands" && rd == 31 {
            return Some(Some(Dec::new(format!("tst {}, {}{sh}", rt(n), rt(m)), id, ops).alias("tst")));
        }
        return Some(Some(Dec::new(format!("{id} {}, {}, {}{sh}", rt(d), rt(n), rt(m)), id, ops)));
    }
    if bits(w, 24, 5) == 0b01011 {
        let op = bits(w, 30, 1);
        let s = bits(w, 29, 1) == 1;
        let id: &'static str = match (op, s) {
            (0, false) => "add",
            (0, true) => "adds",
            (1, false) => "sub",
            _ => "subs",
        };
        if bits(w, 21, 1) == 0 {
            // add/sub (shifted register)
            let shift = bits(w, 22, 2);
            let amount = bits(w, 10, 6);
            if shift == 3 || (!sf && amount >= 32) {
                return Some(None);
            }
            let (d, n, m) = (r(sf, rd, false), r(sf, rn, false), r(sf, rm, false));
            let ops = vec![DOp::Reg(d), DOp::Reg(n), DOp::Reg(m)];
            let sh = shifter(shift, amount);
            if s && rd == 31 {
                let a = if op == 0 { "cmn" } else { "cmp" };
                return Some(Some(Dec::new(format!("{a} {}, {}{sh}", rt(n), rt(m)), id, ops).alias(a)));
            }
            if op == 1 && rn == 31 {
                let a = if s { "negs" } else { "neg" };
                return Some(Some(Dec::new(format!("{a} {}, {}{sh}", rt(d), rt(m)), id, ops).alias(a)));
            }
            return Some(Some(Dec::new(format!("{id} {}, {}, {}{sh}", rt(d), rt(n), rt(m)), id, ops)));
        }
        // add/sub (extended register)
        let opt = bits(w, 22, 2);
        let option = bits(w, 13, 3);
        let imm3 = bits(w, 10, 3);
        if opt != 0 || imm3 > 4 {
            return Some(None);
        }
        let d = r(sf, rd, !s);
        let n = r(sf, rn, true);
        let m = r(sf && option & 3 == 3, rm, false);
        let ops = vec![DOp::Reg(d), DOp::Reg(n), DOp::Reg(m)];
        let ext = ["uxtb", "uxth", "uxtw", "uxtx", "sxtb", "sxth", "sxtw", "sxtx"][option as usize];
        let uses_sp = |reg: Reg| matches!(reg, Reg::Sp | Reg::Wsp);
        let lsl_form = (option == 3 && sf && (uses_sp(d) || uses_sp(n))) || (option == 2 && !sf && (uses_sp(d) || uses_sp(n)));
        let ex = if lsl_form {
            if imm3 != 0 { format!(", lsl {imm3}") } else { String::new() }
        } else if imm3 != 0 {
            format!(", {ext} {imm3}")
        } else {
            format!(", {ext}")
        };
        if s && rd == 31 {
            let a = if op == 0 { "cmn" } else { "cmp" };
            return Some(Some(Dec::new(format!("{a} {}, {}{ex}", rt(n), rt(m)), id, ops).alias(a)));
        }
        return Some(Some(Dec::new(format!("{id} {}, {}, {}{ex}", rt(d), rt(n), rt(m)), id, ops)));
    }
    if bits(w, 21, 8) == 0b1101_0000 {
        // adc/sbc
        if bits(w, 10, 6) != 0 {
            return None;
        }
        let op = bits(w, 30, 1);
        let s = bits(w, 29, 1) == 1;
        let id: &'static str = match (op, s) {
            (0, false) => "adc",
            (0, true) => "adcs",
            (1, false) => "sbc",
            _ => "sbcs",
        };
        let (d, n, m) = (r(sf, rd, false), r(sf, rn, false), r(sf, rm, false));
        let ops = vec![DOp::Reg(d), DOp::Reg(n), DOp::Reg(m)];
        if op == 1 && rn == 31 {
            let a = if s { "ngcs" } else { "ngc" };
            return Some(Some(Dec::new(format!("{a} {}, {}", rt(d), rt(m)), id, ops).alias(a)));
        }
        return Some(Some(Dec::new(format!("{id} {}, {}, {}", rt(d), rt(n), rt(m)), id, ops)));
    }
    if bits(w, 21, 8) == 0b1101_0010 {
        // conditional compare
        if bits(w, 29, 1) == 0 || bits(w, 10, 1) != 0 || bits(w, 4, 1) != 0 {
            return None;
        }
        let id = if bits(w, 30, 1) == 1 { "ccmp" } else { "ccmn" };
        let n = r(sf, rn, false);
        let nzcv = i64::from(bits(w, 0, 4));
        let cond = bits(w, 12, 4);
        let (second, sop) = if bits(w, 11, 1) == 1 {
            (int(i64::from(rm)), DOp::Imm(i64::from(rm)))
        } else {
            let m = r(sf, rm, false);
            (rt(m), DOp::Reg(m))
        };
        let t = format!("{id} {}, {second}, {}, {}", rt(n), int(nzcv), COND[cond as usize]);
        return Some(Some(Dec::new(t, id, vec![DOp::Reg(n), sop, DOp::Imm(nzcv)]).cc(cond)));
    }
    if bits(w, 21, 8) == 0b1101_0100 {
        // conditional select
        let op = bits(w, 30, 1);
        let op2 = bits(w, 10, 2);
        if bits(w, 29, 1) != 0 || op2 > 1 {
            return Some(None);
        }
        let id: &'static str = match (op, op2) {
            (0, 0) => "csel",
            (0, _) => "csinc",
            (1, 0) => "csinv",
            _ => "csneg",
        };
        let cond = bits(w, 12, 4);
        let (d, n, m) = (r(sf, rd, false), r(sf, rn, false), r(sf, rm, false));
        let ops = vec![DOp::Reg(d), DOp::Reg(n), DOp::Reg(m)];
        let inv = COND[(cond ^ 1) as usize];
        if cond < 14 && id != "csel" {
            if rn == 31 && rm == 31 && id != "csneg" {
                let a = if id == "csinc" { "cset" } else { "csetm" };
                return Some(Some(Dec::new(format!("{a} {}, {inv}", rt(d)), id, ops).alias(a).cc(cond)));
            }
            if rn == rm {
                let a = match id {
                    "csinc" => "cinc",
                    "csinv" => "cinv",
                    _ => "cneg",
                };
                return Some(Some(Dec::new(format!("{a} {}, {}, {inv}", rt(d), rt(n)), id, ops).alias(a).cc(cond)));
            }
        }
        let t = format!("{id} {}, {}, {}, {}", rt(d), rt(n), rt(m), COND[cond as usize]);
        return Some(Some(Dec::new(t, id, ops).cc(cond)));
    }
    if bits(w, 24, 5) == 0b11011 {
        // data processing (3 source)
        let op54 = bits(w, 29, 2);
        let op31 = bits(w, 21, 3);
        let o0 = bits(w, 15, 1);
        let ra = bits(w, 10, 5);
        if op54 != 0 {
            return Some(None);
        }
        let (id, alias, long): (&'static str, &'static str, bool) = match (op31, o0) {
            (0, 0) => ("madd", "mul", false),
            (0, _) => ("msub", "mneg", false),
            (1, 0) if sf => ("smaddl", "smull", true),
            (1, _) if sf => ("smsubl", "smnegl", true),
            (2, 0) if sf => ("smulh", "", false),
            (5, 0) if sf => ("umaddl", "umull", true),
            (5, _) if sf => ("umsubl", "umnegl", true),
            (6, 0) if sf => ("umulh", "", false),
            _ => return Some(None),
        };
        let d = r(sf, rd, false);
        let (n, m) = if long { (r(false, rn, false), r(false, rm, false)) } else { (r(sf, rn, false), r(sf, rm, false)) };
        if alias.is_empty() {
            let ops = vec![DOp::Reg(d), DOp::Reg(n), DOp::Reg(m)];
            return Some(Some(Dec::new(format!("{id} {}, {}, {}", rt(d), rt(n), rt(m)), id, ops)));
        }
        let a = r(sf, ra, false);
        let ops = vec![DOp::Reg(d), DOp::Reg(n), DOp::Reg(m), DOp::Reg(a)];
        if ra == 31 {
            return Some(Some(Dec::new(format!("{alias} {}, {}, {}", rt(d), rt(n), rt(m)), id, ops).alias(alias)));
        }
        return Some(Some(Dec::new(format!("{id} {}, {}, {}, {}", rt(d), rt(n), rt(m), rt(a)), id, ops)));
    }
    if bits(w, 28, 1) == 1 && matches!(bits(w, 21, 4), 0b0001 | 0b0011 | 0b0101 | 0b0111) {
        return Some(None);
    }
    if bits(w, 21, 8) == 0b1101_0110 && bits(w, 29, 1) == 0 {
        let opcode = bits(w, 10, 6);
        if bits(w, 30, 1) == 0 {
            // data processing (2 source)
            let id: &'static str = match opcode {
                0b000010 => "udiv",
                0b000011 => "sdiv",
                0b001000 => "lsl",
                0b001001 => "lsr",
                0b001010 => "asr",
                0b001011 => "ror",
                _ => return None,
            };
            let (d, n, m) = (r(sf, rd, false), r(sf, rn, false), r(sf, rm, false));
            let ops = vec![DOp::Reg(d), DOp::Reg(n), DOp::Reg(m)];
            return Some(Some(Dec::new(format!("{id} {}, {}, {}", rt(d), rt(n), rt(m)), id, ops)));
        }
        // data processing (1 source)
        if rm != 0 {
            return None;
        }
        let id: &'static str = match (opcode, sf) {
            (0, _) => "rbit",
            (1, _) => "rev16",
            (2, false) => "rev",
            (2, true) => "rev32",
            (3, true) => "rev",
            (4, _) => "clz",
            (5, _) => "cls",
            _ => return Some(None),
        };
        let (d, n) = (r(sf, rd, false), r(sf, rn, false));
        return Some(Some(Dec::new(format!("{id} {}, {}", rt(d), rt(n)), id, vec![DOp::Reg(d), DOp::Reg(n)])));
    }
    None
}

// ---------------------------------------------------------------------------
// Everything else: yaxpeax-arm, printed in capstone's operand syntax.

fn esize(s: SIMDSizeCode) -> char {
    match s {
        SIMDSizeCode::B => 'b',
        SIMDSizeCode::H => 'h',
        SIMDSizeCode::S => 's',
        SIMDSizeCode::D => 'd',
        SIMDSizeCode::Q => 'q',
    }
}

fn ewidth(s: SIMDSizeCode) -> u16 {
    match s {
        SIMDSizeCode::B => 1,
        SIMDSizeCode::H => 2,
        SIMDSizeCode::S => 4,
        SIMDSizeCode::D => 8,
        SIMDSizeCode::Q => 16,
    }
}

fn arrangement(v: SIMDSizeCode, e: SIMDSizeCode) -> String {
    format!("{}{}", ewidth(v) / ewidth(e), esize(e))
}

fn ext_name(s: ShiftStyle) -> &'static str {
    match s {
        ShiftStyle::LSL => "lsl",
        ShiftStyle::LSR => "lsr",
        ShiftStyle::ASR => "asr",
        ShiftStyle::ROR => "ror",
        ShiftStyle::UXTB => "uxtb",
        ShiftStyle::UXTH => "uxth",
        ShiftStyle::UXTW => "uxtw",
        ShiftStyle::UXTX => "uxtx",
        ShiftStyle::SXTB => "sxtb",
        ShiftStyle::SXTH => "sxth",
        ShiftStyle::SXTW => "sxtw",
        ShiftStyle::SXTX => "sxtx",
    }
}

fn vlist(first: u16, n: u8, suffix: &str) -> String {
    let regs: Vec<String> = (0..u16::from(n)).map(|i| format!("v{}{suffix}", (first + i) % 32)).collect();
    format!("{{ {} }}", regs.join(", "))
}

fn ygpr(s: SizeCode, n: u16, sp: bool) -> Reg {
    r(s == SizeCode::X, u32::from(n), sp)
}

/// Generic operand text and detail.
fn operand(op: &Operand, pc: u64) -> (String, DOp) {
    match *op {
        Operand::Nothing => (String::new(), DOp::Other),
        Operand::Register(s, n) => {
            let g = ygpr(s, n, false);
            (rt(g), DOp::Reg(g))
        }
        Operand::RegisterOrSP(s, n) => {
            let g = ygpr(s, n, true);
            (rt(g), DOp::Reg(g))
        }
        Operand::RegisterPair(s, n) => (format!("{}, {}", rt(ygpr(s, n, false)), rt(ygpr(s, n + 1, false))), DOp::Reg(ygpr(s, n, false))),
        Operand::SIMDRegister(s, n) => (format!("{}{n}", esize(s)), DOp::Reg(Reg::V(esize(s) as u8, n as u8))),
        Operand::SIMDRegisterElements(v, n, e) => (format!("v{n}.{}", arrangement(v, e)), DOp::Reg(Reg::V(b'v', n as u8))),
        Operand::SIMDRegisterElementsLane(_, n, e, lane) => (format!("v{n}.{}[{}]", esize(e), uint(u64::from(lane))), DOp::Reg(Reg::V(b'v', n as u8))),
        Operand::SIMDRegisterElementsMultipleLane(_, n, e, lane, lanes) => {
            (format!("v{n}.{lanes}{}[{}]", esize(e), uint(u64::from(lane))), DOp::Reg(Reg::V(b'v', n as u8)))
        }
        Operand::SIMDRegisterGroup(v, n, e, count) => (vlist(n, count, &format!(".{}", arrangement(v, e))), DOp::Reg(Reg::V(b'v', n as u8))),
        Operand::SIMDRegisterGroupLane(n, e, count, lane) => {
            (format!("{}[{}]", vlist(n, count, &format!(".{}", esize(e))), uint(u64::from(lane))), DOp::Reg(Reg::V(b'v', n as u8)))
        }
        Operand::ConditionCode(c) => (COND[(c & 15) as usize].into(), DOp::Other),
        Operand::PCOffset(o) => {
            let t = pc.wrapping_add(o as u64);
            (uint(t), DOp::Imm(t as i64))
        }
        Operand::Immediate(i) => (uint(u64::from(i)), DOp::Imm(i64::from(i))),
        Operand::Imm64(i) => (uint(i), DOp::Imm(i as i64)),
        Operand::Imm16(i) => (uint(u64::from(i)), DOp::Imm(i64::from(i))),
        Operand::ImmediateDouble(d) => (format!("{d:.8}"), DOp::Fp(d)),
        Operand::ImmShift(i, s) => {
            let t = if s == 0 { uint(u64::from(i)) } else { format!("{}, lsl {s}", uint(u64::from(i))) };
            (t, DOp::Imm(i64::from(i)))
        }
        Operand::ImmShiftMSL(i, s) => (format!("{}, msl {s}", uint(u64::from(i))), DOp::Imm(i64::from(i))),
        Operand::RegShift(style, amt, s, n) => {
            let g = ygpr(s, n, false);
            let t = match style {
                ShiftStyle::LSL if amt == 0 => rt(g),
                ShiftStyle::LSL | ShiftStyle::LSR | ShiftStyle::ASR | ShiftStyle::ROR => format!("{}, {} {amt}", rt(g), ext_name(style)),
                _ if amt == 0 => format!("{}, {}", rt(g), ext_name(style)),
                _ => format!("{}, {} {amt}", rt(g), ext_name(style)),
            };
            (t, DOp::Reg(g))
        }
        Operand::RegRegOffset(base, idx, s, style, amt) => {
            let b = ygpr(SizeCode::X, base, true);
            let i = ygpr(s, idx, false);
            let t = if style == ShiftStyle::LSL && amt == 0 {
                format!("[{}, {}]", rt(b), rt(i))
            } else if amt == 0 {
                format!("[{}, {}, {}]", rt(b), rt(i), ext_name(style))
            } else {
                format!("[{}, {}, {} {amt}]", rt(b), rt(i), ext_name(style))
            };
            (t, DOp::Mem { base: Some(b), index: Some(i), disp: 0 })
        }
        Operand::RegPreIndex(base, off, wb) => {
            let b = ygpr(SizeCode::X, base, true);
            let t = match (off, wb) {
                (0, false) => format!("[{}]", rt(b)),
                (o, false) => format!("[{}, {}]", rt(b), int(i64::from(o))),
                (o, true) => format!("[{}, {}]!", rt(b), int(i64::from(o))),
            };
            (t, DOp::Mem { base: Some(b), index: None, disp: i64::from(off) })
        }
        Operand::RegPostIndex(base, off) => {
            let b = ygpr(SizeCode::X, base, true);
            (format!("[{}], {}", rt(b), int(i64::from(off))), DOp::Mem { base: Some(b), index: None, disp: i64::from(off) })
        }
        Operand::RegPostIndexReg(base, reg) => {
            let b = ygpr(SizeCode::X, base, true);
            let i = ygpr(SizeCode::X, reg, false);
            (format!("[{}], {}", rt(b), rt(i)), DOp::Mem { base: Some(b), index: Some(i), disp: 0 })
        }
        Operand::PrefetchOp(p) => (prefetch(p), DOp::Other),
        Operand::SystemReg(reg) => (sysreg(reg), DOp::Other),
        Operand::ControlReg(reg) => (format!("c{}", uint(u64::from(reg))), DOp::Other),
        Operand::PstateField(f) => (format!("pstate_{f:x}"), DOp::Other),
        _ => (String::new(), DOp::Other),
    }
}

fn prefetch(p: u16) -> String {
    let kind = match (p >> 3) & 3 {
        0 => "pld",
        1 => "pli",
        2 => "pst",
        _ => return uint(u64::from(p)),
    };
    let policy = if p & 1 == 0 { "keep" } else { "strm" };
    match (p >> 1) & 3 {
        3 => format!("{kind}slc{policy}"),
        t => format!("{kind}l{}{policy}", t + 1),
    }
}

fn sysreg(reg: u16) -> String {
    let op0 = 2 + ((reg >> 14) & 1);
    let op1 = (reg >> 11) & 7;
    let crn = (reg >> 7) & 15;
    let crm = (reg >> 3) & 15;
    let op2 = reg & 7;
    format!("s{op0}_{op1}_c{crn}_c{crm}_{op2}")
}

/// Load/store (register offset): `option<1>` clear is unallocated.
fn bad_reg_offset(word: u32) -> bool {
    bits(word, 27, 3) == 0b111 && bits(word, 24, 2) == 0 && bits(word, 21, 1) == 1 && bits(word, 10, 2) == 0b10 && bits(word, 14, 1) == 0
}

/// The allocated encodings of the `0xce` (SHA3, SHA512, SM3, SM4) class.
fn crypto_ext_valid(w: u32) -> bool {
    let b = |lo, n| bits(w, lo, n);
    if b(23, 9) == 0b1_1001_1100 {
        // EOR3, BCAX, SM3SS1.
        return b(15, 1) == 0 && b(21, 2) != 0b11;
    }
    match b(21, 11) {
        // XAR.
        0b110_0111_0100 => true,
        // SM3TT1A..SM3TT2B.
        0b110_0111_0010 => b(14, 2) == 0b10,
        // SHA512H/H2/SU1, RAX1; SM3PARTW1/2, SM4EKEY.
        0b110_0111_0011 => b(15, 1) == 1 && b(12, 2) == 0 && !(b(14, 1) == 1 && b(10, 2) == 3),
        // SHA512SU0, SM4E.
        _ => b(12, 20) == 0xcec08 && b(10, 2) <= 1,
    }
}

fn generic(word: u32, pc: u64, decoder: &InstDecoder) -> Option<Dec> {
    let bytes = word.to_le_bytes();
    let mut rd = U8Reader::new(&bytes);
    let ins: Instruction = decoder.decode(&mut rd).ok()?;
    // SIMD structure load/store with bit 31 set; reserved SHA3/SHA512/SM3/SM4
    // encodings, which yaxpeax decodes leniently.
    let bad_simd_ls = bits(word, 31, 1) == 1 && bits(word, 24, 6) == 0b001100;
    let crypto_ext = bits(word, 24, 8) == 0xce && !crypto_ext_valid(word);
    if matches!(ins.opcode, Opcode::Invalid | Opcode::UDF) || bad_reg_offset(word) || bad_simd_ls || crypto_ext {
        return None;
    }
    let mut texts = Vec::with_capacity(4);
    let mut ops = Vec::with_capacity(4);
    let mut pre = false;
    let mut post = false;
    let mut cc = None;
    for o in ins.operands.iter().take_while(|o| !matches!(o, Operand::Nothing)) {
        let (t, d) = operand(o, pc);
        match o {
            Operand::ConditionCode(c) => cc = Some(u32::from(*c)),
            Operand::RegPreIndex(_, _, true) => pre = true,
            Operand::RegPostIndex(..) | Operand::RegPostIndexReg(..) => post = true,
            _ => {}
        }
        texts.push(t);
        ops.push(d);
    }
    let mn = ins.opcode.to_string();
    let id = intern(&mn);
    let alias = simd_alias(word, &ins, &mut texts);
    let shown = alias.unwrap_or(&mn);
    let mut d = Dec::new(join(shown, &texts), id, ops);
    d.alias = alias;
    if let Some(c) = cc {
        d = d.cc(c);
    }
    d.pre = pre;
    d.post = post;
    Some(d)
}

/// Capstone's spelling where it differs from the generic operand syntax:
/// aliases (`mov`, `mvn`), decimal immediates that LLVM writes into the asm
/// string, and `#0.0`. Returns the alias mnemonic, if any.
fn simd_alias(word: u32, ins: &Instruction, texts: &mut [String]) -> Option<&'static str> {
    let ops = &ins.operands;
    match ins.opcode {
        Opcode::ORR => {
            if let (Operand::SIMDRegisterElements(_, n, _), Operand::SIMDRegisterElements(_, m, _)) = (ops[1], ops[2]) {
                if n == m {
                    texts[2].clear();
                    return Some("mov");
                }
            }
        }
        Opcode::NOT => return Some("mvn"),
        Opcode::UMOV => {
            if let Operand::SIMDRegisterElementsLane(_, _, e, _) = ops[1] {
                if matches!(e, SIMDSizeCode::S | SIMDSizeCode::D) {
                    return Some("mov");
                }
            }
        }
        Opcode::INS => return Some("mov"),
        Opcode::DUP => {
            if let Operand::SIMDRegister(..) = ops[0] {
                return Some("mov");
            }
        }
        Opcode::LD1 | Opcode::LD2 | Opcode::LD3 | Opcode::LD4 | Opcode::ST1 | Opcode::ST2 | Opcode::ST3 | Opcode::ST4 | Opcode::LD1R | Opcode::LD2R | Opcode::LD3R | Opcode::LD4R => {
            // Post-index by the transfer size: LLVM prints it in decimal.
            for (o, t) in ops.iter().zip(texts.iter_mut()) {
                if let Operand::RegPostIndex(base, off) = *o {
                    *t = format!("[{}], {off}", rt(ygpr(SizeCode::X, base, true)));
                }
            }
        }
        Opcode::SHLL | Opcode::SHLL2 => {
            if texts.len() > 2 {
                texts[2] = (8u32 << bits(word, 22, 2)).to_string();
            }
        }
        Opcode::FCADD => {
            if let Some(t) = texts.last_mut() {
                *t = if bits(word, 12, 1) == 1 { "270" } else { "90" }.into();
            }
            return None;
        }
        Opcode::FCMLA => {
            if let Some(i) = ops.iter().rev().find_map(|o| if let Operand::Immediate(i) = o { Some(*i) } else { None }) {
                if let Some(t) = texts.last_mut() {
                    *t = i.to_string();
                }
            }
        }
        Opcode::LDR | Opcode::STR => {
            // 8-bit FP register offset with S set: LLVM prints `lsl #0`.
            if bits(word, 27, 3) == 0b111 && bits(word, 26, 1) == 1 && bits(word, 30, 2) == 0 && bits(word, 23, 1) == 0
                && bits(word, 21, 1) == 1 && bits(word, 10, 2) == 0b10 && bits(word, 12, 1) == 1 && bits(word, 13, 3) == 0b011
            {
                if let Some(t) = texts.get_mut(1) {
                    if t.ends_with(']') && !t.contains("lsl") {
                        t.pop();
                        t.push_str(", lsl 0]");
                    }
                }
            }
        }
        // Type 10 (64-bit byte mask): printed with `%#016llx`.
        Opcode::MOVI if bits(word, 29, 1) == 1 && bits(word, 12, 4) == 0b1110 => {
            if let Some(Operand::Imm64(v)) = ops.get(1) {
                texts[1] = if *v == 0 { format!("{:016x}", 0) } else { format!("{v:#016x}") };
            }
        }
        _ => {}
    }
    for (o, t) in ops.iter().zip(texts.iter_mut()) {
        if let Operand::ImmediateDouble(f) = o {
            if *f == 0.0 && matches!(ins.opcode, Opcode::FCMP | Opcode::FCMPE | Opcode::FCMEQ | Opcode::FCMGE | Opcode::FCMGT | Opcode::FCMLE | Opcode::FCMLT) {
                *t = "0.0".into();
            }
        }
    }
    None
}

/// The `&'static str` for a yaxpeax mnemonic (ids are compared, not shown).
fn intern(mn: &str) -> &'static str {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static NAMES: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let m = NAMES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if let Some(s) = g.get(mn) {
        return s;
    }
    // Bounded: yaxpeax has a fixed, finite set of mnemonics.
    let s: &'static str = Box::leak(mn.to_string().into_boxed_str());
    g.insert(mn.to_string(), s);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(word: u32, pc: u64) -> String {
        decode(word, pc, &InstDecoder::default()).map(|d| d.text).unwrap_or_else(|| "invalid".into())
    }

    #[test]
    fn reg_alias_patch_is_bug_compatible() {
        assert_eq!(t(0xa9037bfd, 0), "stp fp, lr, [sp, 0lr]");
        assert_eq!(t(0x9100c3fd, 0), "add fp, sp, 0x30");
    }

    #[test]
    fn common_aliases() {
        assert_eq!(t(0x910003fd, 0), "mov fp, sp");
        assert_eq!(t(0xaa1403e8, 0), "mov x8, x20");
        assert_eq!(t(0x32000003 | (31 << 5), 0), "orr w3, wzr, 1");
        assert_eq!(t(0xd2800000, 0), "mov x0, 0");
        assert_eq!(t(0xd65f03c0, 0), "ret");
        assert_eq!(t(0xd10283ff, 0), "sub sp, sp, 0xa0");
    }
}
