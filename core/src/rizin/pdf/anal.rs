//! Per-op analysis fields of `pdfj` on AArch64 (type, family, jump/fail,
//! ptr, val, refptr), as Rizin 0.9.0 prints them.
//!
//! Written from the clean-room specification `pdf_anal.md`. The type numbers
//! are interface data (they appear in Rizin's JSON); the A64 encoding-space
//! tests used for the family come from the Arm A64 ISA documentation.

use super::a64::{DOp, Dec, Reg};

/// Rizin's op type numbers.
pub(crate) mod ty {
    const COND: u64 = 0x8000_0000;
    const REG: u64 = 0x1000_0000;
    pub const NULL: u64 = 0;
    pub const JMP: u64 = 1;
    pub const CJMP: u64 = COND | JMP;
    pub const UJMP: u64 = 2;
    pub const RJMP: u64 = REG | UJMP;
    pub const CALL: u64 = 3;
    pub const UCALL: u64 = 4;
    pub const RCALL: u64 = REG | UCALL;
    pub const RET: u64 = 5;
    pub const ILL: u64 = 6;
    pub const NOP: u64 = 8;
    pub const MOV: u64 = 9;
    pub const CMOV: u64 = COND | MOV;
    pub const TRAP: u64 = 10;
    pub const SWI: u64 = 11;
    pub const CMP: u64 = 15;
    pub const ADD: u64 = 17;
    pub const SUB: u64 = 18;
    pub const MUL: u64 = 20;
    pub const DIV: u64 = 21;
    pub const SHR: u64 = 22;
    pub const SHL: u64 = 23;
    pub const SAR: u64 = 25;
    pub const OR: u64 = 26;
    pub const AND: u64 = 27;
    pub const XOR: u64 = 28;
    pub const NOT: u64 = 30;
    pub const STORE: u64 = 31;
    pub const LOAD: u64 = 32;
    pub const LEA: u64 = 33;
    pub const ROR: u64 = 35;
    pub const CAST: u64 = 42;
    pub const SYNC: u64 = 47;
}

/// The name Rizin prints for a type number.
pub(crate) fn type_name(t: u64) -> &'static str {
    match t {
        ty::NULL => "null",
        ty::JMP => "jmp",
        ty::CJMP => "cjmp",
        ty::UJMP => "ujmp",
        ty::RJMP => "rjmp",
        ty::CALL => "call",
        ty::UCALL => "ucall",
        ty::RCALL => "rcall",
        ty::RET => "ret",
        ty::ILL => "ill",
        ty::NOP => "nop",
        ty::MOV => "mov",
        ty::CMOV => "cmov",
        ty::TRAP => "trap",
        ty::SWI => "swi",
        ty::CMP => "cmp",
        ty::ADD => "add",
        ty::SUB => "sub",
        ty::MUL => "mul",
        ty::DIV => "div",
        ty::SHR => "shr",
        ty::SHL => "shl",
        ty::SAR => "sar",
        ty::OR => "or",
        ty::AND => "and",
        ty::XOR => "xor",
        ty::NOT => "not",
        ty::STORE => "store",
        ty::LOAD => "load",
        ty::LEA => "lea",
        ty::ROR => "ror",
        ty::CAST => "cast",
        ty::SYNC => "sync",
        _ => "unk",
    }
}

/// The analysis fields of one instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Anal {
    pub ty: u64,
    pub family: &'static str,
    pub jump: Option<u64>,
    pub fail: Option<u64>,
    pub ptr: Option<u64>,
    pub val: Option<u64>,
    pub refptr: bool,
}

/// The default family, from the instruction name and the encoding space.
fn family(id: &str, w: u32) -> &'static str {
    if id == "udot" || id == "sdot" {
        return "cpu";
    }
    if id == "umov" || id == "smov" {
        let imm5 = (w >> 16) & 0x1f;
        let shift = (imm5.trailing_zeros() + 1).min(5);
        return if imm5 >> shift == 0 { "cpu" } else { "mmx" };
    }
    if id.starts_with("crc32") {
        return "crpt";
    }
    let op0 = (w >> 25) & 0xf;
    if op0 & 0b0101 == 0b0100 {
        return if w & (1 << 26) == 0 {
            "cpu"
        } else if (w >> 25) & 0x1f == 0b00110 {
            "mmx"
        } else {
            "fpu"
        };
    }
    if op0 & 0b0111 != 0b0111 {
        return "cpu";
    }
    if ["aes", "sha1", "sha256", "pmull"].iter().any(|p| id.starts_with(p)) {
        return "crpt";
    }
    if w & (1 << 28) != 0 && w & (1 << 30) == 0 { "fpu" } else { "mmx" }
}

fn imm(d: &Dec, i: usize) -> Option<u64> {
    match d.ops.get(i) {
        Some(DOp::Imm(v)) => Some(*v as u64),
        _ => None,
    }
}

fn is_reg(d: &Dec, i: usize, r: Reg) -> bool {
    matches!(d.ops.get(i), Some(DOp::Reg(x)) if *x == r)
}

fn is_imm(d: &Dec, i: usize) -> bool {
    matches!(d.ops.get(i), Some(DOp::Imm(_)))
}

fn is_mem(d: &Dec, i: usize) -> bool {
    matches!(d.ops.get(i), Some(DOp::Mem { .. }))
}

/// The displacement of operand `i` when it is a memory operand, else 0.
fn disp(d: &Dec, i: usize) -> i64 {
    match d.ops.get(i) {
        Some(DOp::Mem { disp, .. }) => *disp,
        _ => 0,
    }
}

const PAC_IDS: [&str; 19] = [
    "pacda", "pacdb", "pacdza", "pacdzb", "pacga", "pacia", "pacib", "paciza", "pacizb", "autda", "autdb", "autdza",
    "autdzb", "autia", "autib", "autiza", "autizb", "xpacd", "xpaci",
];
const PAC_HINTS: [&str; 14] = [
    "xpaclri", "pacia1716", "pacib1716", "autia1716", "autib1716", "paciaz", "paciasp", "pacibz", "pacibsp", "autiaz",
    "autiasp", "autibz", "autibsp", "pacm",
];
const STORES: [&str; 11] = ["strb", "sturb", "stur", "str", "stp", "stnp", "stxr", "stxrh", "stlxr", "stlxrh", "stxrb"];
const LOADS: [&str; 12] =
    ["ldur", "ldurb", "ldrsw", "ldrsb", "ldrsh", "ldr", "ldursw", "ldp", "ldnp", "ldpsw", "ldrh", "ldrb"];
const ESIL_REFPTR: [&str; 30] = [
    "ldrh", "ldur", "ldurb", "ldurh", "ldr", "ldrb", "ldxr", "ldxrb", "ldxrh", "ldaxr", "ldaxrb", "ldaxrh", "ldar",
    "ldarb", "ldarh", "ldrsb", "ldrsh", "ldrsw", "ldursb", "ldursh", "ldursw", "stxrb", "stxrh", "stxr", "strb", "strh",
    "stur", "sturb", "sturh", "str",
];

/// The analysis of `word` at `pc`, already decoded into `d`.
pub(crate) fn analyze(word: u32, d: &Dec, pc: u64) -> Anal {
    let id = d.id;
    let alias = d.alias.unwrap_or("");
    let mut a = Anal { ty: ty::NULL, family: family(id, word), jump: None, fail: None, ptr: None, val: None, refptr: false };
    let next = pc.wrapping_add(4);
    match id {
        _ if PAC_IDS.contains(&id) => {
            a.ty = ty::CMP;
            a.family = "sec";
        }
        "svc" => {
            a.ty = ty::SWI;
            a.val = imm(d, 0);
        }
        "adrp" | "adr" => {
            a.ty = ty::LEA;
            a.ptr = imm(d, 1);
        }
        "hint" => {
            if PAC_HINTS.contains(&alias) {
                a.ty = ty::CMP;
                a.family = "sec";
            } else {
                a.ty = ty::NOP;
            }
        }
        "sub" => {
            a.ty = ty::SUB;
            if is_reg(d, 0, Reg::Sp) {
                a.val = if is_imm(d, 2) && is_reg(d, 1, Reg::Sp) { imm(d, 2) } else { Some(imm(d, 1).unwrap_or(0)) };
            }
        }
        "msub" => a.ty = ty::SUB,
        "fdiv" | "sdiv" | "udiv" => a.ty = ty::DIV,
        "mul" | "smull" | "fmul" | "umull" => a.ty = ty::MUL,
        "add" => {
            a.ty = ty::ADD;
            a.val = if is_reg(d, 0, Reg::Sp) {
                Some(if let Some(v) = imm(d, 1) {
                    v.wrapping_neg()
                } else if is_imm(d, 2) && is_reg(d, 1, Reg::Sp) {
                    imm(d, 2).unwrap_or(0).wrapping_neg()
                } else {
                    0
                })
            } else {
                imm(d, 2)
            };
        }
        "adc" | "umaddl" | "smaddl" | "fmadd" | "madd" => a.ty = ty::ADD,
        "csel" | "fcsel" => a.ty = ty::CMOV,
        "movi" | "movk" | "movn" | "smov" | "umov" | "fmov" | "ubfm" | "bic" => a.ty = ty::MOV,
        "mrs" | "msr" => {
            a.ty = ty::MOV;
            a.family = "priv";
        }
        "movz" => {
            a.ty = ty::MOV;
            a.ptr = Some(0);
            a.val = imm(d, 1);
        }
        "uxtb" | "sxtb" => {
            a.ty = ty::CAST;
            a.ptr = Some(0);
        }
        "brk" | "hlt" => a.ty = ty::TRAP,
        "dmb" | "dsb" | "isb" => {
            a.ty = ty::SYNC;
            a.family = "thread";
        }
        "dup" | "xtn" | "xtn2" | "rev64" | "ext" | "ins" => a.ty = ty::MOV,
        "lsl" | "shl" | "ushll" => a.ty = ty::SHL,
        "lsr" => a.ty = ty::SHR,
        "asr" => a.ty = ty::SAR,
        "neg" => a.ty = ty::NOT,
        "fcmp" | "ccmp" | "ccmn" => {
            a.ty = ty::CMP;
            a.val = imm(d, 1);
        }
        "adds" => {
            a.ty = if alias == "cmn" { ty::CMP } else { ty::ADD };
            a.val = imm(d, 1);
        }
        "subs" => {
            a.ty = if alias == "cmp" { ty::CMP } else { ty::SUB };
            a.val = imm(d, 1);
        }
        "ands" => {
            a.ty = if alias == "tst" { ty::CMP } else { ty::AND };
            a.val = imm(d, 1);
        }
        "ror" => a.ty = ty::ROR,
        "and" => a.ty = ty::AND,
        "orr" | "orn" => {
            a.ty = ty::OR;
            a.val = imm(d, 2);
        }
        "eor" | "eon" => a.ty = ty::XOR,
        _ if STORES.contains(&id) => a.ty = ty::STORE,
        _ if LOADS.contains(&id) => {
            a.ty = ty::LOAD;
            let base = match d.ops.get(1) {
                Some(DOp::Mem { base, .. }) => *base,
                Some(DOp::Reg(r)) => Some(*r),
                _ => None,
            };
            if base == Some(Reg::X(29)) {
                a.ptr = Some(disp(d, 1) as u64);
            } else if let Some(v) = imm(d, 1) {
                a.ptr = Some(u64::from((v as u32 as i32).unsigned_abs()));
                a.refptr = true;
            } else {
                a.ptr = Some(u64::from((disp(d, 1) as i32).unsigned_abs()));
                a.refptr = true;
            }
        }
        "blraa" | "blraaz" | "blrab" | "blrabz" => {
            a.ty = ty::RCALL;
            a.family = "sec";
        }
        "braa" | "braaz" | "brab" | "brabz" => {
            a.ty = ty::RJMP;
            a.family = "sec";
        }
        "ldraa" | "ldrab" => {
            a.ty = ty::LOAD;
            a.family = "sec";
        }
        "retaa" | "retab" | "eretaa" | "eretab" => {
            a.ty = ty::RET;
            a.family = "sec";
        }
        "eret" => {
            a.ty = ty::RET;
            a.family = "priv";
        }
        "ret" => a.ty = ty::RET,
        "bl" => {
            a.ty = ty::CALL;
            a.jump = imm(d, 0);
            a.fail = Some(next);
        }
        "blr" => {
            a.ty = ty::RCALL;
            a.fail = Some(next);
        }
        "cbz" | "cbnz" => {
            a.ty = ty::CJMP;
            a.jump = imm(d, 1);
            a.fail = Some(next);
        }
        "tbz" | "tbnz" => {
            a.ty = ty::CJMP;
            a.jump = imm(d, 2);
            a.fail = Some(next);
        }
        "br" => a.ty = ty::RJMP,
        "b" => {
            a.jump = imm(d, 0);
            if d.cc.is_some_and(|c| c < 14) {
                a.ty = ty::CJMP;
                a.fail = Some(next);
            } else {
                a.ty = ty::JMP;
            }
        }
        _ => {}
    }
    if ESIL_REFPTR.contains(&id) && is_mem(d, 1) {
        a.refptr = true;
    }
    a.ptr = a.ptr.filter(|&v| v != u64::MAX);
    a.val = a.val.filter(|&v| v != u64::MAX);
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families_by_encoding() {
        // ldr q0, [x8] (SIMD&FP load) / ld1 (structure) / ldr x21, [x0, 8]
        assert_eq!(family("ldr", 0x3dc00100), "fpu");
        assert_eq!(family("ld1", 0x4cdfa462), "mmx");
        assert_eq!(family("ldr", 0xf9400415), "cpu");
        // fmov w0, s0 (scalar FP) / add v0.2d (vector)
        assert_eq!(family("fmov", 0x1e260000), "fpu");
        assert_eq!(family("add", 0x4ee18400), "mmx");
        assert_eq!(family("udot", 0x6e809401), "cpu");
        // mov w10, v6.s[2] (lane 2) / lane 0
        assert_eq!(family("umov", 0x0e143cca), "mmx");
        assert_eq!(family("umov", 0x0e043cca), "cpu");
        assert_eq!(family("aese", 0x4e284800), "crpt");
        assert_eq!(family("crc32b", 0x1ac14000), "crpt");
    }

    #[test]
    fn names() {
        assert_eq!(type_name(ty::CJMP), "cjmp");
        assert_eq!(type_name(ty::RJMP), "rjmp");
        assert_eq!(type_name(0x1234), "unk");
    }
}
