//! Concrete emulation of a function's blocks, as Rizin 0.9.0's `aaa`
//! emulation pass computes the targets of indirect jumps (`br`).
//!
//! The pass walks each function's blocks depth first from the entry,
//! every block once, with the register file cleared at the start of the
//! function: a conditional branch goes to its target first, whatever the
//! flags say, and its fall-through later from the state the branch saw;
//! calls are not followed (black-box, see [`Emu::run_flow`]). Values are those Rizin's per-instruction expression gives,
//! which is not always the architecture's result (observed in the golden
//! `pdfj` expression strings, `esil`):
//! - flag-setting `subs`/`ands` (and `cmp`/`tst`) only set the flags, the
//!   destination keeps its value; `adds`/`cmn` (immediate or register)
//!   change nothing; `tst`/`ands` with a register operand compares by
//!   subtraction;
//! - `sxtb`/`sxth`/`sxtw`, `uxtb`/`uxth`, `csinv`/`csetm`/`csneg`, `ldpsw`,
//!   `smulh`/`umulh`, `adcs`/`sbcs`, `bics` change nothing;
//! - an extended register operand is not masked (`uxtb`/`uxth`), only the
//!   sign-extending ones extend;
//! - `bic`/`orn` ignore the shift of their second operand; `adc` ignores
//!   the carry, `sbc` subtracts it;
//! - shift-and-extract aliases use Rizin's operand reading: `lsl #n`
//!   shifts by `immr mod 32`, `ubfiz` by `64 - immr`, `bfxil` inserts the
//!   field at `immr`; `sbfx` keeps `imms` bits and sign-extends from there;
//! - conditional compare with an immediate compares unconditionally;
//! - a post-indexed single-register load or store advances the base by
//!   twice the offset, after using base + offset as the address;
//! - writes to a W register replace only the low 32 bits;
//! - a literal load reads at the low 32 bits of the literal's address.
//!
//! Memory reads see the image as Rizin maps it: a segment's zero-fill
//! tail reads the file's bytes past `filesize` where the file has them
//! (black-box: a `__bss` pointer loaded before a `br` gave the file's bytes
//! at that offset as the target), zero past the file's end; unmapped bytes,
//! the stack included, read 0xff; stores are not kept, so a stack slot
//! read back after storing zero reads all ones (an obfuscated framework's
//! `str xzr, [sp, #0x38]; ldr x11, [sp, #0x38]` dispatch only lands on
//! Rizin's targets that way).
//!
//! A64 encodings are from the Arm Architecture Reference Manual.

use super::fcn_cfg::{Block, Code};

/// Where `sp` starts: the pass starts every function from the register
/// file as it was before the pass, all zero, `sp` included (black-box:
/// `sp` read back at a `br` in a function whose only `sp` change is
/// `sub sp, sp, #0x50` is `-0x50`). Stack slots are therefore just below
/// address 0 (unmapped) and `sp`-relative reads with a positive offset
/// past the frame read the image's first bytes.
const SP0: u64 = 0;

/// The flags, as one more bit after `x[0..32]` in an [`Effects`] mask.
const FLAGS: u64 = 1 << 32;
/// Every register and the flags.
const ALL: u64 = (1 << 33) - 1;

/// What [`Emu::step`] does to the registers and flags on one word, as bit
/// masks over `x[0..32]` (bit 31 the stack pointer) and [`FLAGS`].
#[derive(Clone, Copy)]
struct Effects {
    /// Everything it may write.
    may: u64,
    /// Whether `kill` and `uses` are exact.
    known: bool,
    /// What it always writes whole.
    kill: u64,
    /// What the written values are made from (a register written in part,
    /// or perhaps not at all, is among them).
    uses: u64,
}

const NONE: Effects = Effects { may: 0, known: true, kill: 0, uses: 0 };

/// A cheap superset of [`Effects::may`] of `w`, without branches: by the
/// top-level class, which of `rd`/`rt`, bits 10..15, `rn`, `rm`, the flags
/// and x30 it may write.
#[inline]
fn may_write(w: u32) -> u64 {
    // Bit 0 `rd`, 1 bits 10..15, 2 `rn`, 3 `rm`, 4 the flags, 5 x30.
    const BY_CLASS: [u8; 16] = [0, 0, 0, 0, 15, 17, 15, 0, 17, 17, 32, 32, 15, 17, 15, 0];
    let sel = u64::from(BY_CLASS[bits(w, 25, 4) as usize]);
    let on = |k: u64| 0u64.wrapping_sub((sel >> k) & 1);
    let bit = |r: u32| 1u64 << r;
    (bit(bits(w, 0, 5)) & on(0))
        | (bit(bits(w, 10, 5)) & on(1))
        | (bit(bits(w, 5, 5)) & on(2))
        | (bit(bits(w, 16, 5)) & on(3))
        | (FLAGS & on(4))
        | (bit(30) & on(5))
}

/// [`Effects`] of `w`, mirroring [`Emu::step`] case by case (its loads
/// read the image, which no step changes, so a loaded value is made from
/// the address alone).
fn effects(w: u32) -> Effects {
    let bit = |r: u32| 1u64 << r;
    // A source operand where 31 is the zero register.
    let gz = |r: u32| if r == 31 { 0 } else { bit(r) };
    let sf = w >> 31 == 1;
    let rd = bits(w, 0, 5);
    let rn = bits(w, 5, 5);
    let rm = bits(w, 16, 5);
    // `setsp(r, full, ..)`: a W write keeps the high half.
    let setsp = |r: u32, full: bool, uses: u64| {
        if full { Effects { may: bit(r), known: true, kill: bit(r), uses } } else { Effects { may: bit(r), known: true, kill: 0, uses: uses | bit(r) } }
    };
    // `set(r, full, ..)`: 31 discards.
    let set = |r: u32, full: bool, uses: u64| if r == 31 { NONE } else { setsp(r, full, uses) };
    let flags = |uses: u64| Effects { may: FLAGS, known: true, kill: FLAGS, uses };
    let unknown = |may: u64| Effects { may, known: false, kill: 0, uses: 0 };
    let join = |a: Effects, b: Effects| Effects { may: a.may | b.may, known: a.known && b.known, kill: a.kill | b.kill, uses: a.uses | b.uses };
    match bits(w, 25, 4) {
        0b1000 | 0b1001 => match bits(w, 23, 6) {
            0b100000 | 0b100001 => set(rd, true, 0),
            0b100010 => match (bits(w, 30, 1), bits(w, 29, 1)) {
                (_, 0) => setsp(rd, sf, bit(rn)),
                (1, 1) => flags(bit(rn)),
                _ => NONE,
            },
            0b100100 => {
                let size = if sf { 64 } else { 32 };
                if bit_mask(bits(w, 22, 1), bits(w, 10, 6), bits(w, 16, 6), size).is_none() {
                    NONE
                } else if bits(w, 29, 2) == 3 {
                    flags(gz(rn))
                } else {
                    setsp(rd, sf, gz(rn))
                }
            }
            0b100101 => match bits(w, 29, 2) {
                0 | 2 => set(rd, sf, 0),
                3 => set(rd, sf, gz(rd)),
                _ => NONE,
            },
            0b100110 if !bitfield_ok(w) => NONE,
            0b100110 => {
                let width = if sf { 64 } else { 32 };
                let (immr, imms) = (bits(w, 16, 6), bits(w, 10, 6));
                // All but the extensions `bitfield` leaves without an
                // expression (`sxt*`, and `uxtb`/`uxth` of a W register).
                let writes = match bits(w, 29, 2) {
                    0 => !(immr == 0 && imms != width - 1 && matches!(imms, 7 | 15 | 31)),
                    1 => return set(rd, sf, gz(rn) | gz(rd)),
                    2 => !(!sf && immr == 0 && matches!(imms, 7 | 15)),
                    _ => false,
                };
                if writes { set(rd, sf, gz(rn)) } else { NONE }
            }
            0b100111 => set(rd, sf, gz(rn) | gz(rm)),
            _ => NONE,
        },
        0b1010 | 0b1011 => {
            // `bl` and `blr` write x30 (from the address alone); with no
            // `clobber`, a call changes nothing else.
            let blr = w & 0xfe00_0000 == 0xd600_0000 && matches!(bits(w, 21, 4), 1 | 9);
            if w & 0xfc00_0000 == 0x9400_0000 || blr { setsp(30, true, 0) } else { NONE }
        }
        0b0101 | 0b1101 => {
            let op2 = bits(w, 21, 4);
            let ops = gz(rn) | gz(rm);
            if bits(w, 28, 1) == 0 {
                if op2 & 0b1000 == 0 {
                    match (bits(w, 29, 2), bits(w, 21, 1)) {
                        (3, 0) => flags(ops),
                        (3, _) => NONE,
                        _ => set(rd, sf, ops),
                    }
                } else if op2 & 1 == 0 {
                    match bits(w, 29, 2) {
                        0 | 2 => set(rd, sf, ops),
                        3 => flags(ops),
                        _ => NONE,
                    }
                } else {
                    match bits(w, 29, 2) {
                        0 | 2 => setsp(rd, sf, bit(rn) | gz(rm)),
                        3 => flags(bit(rn) | gz(rm)),
                        _ => NONE,
                    }
                }
            } else {
                match op2 {
                    0b0000 => match bits(w, 29, 2) {
                        _ if bits(w, 10, 6) != 0 => NONE,
                        0 => set(rd, sf, ops),
                        2 => set(rd, sf, ops | FLAGS),
                        _ => NONE,
                    },
                    0b0010 => {
                        if bits(w, 29, 1) == 0 {
                            NONE
                        } else if bits(w, 11, 1) == 1 {
                            flags(gz(rn))
                        } else {
                            Effects { may: FLAGS, known: true, kill: 0, uses: FLAGS | ops }
                        }
                    }
                    0b0100 => match (bits(w, 29, 1), bits(w, 30, 1), bits(w, 10, 2)) {
                        (0, 0, 0 | 1) => set(rd, sf, ops | FLAGS),
                        _ => NONE,
                    },
                    0b0110 if bits(w, 30, 1) == 0 => match bits(w, 10, 6) {
                        _ if bits(w, 29, 1) == 1 => NONE,
                        // A division by zero writes nothing.
                        2 | 3 => set(rd, false, ops),
                        8..=11 => set(rd, sf, ops),
                        _ => NONE,
                    },
                    0b0110 => match bits(w, 10, 6) {
                        _ if bits(w, 16, 5) != 0 || bits(w, 29, 1) == 1 => NONE,
                        0 | 4 => set(rd, sf, gz(rn)),
                        _ => NONE,
                    },
                    _ if op2 & 0b1000 != 0 => match bits(w, 21, 3) {
                        0 => set(rd, sf, ops | gz(bits(w, 10, 5))),
                        1 | 5 => set(rd, sf, ops | gz(bits(w, 10, 5))),
                        _ => NONE,
                    },
                    _ => NONE,
                }
            }
        }
        0b0100 | 0b0110 | 0b1100 | 0b1110 => {
            let rt = rd;
            let v = bits(w, 26, 1) == 1;
            if w & 0x3b00_0000 == 0x1800_0000 {
                // Load register (literal)
                if v {
                    return NONE;
                }
                match bits(w, 30, 2) {
                    0 => set(rt, false, 0),
                    1 | 2 => set(rt, true, 0),
                    _ => NONE,
                }
            } else if w & 0x3a00_0000 == 0x2800_0000 {
                // Load/store pair
                let (opc, load, idx, rt2) = (bits(w, 30, 2), bits(w, 22, 1) == 1, bits(w, 23, 2), bits(w, 10, 5));
                if v || opc == 1 || opc == 3 {
                    return NONE;
                }
                let wb = if matches!(idx, 1 | 3) { setsp(rn, true, bit(rn)) } else { NONE };
                if !load {
                    return wb;
                }
                if rt == rt2 || (wb.may != 0 && (rt == rn || rt2 == rn)) {
                    return unknown(bit(rt) | bit(rt2) | bit(rn));
                }
                join(join(set(rt, opc == 2, bit(rn)), set(rt2, opc == 2, bit(rn))), wb)
            } else if w & 0x3f00_0000 == 0x0800_0000 {
                // Exclusive and acquire/release
                let size = bits(w, 30, 2);
                if bits(w, 21, 1) == 1 {
                    NONE
                } else if bits(w, 22, 1) == 1 {
                    set(rt, size == 3, bit(rn))
                } else if bits(w, 23, 1) == 0 && bits(w, 15, 1) == 0 && size >= 2 {
                    set(rm, false, 0)
                } else {
                    NONE
                }
            } else if w & 0x3a00_0000 != 0x3800_0000 || v {
                NONE
            } else {
                // Load/store register: immediate, unscaled, pre/post-indexed,
                // register offset.
                let (size, opc) = (bits(w, 30, 2), bits(w, 22, 2));
                if size == 3 && opc >= 2 {
                    return NONE;
                }
                let (wb, addr) = if bits(w, 24, 1) == 1 {
                    (false, bit(rn))
                } else if bits(w, 21, 1) == 0 {
                    match bits(w, 10, 2) {
                        0 => (false, bit(rn)),
                        1 | 3 => (true, bit(rn)),
                        _ => return NONE,
                    }
                } else if bits(w, 10, 2) == 2 {
                    (false, bit(rn) | gz(rm))
                } else {
                    return NONE;
                };
                let wb = if wb { setsp(rn, true, bit(rn)) } else { NONE };
                if wb.may != 0 && rt == rn && opc != 0 {
                    return unknown(bit(rt));
                }
                let t = match opc {
                    0 => NONE,
                    1 => set(rt, size == 3, addr),
                    2 => set(rt, true, addr),
                    _ => set(rt, false, addr),
                };
                join(t, wb)
            }
        }
        _ => NONE,
    }
}

/// The words of `[lo, hi]` (in address order) that can change where a
/// `br` in `[lo, hi]` jumps when stepped in turn: each `br`, and each word
/// that may write a register (or the flags) some later `br` target is
/// made from. One pass back from `hi` with each word's [`effects`]; a word
/// left out writes only what no later target depends on, so stepping the
/// rest from any state gives every `br` the target stepping all of them
/// gives (with no `clobber`, as [`effects`] assumes).
///
/// With `more`, everything counts after `hi` too (for a piece of a longer
/// stretch).
pub(super) fn needed_words(code: &Code, lo: u64, hi: u64, more: bool) -> Vec<(u64, u32)> {
    let mut v = Vec::new();
    let mut live = if more { ALL } else { 0 };
    let lo = lo & !3;
    let mut pc = hi & !3;
    if pc < lo {
        return v;
    }
    let bytes = pc.checked_add(4).and_then(|e| code.plain(lo, e));
    let word = |pc: u64| match bytes {
        Some(b) => {
            let i = (pc - lo) as usize;
            u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
        }
        None => code.word(pc),
    };
    while pc >= lo {
        let w = word(pc);
        let br = w & 0xfe00_0000 == 0xd600_0000 && matches!(bits(w, 21, 4), 0 | 8);
        let e = if may_write(w) & live != 0 { effects(w) } else { NONE };
        if e.may & live != 0 {
            live = if e.known { (live & !e.kill) | e.uses } else { ALL };
            v.push((pc, w));
        } else if br {
            v.push((pc, w));
        }
        if br && bits(w, 5, 5) != 31 {
            live |= 1 << bits(w, 5, 5);
        }
        if pc < 4 {
            break;
        }
        pc -= 4;
    }
    v.reverse();
    v
}

/// How far below its entry a function's straight run starts at most.
pub(super) const SWEEP_MAX: u64 = 1 << 24;

/// One emulator: registers and NZCV.
pub(super) struct Emu<'c, 'a> {
    code: &'c Code<'a>,
    /// x0..x30, then sp at index 31.
    x: [u64; 32],
    zf: bool,
    nf: bool,
    cf: bool,
    vf: bool,
    /// Diagnostics: `(pc, address)` of every memory access when enabled.
    pub(super) trace: Option<Vec<(u64, u64)>>,
    pc: u64,
    /// What a byte nothing is mapped at reads as (0xff, as observed).
    pub(super) fill: u8,
    /// If set, every call leaves this value in `x0..x17` (the registers
    /// a callee may change); the expression leaves them alone.
    pub(super) clobber: Option<u64>,
    /// The function's entry, where the walk of [`Emu::run_flow`] starts.
    pub(super) entry: u64,
    /// Whether [`Emu::run_flow`] first runs straight from the lowest block
    /// up to the entry.
    pub(super) sweep: bool,
}

#[inline]
fn bits(w: u32, lo: u32, n: u32) -> u32 {
    (w >> lo) & ((1u32 << n) - 1)
}

#[inline]
fn sext(v: u64, n: u32) -> u64 {
    if n == 0 || n >= 64 {
        return v;
    }
    (((v << (64 - n)) as i64) >> (64 - n)) as u64
}

#[inline]
fn mask(n: u32) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

/// Whether `w` (in the bitfield class) is an allocated SBFM/BFM/UBFM:
/// `opc` not 3, `N` equal to `sf`, and for a W register `immr` and `imms`
/// below 32 (as the disassembler decodes it, `pdf::a64`). Anything else
/// has no expression, so the pass changes nothing on it.
#[inline]
fn bitfield_ok(w: u32) -> bool {
    let sf = w >> 31;
    bits(w, 29, 2) != 3 && bits(w, 22, 1) == sf && (sf == 1 || (bits(w, 16, 6) | bits(w, 10, 6)) < 32)
}

/// A64 `DecodeBitMasks` (the `wmask` immediate of the logical-immediate
/// class); `None` for reserved encodings.
fn bit_mask(n: u32, imms: u32, immr: u32, size: u32) -> Option<u64> {
    let combined = (n << 6) | (!imms & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    let esize = 1u32 << len;
    let levels = esize - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let welem = mask(s + 1);
    let elem = if r == 0 { welem } else { ((welem >> r) | (welem << (esize - r))) & mask(esize) };
    let mut v = 0u64;
    let mut i = 0;
    while i < size {
        v |= elem << i;
        i += esize;
    }
    Some(v & mask(size))
}

impl<'c, 'a> Emu<'c, 'a> {
    pub(super) fn new(code: &'c Code<'a>) -> Emu<'c, 'a> {
        let mut e = Emu { code, x: [0; 32], zf: false, nf: false, cf: false, vf: false, trace: None, pc: 0, fill: 0xff, clobber: None, entry: 0, sweep: true };
        e.x[31] = SP0;
        e
    }

    /// Clears registers and flags.
    /// Sets `xr` (diagnostics).
    pub(super) fn set_reg(&mut self, r: usize, v: u64) {
        self.x[r] = v;
    }

    pub(super) fn reset(&mut self) {
        self.x = [0; 32];
        self.x[31] = SP0;
        (self.zf, self.nf, self.cf, self.vf) = (false, false, false, false);
    }

    /// Register `r` as a source operand: 31 is the zero register.
    #[inline]
    fn r(&self, r: u32, sf: bool) -> u64 {
        if r == 31 {
            0
        } else if sf {
            self.x[r as usize]
        } else {
            self.x[r as usize] & 0xffff_ffff
        }
    }

    /// Register `r` as a source operand where 31 is `sp`.
    #[inline]
    fn rsp(&self, r: u32, sf: bool) -> u64 {
        let v = self.x[r as usize];
        if sf { v } else { v & 0xffff_ffff }
    }

    /// Writes register `r` (31 discards); a W write keeps the high half.
    #[inline]
    fn set(&mut self, r: u32, sf: bool, v: u64) {
        if r != 31 {
            self.setsp(r, sf, v);
        }
    }

    /// Writes register `r` where 31 is `sp`.
    #[inline]
    fn setsp(&mut self, r: u32, sf: bool, v: u64) {
        let x = &mut self.x[r as usize];
        *x = if sf { v } else { (*x & !0xffff_ffff) | (v & 0xffff_ffff) };
    }

    fn read(&mut self, a: u64, n: u32) -> u64 {
        if let Some(t) = self.trace.as_mut() {
            t.push((self.pc, a));
        }
        self.code.read_file(a, n, self.fill)
    }

    /// A store: not kept (see the module documentation).
    fn write(&mut self, a: u64) {
        if let Some(t) = self.trace.as_mut() {
            t.push((self.pc, a));
        }
    }

    /// Flags of `a - b` at width 32 or 64 (the expression's `==`).
    fn cmp(&mut self, a: u64, b: u64, sf: bool) {
        let w = if sf { 64 } else { 32 };
        let m = mask(w);
        let (a, b) = (a & m, b & m);
        let r = a.wrapping_sub(b) & m;
        self.zf = r == 0;
        self.nf = (r >> (w - 1)) & 1 == 1;
        self.cf = a >= b;
        let sa = (a >> (w - 1)) & 1;
        let sb = (b >> (w - 1)) & 1;
        let sr = (r >> (w - 1)) & 1;
        self.vf = sa != sb && sr != sa;
    }

    /// Flags of an `&` result.
    fn test(&mut self, r: u64, sf: bool) {
        let w = if sf { 64 } else { 32 };
        let r = r & mask(w);
        self.zf = r == 0;
        self.nf = (r >> (w - 1)) & 1 == 1;
        self.cf = true;
        self.vf = false;
    }

    fn cond(&self, c: u32) -> bool {
        let v = match c >> 1 {
            0 => self.zf,
            1 => self.cf,
            2 => self.nf,
            3 => self.vf,
            4 => self.cf && !self.zf,
            5 => self.nf == self.vf,
            6 => self.nf == self.vf && !self.zf,
            _ => true,
        };
        if c & 1 == 1 && c != 15 { !v } else { v }
    }

    /// The shifted-register operand `rm` (`asr` as the expression computes it:
    /// a 64-bit arithmetic shift of the zero-extended value).
    fn shifted(&self, w: u32, sf: bool) -> u64 {
        let v = self.r(bits(w, 16, 5), sf);
        let n = bits(w, 10, 6);
        let width = if sf { 64 } else { 32 };
        match bits(w, 22, 2) {
            0 => v.checked_shl(n).unwrap_or(0),
            1 => v.checked_shr(n).unwrap_or(0),
            2 => ((v as i64) >> n.min(63)) as u64,
            _ => {
                let n = n % width;
                if n == 0 { v } else { ((v >> n) | (v << (width - n))) & mask(width) }
            }
        }
    }

    /// The extended-register operand.
    fn extended(&self, w: u32) -> u64 {
        let rm = bits(w, 16, 5);
        let opt = bits(w, 13, 3);
        let sh = bits(w, 10, 3);
        let v = match opt {
            4 => sext(self.r(rm, false), 8),
            5 => sext(self.r(rm, false), 16),
            6 => sext(self.r(rm, false), 32),
            3 | 7 => self.r(rm, true),
            _ => self.r(rm, false),
        };
        v.checked_shl(sh).unwrap_or(0)
    }

    /// Runs one instruction at `pc`. Returns the target of a `br` (or its
    /// pointer-authenticating forms).
    pub(super) fn step(&mut self, pc: u64, w: u32) -> Option<u64> {
        self.pc = pc;
        let op0 = bits(w, 25, 4);
        match op0 {
            0b1000 | 0b1001 => self.dp_imm(pc, w),
            0b1010 | 0b1011 => return self.branch(pc, w),
            0b0101 | 0b1101 => self.dp_reg(w),
            0b0100 | 0b0110 | 0b1100 | 0b1110 => self.ldst(pc, w),
            _ => {}
        }
        None
    }

    fn dp_imm(&mut self, pc: u64, w: u32) {
        let sf = w >> 31 == 1;
        let rd = bits(w, 0, 5);
        let rn = bits(w, 5, 5);
        match bits(w, 23, 6) {
            0b100000 | 0b100001 => {
                // ADR / ADRP
                let imm = sext(u64::from((bits(w, 5, 19) << 2) | bits(w, 29, 2)), 21);
                let v = if sf { (pc & !0xfff).wrapping_add(imm << 12) } else { pc.wrapping_add(imm) };
                self.set(rd, true, v);
            }
            0b100010 => {
                // ADD / SUB (immediate)
                let mut imm = u64::from(bits(w, 10, 12));
                if bits(w, 22, 1) == 1 {
                    imm <<= 12;
                }
                let sub = bits(w, 30, 1) == 1;
                let s = bits(w, 29, 1) == 1;
                let a = self.rsp(rn, sf);
                match (sub, s) {
                    (false, false) => self.setsp(rd, sf, a.wrapping_add(imm)),
                    (true, false) => self.setsp(rd, sf, a.wrapping_sub(imm)),
                    (true, true) => self.cmp(a, imm, sf),
                    (false, true) => {}
                }
            }
            0b100100 => {
                // Logical (immediate)
                let size = if sf { 64 } else { 32 };
                let Some(imm) = bit_mask(bits(w, 22, 1), bits(w, 10, 6), bits(w, 16, 6), size) else { return };
                let a = self.r(rn, sf);
                match bits(w, 29, 2) {
                    0 => self.setsp(rd, sf, a & imm),
                    1 => self.setsp(rd, sf, a | imm),
                    2 => self.setsp(rd, sf, a ^ imm),
                    _ => self.test(a & imm, sf),
                }
            }
            0b100101 => {
                // Move wide
                let hw = bits(w, 21, 2) * 16;
                let imm = u64::from(bits(w, 5, 16)) << hw;
                let m = if sf { u64::MAX } else { 0xffff_ffff };
                match bits(w, 29, 2) {
                    0 => self.set(rd, sf, !imm & m),
                    2 => self.set(rd, sf, imm),
                    3 => {
                        let v = (self.r(rd, sf) & !(0xffffu64 << hw)) | imm;
                        self.set(rd, sf, v);
                    }
                    _ => {}
                }
            }
            0b100110 => self.bitfield(w, sf, rd, rn),
            0b100111 => {
                // EXTR (ROR immediate when rn == rm): (rn:rm) >> lsb
                let width = if sf { 64 } else { 32 };
                let lsb = bits(w, 10, 6) % width;
                let lo = self.r(bits(w, 16, 5), sf);
                let hi = self.r(rn, sf);
                let v = if lsb == 0 { lo } else { ((lo >> lsb) | (hi << (width - lsb))) & mask(width) };
                self.set(rd, sf, v);
            }
            _ => {}
        }
    }

    fn bitfield(&mut self, w: u32, sf: bool, rd: u32, rn: u32) {
        if !bitfield_ok(w) {
            return;
        }
        // From here `immr` and `imms` are below `width`.
        let width = if sf { 64 } else { 32 };
        let immr = bits(w, 16, 6);
        let imms = bits(w, 10, 6);
        let src = self.r(rn, sf);
        match bits(w, 29, 2) {
            0 => {
                // SBFM: asr, sbfiz, sxt*, sbfx
                if imms == width - 1 {
                    self.set(rd, sf, ((src as i64) >> immr.min(63)) as u64);
                } else if imms < immr {
                    let lsb = 64u32.wrapping_sub(immr) & 63;
                    let v = sext(src & mask(imms + 1), imms);
                    self.set(rd, sf, v.checked_shl(lsb).unwrap_or(0));
                } else if immr == 0 && matches!(imms, 7 | 15 | 31) {
                    // sxtb / sxth / sxtw: no expression
                } else {
                    let v = (src & (mask(imms) << immr)) >> immr;
                    self.set(rd, sf, sext(v, imms));
                }
            }
            1 => {
                // BFM: bfi (field at width - immr) and bfxil (field at immr)
                let (lsb, len) = if imms < immr { (width - immr, imms + 1) } else { (immr, imms - immr + 1) };
                let fm = mask(len).checked_shl(lsb).unwrap_or(0);
                let dst = self.r(rd, sf);
                let v = (dst & !fm) | ((src & mask(len)).checked_shl(lsb).unwrap_or(0));
                self.set(rd, sf, v);
            }
            2 => {
                // UBFM: lsl, lsr, ubfiz, uxt*, ubfx
                if imms != width - 1 && imms + 1 == immr {
                    self.set(rd, sf, src.checked_shl(immr & 31).unwrap_or(0));
                } else if imms == width - 1 {
                    self.set(rd, sf, src.checked_shr(immr).unwrap_or(0));
                } else if imms < immr {
                    let sh = 64 - immr;
                    self.set(rd, sf, (src & mask(imms + 1)).checked_shl(sh).unwrap_or(0));
                } else if !sf && immr == 0 && matches!(imms, 7 | 15) {
                    // uxtb / uxth: no expression
                } else {
                    self.set(rd, sf, (src & (mask(imms - immr + 1) << immr)) >> immr);
                }
            }
            _ => {}
        }
    }

    fn called(&mut self) {
        if let Some(v) = self.clobber {
            self.x[..18].fill(v);
        }
    }

    fn branch(&mut self, pc: u64, w: u32) -> Option<u64> {
        // BL
        if w & 0xfc00_0000 == 0x9400_0000 {
            self.setsp(30, true, pc.wrapping_add(4));
            self.called();
            return None;
        }
        // Unconditional branch (register)
        if w & 0xfe00_0000 == 0xd600_0000 {
            let opc = bits(w, 21, 4);
            let rn = bits(w, 5, 5);
            let t = self.r(rn, true);
            match opc {
                0 | 8 => return Some(t),
                1 | 9 => {
                    self.setsp(30, true, pc.wrapping_add(4));
                    self.called();
                }
                _ => {}
            }
        }
        None
    }

    fn dp_reg(&mut self, w: u32) {
        let sf = w >> 31 == 1;
        let rd = bits(w, 0, 5);
        let rn = bits(w, 5, 5);
        let rm = bits(w, 16, 5);
        let op1 = bits(w, 28, 1);
        let op2 = bits(w, 21, 4);
        if op1 == 0 {
            if op2 & 0b1000 == 0 {
                // Logical (shifted register)
                let a = self.r(rn, sf);
                let neg = bits(w, 21, 1) == 1;
                match (bits(w, 29, 2), neg) {
                    (0, false) => self.set(rd, sf, a & self.shifted(w, sf)),
                    (1, false) => self.set(rd, sf, a | self.shifted(w, sf)),
                    (2, false) => self.set(rd, sf, a ^ self.shifted(w, sf)),
                    (3, false) => {
                        let b = self.shifted(w, sf);
                        self.cmp(a, b, sf);
                    }
                    // bic / orn / eon: the second operand unshifted, inverted
                    (0, true) => {
                        let m = if sf { u64::MAX } else { 0xffff_ffff };
                        self.set(rd, sf, a & (self.r(rm, sf) ^ m));
                    }
                    (1, true) => self.set(rd, sf, a | !self.r(rm, sf)),
                    (2, true) => self.set(rd, sf, a ^ !self.r(rm, sf)),
                    _ => {}
                }
            } else if op2 & 1 == 0 {
                // Add/sub (shifted register)
                let a = self.r(rn, sf);
                let b = self.shifted(w, sf);
                match bits(w, 29, 2) {
                    0 => self.set(rd, sf, a.wrapping_add(b)),
                    2 => self.set(rd, sf, a.wrapping_sub(b)),
                    3 => self.cmp(a, b, sf),
                    _ => {}
                }
            } else {
                // Add/sub (extended register)
                let a = self.rsp(rn, sf);
                let b = self.extended(w);
                match bits(w, 29, 2) {
                    0 => self.setsp(rd, sf, a.wrapping_add(b)),
                    2 => self.setsp(rd, sf, a.wrapping_sub(b)),
                    3 => self.cmp(a, b, sf),
                    _ => {}
                }
            }
            return;
        }
        match op2 {
            0b0000 => {
                // ADC / SBC (no flags forms)
                if bits(w, 10, 6) != 0 {
                    return;
                }
                let (a, b) = (self.r(rn, sf), self.r(rm, sf));
                match bits(w, 29, 2) {
                    0 => self.set(rd, sf, a.wrapping_add(b)),
                    2 => self.set(rd, sf, a.wrapping_sub(b.wrapping_add(u64::from(self.cf)))),
                    _ => {}
                }
            }
            0b0010 => {
                // CCMP / CCMN
                if bits(w, 29, 1) == 0 {
                    return;
                }
                let a = self.r(rn, sf);
                if bits(w, 11, 1) == 1 {
                    self.cmp(a, u64::from(rm), sf);
                } else if self.cond(bits(w, 12, 4)) {
                    let b = self.r(rm, sf);
                    self.cmp(a, b, sf);
                }
            }
            0b0100 => {
                // Conditional select
                if bits(w, 29, 1) == 1 {
                    return;
                }
                let c = self.cond(bits(w, 12, 4));
                let (a, b) = (self.r(rn, sf), self.r(rm, sf));
                match (bits(w, 30, 1), bits(w, 10, 2)) {
                    (0, 0) => self.set(rd, sf, if c { a } else { b }),
                    (0, 1) => self.set(rd, sf, if c { a } else { b.wrapping_add(1) }),
                    _ => {}
                }
            }
            0b0110 => {
                if bits(w, 30, 1) == 0 {
                    self.dp2(w, sf, rd, rn, rm);
                } else {
                    self.dp1(w, sf, rd, rn);
                }
            }
            _ if op2 & 0b1000 != 0 => self.dp3(w, sf, rd, rn, rm),
            _ => {}
        }
    }

    fn dp2(&mut self, w: u32, sf: bool, rd: u32, rn: u32, rm: u32) {
        if bits(w, 29, 1) == 1 {
            return;
        }
        let width = if sf { 64 } else { 32 };
        let (a, b) = (self.r(rn, sf), self.r(rm, sf));
        let v = match bits(w, 10, 6) {
            2 => a.checked_div(b),
            3 => {
                let (sa, sb) = if sf { (a as i64, b as i64) } else { (a as u32 as i32 as i64, b as u32 as i32 as i64) };
                sa.checked_div(sb).map(|v| v as u64)
            }
            8 => Some(a.checked_shl((b % width as u64) as u32).unwrap_or(0)),
            9 => Some(a.checked_shr((b % width as u64) as u32).unwrap_or(0)),
            10 => Some(((a as i64) >> (b % width as u64)) as u64),
            11 => {
                let n = (b % width as u64) as u32;
                Some(if n == 0 { a } else { ((a >> n) | (a << (width - n))) & mask(width) })
            }
            _ => None,
        };
        if let Some(v) = v {
            self.set(rd, sf, v);
        }
    }

    fn dp1(&mut self, w: u32, sf: bool, rd: u32, rn: u32) {
        if bits(w, 16, 5) != 0 || bits(w, 29, 1) == 1 {
            return;
        }
        let width: u32 = if sf { 64 } else { 32 };
        let a = self.r(rn, sf);
        let v = match bits(w, 10, 6) {
            0 => {
                if sf {
                    a.reverse_bits()
                } else {
                    u64::from((a as u32).reverse_bits())
                }
            }
            4 => {
                if a == 0 {
                    u64::from(width)
                } else if sf {
                    u64::from(a.leading_zeros())
                } else {
                    u64::from((a as u32).leading_zeros())
                }
            }
            _ => return,
        };
        self.set(rd, sf, v);
    }

    fn dp3(&mut self, w: u32, sf: bool, rd: u32, rn: u32, rm: u32) {
        let ra = bits(w, 10, 5);
        let o0 = bits(w, 15, 1);
        let v = match bits(w, 21, 3) {
            0 => {
                let p = self.r(rn, sf).wrapping_mul(self.r(rm, sf));
                let c = self.r(ra, sf);
                if o0 == 0 { c.wrapping_add(p) } else { c.wrapping_sub(p) }
            }
            1 | 5 => {
                let (a, b) = (self.r(rn, false), self.r(rm, false));
                let p = if bits(w, 21, 3) == 1 { sext(a, 32).wrapping_mul(sext(b, 32)) } else { a.wrapping_mul(b) };
                let c = self.r(ra, true);
                if o0 == 0 { c.wrapping_add(p) } else { c.wrapping_sub(p) }
            }
            _ => return,
        };
        self.set(rd, sf, v);
    }

    /// Loads and stores (general registers only; SIMD transfers move no
    /// value we track).
    fn ldst(&mut self, pc: u64, w: u32) {
        let rt = bits(w, 0, 5);
        let rn = bits(w, 5, 5);
        let v = bits(w, 26, 1) == 1;
        // Load register (literal)
        if w & 0x3b00_0000 == 0x1800_0000 {
            if v {
                return;
            }
            // The expression names the literal by the low 32 bits of its
            // address (`ldr x16, <literal>` reads as `0x5959c0,[8]` for a
            // literal at 0x1005959c0 in the golden `esil`).
            let a = pc.wrapping_add(sext(u64::from(bits(w, 5, 19)), 19) << 2) & 0xffff_ffff;
            match bits(w, 30, 2) {
                0 => {
                    let x = self.read(a, 4);
                    self.set(rt, false, x);
                }
                1 => {
                    let x = self.read(a, 8);
                    self.set(rt, true, x);
                }
                2 => {
                    let x = sext(self.read(a, 4), 32);
                    self.set(rt, true, x);
                }
                _ => {}
            }
            return;
        }
        // Load/store pair
        if w & 0x3a00_0000 == 0x2800_0000 {
            if v {
                return;
            }
            let opc = bits(w, 30, 2);
            let load = bits(w, 22, 1) == 1;
            let idx = bits(w, 23, 2);
            if opc == 1 || opc == 3 {
                return;
            }
            let (n, sf) = if opc == 2 { (8u32, true) } else { (4u32, false) };
            let imm = sext(u64::from(bits(w, 15, 7)), 7).wrapping_mul(u64::from(n));
            let rt2 = bits(w, 10, 5);
            let base = self.x[rn as usize];
            let a = match idx {
                1 => base,
                _ => base.wrapping_add(imm),
            };
            if idx == 3 {
                self.setsp(rn, true, a);
            }
            if load {
                let x1 = self.read(a, n);
                let x2 = self.read(a.wrapping_add(u64::from(n)), n);
                self.set(rt, sf, x1);
                self.set(rt2, sf, x2);
            } else {
                self.write(a);
                self.write(a.wrapping_add(u64::from(n)));
            }
            if idx == 1 {
                self.setsp(rn, true, base.wrapping_add(imm));
            }
            return;
        }
        // Load/store exclusive and acquire/release
        if w & 0x3f00_0000 == 0x0800_0000 {
            let size = bits(w, 30, 2);
            let l = bits(w, 22, 1) == 1;
            let o2 = bits(w, 23, 1);
            let o1 = bits(w, 21, 1);
            if o1 == 1 {
                return;
            }
            let n = 1u32 << size;
            let sf = size == 3;
            let a = self.x[rn as usize];
            if l {
                // ldxr / ldaxr / ldar (and the narrow forms)
                let x = self.read(a, n);
                self.set(rt, sf, x);
            } else if o2 == 0 && bits(w, 15, 1) == 0 && size >= 2 {
                // stxr: the status register is cleared (the expression
                // stores the value at its own address)
                let rs = bits(w, 16, 5);
                self.set(rs, false, 0);
                let x = self.r(rt, sf);
                self.write(x);
            }
            return;
        }
        // Load/store register (immediate, unscaled, pre/post-indexed,
        // register offset)
        if w & 0x3a00_0000 != 0x3800_0000 || v {
            return;
        }
        let size = bits(w, 30, 2);
        let opc = bits(w, 22, 2);
        if size == 3 && opc >= 2 {
            return; // prfm
        }
        let n = 1u32 << size;
        let base = self.x[rn as usize];
        let (a, wb) = if bits(w, 24, 1) == 1 {
            (base.wrapping_add(u64::from(bits(w, 10, 12)) << size), None)
        } else if bits(w, 21, 1) == 0 {
            let imm9 = sext(u64::from(bits(w, 12, 9)), 9);
            match bits(w, 10, 2) {
                0 => (base.wrapping_add(imm9), None),
                1 => {
                    let a = base.wrapping_add(imm9);
                    (a, Some(a.wrapping_add(imm9)))
                }
                3 => {
                    let a = base.wrapping_add(imm9);
                    (a, Some(a))
                }
                _ => return, // unprivileged forms
            }
        } else if bits(w, 10, 2) == 2 {
            let rm = bits(w, 16, 5);
            let opt = bits(w, 13, 3);
            let s = bits(w, 12, 1);
            let idx = match opt {
                6 => sext(self.r(rm, false), 32),
                3 | 7 => self.r(rm, true),
                _ => self.r(rm, false),
            };
            (base.wrapping_add(if s == 1 { idx << size } else { idx }), None)
        } else {
            return; // atomics
        };
        if let Some(b) = wb {
            self.setsp(rn, true, b);
        }
        match opc {
            0 => self.write(a),
            1 => {
                let x = self.read(a, n);
                self.set(rt, size == 3, x);
            }
            2 => {
                let x = sext(self.read(a, n), 8 * n);
                self.set(rt, true, x);
            }
            _ => {
                let x = sext(self.read(a, n), 8 * n);
                self.set(rt, false, x);
            }
        }
    }

    /// Whether the conditional branch `w` (`b.cond`, `cbz`/`cbnz`,
    /// `tbz`/`tbnz`) is taken in the current state; `None` for any other
    /// instruction.
    fn taken(&self, w: u32) -> Option<bool> {
        if w & 0xff00_0010 == 0x5400_0000 {
            return Some(self.cond(bits(w, 0, 4)));
        }
        if w & 0x7e00_0000 == 0x3400_0000 {
            let sf = w >> 31 == 1;
            let z = self.r(bits(w, 0, 5), sf) == 0;
            return Some(z == (bits(w, 24, 1) == 0));
        }
        if w & 0x7e00_0000 == 0x3600_0000 {
            let b = (bits(w, 31, 1) << 5) | bits(w, 19, 5);
            let set = (self.r(bits(w, 0, 5), true) >> b) & 1 == 1;
            return Some(set == (bits(w, 24, 1) == 1));
        }
        None
    }

    /// Emulates the blocks along the paths a depth-first walk from the
    /// entry takes: a conditional branch goes to its target first and its
    /// fall-through later, from the state the branch saw; a block already
    /// run ends the path, as do a return, an indirect jump and leaving the
    /// function. Blocks no path reaches then run the same way in address
    /// order, from the state the last path left (black-box, IO-cache
    /// patched probes of `aaef`). Reports every `br` and its target as
    /// `(pc, target)`.
    pub(super) fn run_flow(&mut self, blocks: &[Block], out: &mut Vec<(u64, u64)>) {
        let mut order: Vec<&Block> = blocks.iter().collect();
        order.sort_by_key(|b| b.start);
        let find = |a: u64| order.binary_search_by_key(&a, |x| x.start).ok();
        let mut done = vec![false; order.len()];
        type State = ([u64; 32], bool, bool, bool, bool);
        let mut stack: Vec<(usize, State)> = Vec::new();
        let mut next_unrun = 0usize;
        let entry = find(self.entry).unwrap_or(0);
        // First a straight run over every word from the lowest block up to
        // the entry, through code no block owns (black-box, `afb+` probes
        // of `aaef`: an `adr` there sets what a `br` after the entry
        // uses). No distance limit was seen; `SWEEP_MAX` bounds the work.
        if let Some(lo) = order.first().map(|b| b.start).filter(|&lo| self.sweep && lo < self.entry && self.entry - lo < SWEEP_MAX) {
            self.straight(lo & !3, self.entry, out);
        }
        let mut first = Some(entry);
        loop {
            let mut cur = if let Some(e) = first.take() {
                e
            } else if let Some((j, st)) = stack.pop() {
                (self.x, self.zf, self.nf, self.cf, self.vf) = st;
                j
            } else {
                while next_unrun < order.len() && done[next_unrun] {
                    next_unrun += 1;
                }
                if next_unrun == order.len() {
                    break;
                }
                self.reset();
                next_unrun
            };
            while !done[cur] {
                done[cur] = true;
                let b = order[cur];
                let mut pc = b.start;
                let mut last = 0u32;
                let mut went = None;
                let plain = if b.end > b.start && (b.end - b.start) % 4 == 0 { self.code.plain(b.start, b.end) } else { None };
                while pc < b.end {
                    let w = match plain {
                        Some(p) => {
                            let i = (pc - b.start) as usize;
                            u32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]])
                        }
                        None => self.code.word(pc),
                    };
                    last = w;
                    if let Some(t) = self.step(pc, w) {
                        out.push((pc, t));
                        went = Some(t);
                    }
                    // A block ending at the top of the address space ends
                    // there (no wrap to address 0).
                    match pc.checked_add(4) {
                        Some(p) => pc = p,
                        None => break,
                    }
                }
                // A `br` with switch cases goes on to the block after it,
                // in the same state (libSkiaSharp 0x36f94 -> 0x36f98 in the
                // marker probe).
                let next = if went.is_some() && b.cases > 0 {
                    b.end
                } else if self.taken(last).is_some() {
                    if let Some(f) = find(b.fail) {
                        stack.push((f, (self.x, self.zf, self.nf, self.cf, self.vf)));
                    }
                    b.jump
                } else if b.fail != super::fcn_cfg::NONE {
                    b.fail
                } else {
                    b.jump
                };
                match find(next) {
                    Some(j) => cur = j,
                    None => break,
                }
            }
        }
    }

    /// Steps every word of `[lo, hi)` in turn (`lo` aligned), reporting
    /// each `br` and its target.
    fn straight(&mut self, lo: u64, hi: u64, out: &mut Vec<(u64, u64)>) {
        if hi <= lo {
            return;
        }
        let end = lo.saturating_add((hi - lo).saturating_add(3) & !3);
        if let Some(bytes) = self.code.plain(lo, end) {
            for (i, w) in bytes.chunks_exact(4).enumerate() {
                let pc = lo + 4 * i as u64;
                if let Some(t) = self.step(pc, u32::from_le_bytes([w[0], w[1], w[2], w[3]])) {
                    out.push((pc, t));
                }
            }
            return;
        }
        let mut pc = lo;
        while pc < hi {
            if let Some(t) = self.step(pc, self.code.word(pc)) {
                out.push((pc, t));
            }
            match pc.checked_add(4) {
                Some(p) => pc = p,
                None => break,
            }
        }
    }

    /// Steps `words` (`(pc, word)`, as [`needed_words`] gives them) in
    /// turn, reporting each `br` and its target.
    pub(super) fn steps(&mut self, words: &[(u64, u32)], out: &mut Vec<(u64, u64)>) {
        for &(pc, w) in words {
            if let Some(t) = self.step(pc, w) {
                out.push((pc, t));
            }
        }
    }

    /// Emulates the blocks as [`Emu::run_flow`] does.
    pub(super) fn run(&mut self, blocks: &[Block], out: &mut Vec<(u64, u64)>) {
        self.run_flow(blocks, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::macho::{Header, LoadCommands, Segment};

    /// A one-segment executable image at `base` holding `data`.
    fn image(base: u64, data: &[u8]) -> LoadCommands {
        let seg = Segment {
            name: "__TEXT".into(),
            vmaddr: base,
            vmsize: data.len() as u64,
            fileoff: 0,
            filesize: data.len() as u64,
            maxprot: 5,
            initprot: 5,
            first_section: 0,
            nsects: 0,
        };
        LoadCommands {
            header: Header { cputype: 0, cpusubtype: 0, filetype: 2, ncmds: 0, sizeofcmds: 0, flags: 0 },
            segments: vec![seg],
            sections: vec![],
            dylibs: vec![],
            rpaths: vec![],
            encryption: vec![],
            uuid: None,
            function_starts: None,
            symtab: None,
            dysymtab: None,
            chained_fixups: None,
            exports_trie: None,
            dyld_info: None,
            code_signature: None,
            entry_offset: None,
            build_version: None,
            raw: vec![],
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    const BASE: u64 = 0x10000;

    fn random_image(r: &mut Rng, words: usize) -> Vec<u8> {
        (0..words).flat_map(|_| (r.next() as u32).to_le_bytes()).collect()
    }

    /// A random state: registers often near the image, so loads read it.
    fn randomise(e: &mut Emu, r: &mut Rng, len: u64) {
        for i in 0..32 {
            let v = r.next();
            e.x[i] = match v % 4 {
                0 => BASE + (v >> 8) % len,
                1 => (v >> 8) % 64,
                _ => v,
            };
        }
        let f = r.next();
        (e.zf, e.nf, e.cf, e.vf) = (f & 1 != 0, f & 2 != 0, f & 4 != 0, f & 8 != 0);
    }

    fn flags(e: &Emu) -> [bool; 4] {
        [e.zf, e.nf, e.cf, e.vf]
    }

    /// `effects` against `step`: nothing outside `may` changes, and with
    /// the same `uses` (everything else different) a known word leaves
    /// everything in `may` the same.
    #[test]
    fn effects_follow_step() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        let data = random_image(&mut r, 4096);
        let len = data.len() as u64;
        let lc = image(BASE, &data);
        let code = Code::new(&data, &lc);
        let (mut a, mut b) = (Emu::new(&code), Emu::new(&code));
        for _ in 0..2_000_000 {
            let w = r.next() as u32;
            let pc = (BASE + r.next() % len) & !3;
            let e = effects(w);
            assert_eq!(e.may & !may_write(w), 0, "{w:#010x}");
            randomise(&mut a, &mut r, len);
            randomise(&mut b, &mut r, len);
            for i in 0..32 {
                if e.uses >> i & 1 == 1 {
                    b.x[i] = a.x[i];
                }
            }
            if e.uses & FLAGS != 0 {
                (b.zf, b.nf, b.cf, b.vf) = (a.zf, a.nf, a.cf, a.vf);
            }
            let (x0, f0) = (a.x, flags(&a));
            a.step(pc, w);
            b.step(pc, w);
            for (i, &old) in x0.iter().enumerate() {
                if e.may >> i & 1 == 0 {
                    assert_eq!(a.x[i], old, "{w:#010x} writes x{i}");
                } else if e.known {
                    assert_eq!(a.x[i], b.x[i], "{w:#010x} x{i} from more than {:#x}", e.uses);
                }
            }
            if e.may & FLAGS == 0 {
                assert_eq!(flags(&a), f0, "{w:#010x} writes the flags");
            } else if e.known {
                assert_eq!(flags(&a), flags(&b), "{w:#010x} flags from more than {:#x}", e.uses);
            }
        }
    }

    /// Stepping only `needed_words` gives every `br` the target stepping
    /// every word gives, and (counting everything after) the same state.
    #[test]
    fn needed_words_keep_targets() {
        let mut r = Rng(0x2545_f491_4f6c_dd1d);
        for round in 0..200 {
            // Mostly the word classes `step` models, with `br`s through
            // random registers.
            let n = 2048usize;
            let mut words: Vec<u32> = (0..n)
                .map(|_| {
                    let v = r.next();
                    if v % 16 == 0 { 0xd61f_0000 | (((v >> 8) as u32 & 31) << 5) } else { (v >> 16) as u32 }
                })
                .collect();
            words[n - 1] = 0xd61f_0000 | (3 << 5);
            let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let lc = image(BASE, &data);
            let code = Code::new(&data, &lc);
            let hi = BASE + 4 * (n as u64 - 1);
            let lo = BASE + 4 * (r.next() % 64);
            for more in [false, true] {
                let mut full = Emu::new(&code);
                let mut want = Vec::new();
                full.reset();
                full.straight(lo, hi + 4, &mut want);
                let mut part = Emu::new(&code);
                let mut got = Vec::new();
                part.reset();
                part.steps(&needed_words(&code, lo, hi, more), &mut got);
                assert_eq!(got, want, "round {round}");
                if more {
                    assert_eq!((part.x, flags(&part)), (full.x, flags(&full)), "round {round}");
                }
            }
        }
    }

    /// Every SBFM/BFM/UBFM field combination steps without arithmetic
    /// overflow, and an unallocated one changes nothing.
    #[test]
    fn bitfield_every_field() {
        let mut r = Rng(0x6a09_e667_f3bc_c909);
        let data = random_image(&mut r, 64);
        let lc = image(BASE, &data);
        let code = Code::new(&data, &lc);
        let mut e = Emu::new(&code);
        for f in 0u32..1 << 16 {
            // sf, opc, N, immr, imms; rd 1, rn 2.
            let w = (f >> 15) << 31 | (f >> 13 & 3) << 29 | 0b100110 << 23 | (f >> 12 & 1) << 22 | (f >> 6 & 63) << 16 | (f & 63) << 10 | 2 << 5 | 1;
            randomise(&mut e, &mut r, data.len() as u64);
            let x0 = e.x;
            e.step(BASE, w);
            if !bitfield_ok(w) {
                assert_eq!(e.x, x0, "{w:#010x}");
                assert_eq!(effects(w).may, 0, "{w:#010x}");
            }
        }
        // A W-register BFM with immr past the register (the field would
        // start below bit 0) is unallocated.
        assert!(!bitfield_ok(0x3300_0000 | (40 << 16) | (3 << 10)));
        assert!(bitfield_ok(0x3300_0000 | (28 << 16) | (3 << 10)));
    }
}
