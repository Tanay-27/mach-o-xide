//! Per-function block analysis on arm64, as Rizin 0.9.0's `aaa` reports it
//! (`aflj` / `afij` sizes, blocks, edges and naming outcome).
//!
//! Written from the clean-room specification `fcn_cfg.md`. Instruction
//! encodings come from the Arm A64 ISA documentation; the walk, its limits
//! and its quirks reproduce observed output. Functions are analysed
//! independently of each other (every entry is known up front), so callers
//! may run [`analyse`] on many threads.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicI64, Ordering};

use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::InstDecoder;

use crate::macho::LoadCommands;

/// "No edge" in [`Block::jump`] / [`Block::fail`].
pub(super) const NONE: u64 = u64::MAX;

/// Read where nothing is mapped (and Rizin's invalid-memory marker).
const INVALID: u32 = 0xffff_ffff;
/// `analysis.fcn_max_size` in instructions.
const MAX_INSNS: u32 = 262_144;
/// `analysis.bb.maxsize`.
const BB_MAX: u64 = 64_512;
/// `analysis.jmp.tblmax`.
const TBL_MAX: u64 = 512;
/// Budget units a walker takes from the shared counter at once.
const CHUNK: i64 = 4096;

/// One basic block: `[start, end)`, its edges and its switch cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Block {
    pub start: u64,
    pub end: u64,
    pub jump: u64,
    pub fail: u64,
    pub cases: u32,
}

impl Block {
    pub(super) fn new(start: u64) -> Block {
        Block { start, end: start, jump: NONE, fail: NONE, cases: 0 }
    }
}

/// A function's blocks, sorted by start, disjoint.
#[derive(Debug, Clone, Default)]
pub(super) struct Cfg {
    pub blocks: Vec<Block>,
}

/// How analysis ended, which decides the function's name (see the caller).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Naming {
    First,
    FromFlag,
    End,
    /// A `case.<jump>.<n>` function (named by the caller; never returned
    /// by [`analyse`]).
    Case,
}

/// Hashing for code addresses (sets that are only probed, never iterated).
#[derive(Default, Clone, Copy)]
pub(super) struct AddrHash;

impl std::hash::BuildHasher for AddrHash {
    type Hasher = AddrHasher;
    fn build_hasher(&self) -> AddrHasher {
        AddrHasher(0)
    }
}

pub(super) struct AddrHasher(u64);

impl std::hash::Hasher for AddrHasher {
    fn finish(&self) -> u64 {
        // The table indexes by the low bits: bring the well-mixed high
        // bits down (addresses are multiples of 4).
        self.0.rotate_left(26)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

/// The result of [`analyse`].
#[derive(Debug, Clone)]
pub(super) struct Analysed {
    pub cfg: Cfg,
    /// The function's address after NOP skipping.
    pub addr: u64,
    pub naming: Naming,
    /// The switch tables the walk resolved: the indirect jump's address
    /// and the case targets in table order (duplicates included), in the
    /// order the walk met them.
    pub switches: Vec<(u64, Vec<u64>)>,
}

#[derive(Debug, Clone, Copy)]
struct Map {
    start: u64,
    end: u64,
    backed: u64,
    off: u64,
    exec: bool,
}

/// The binary's memory as the analysis reads it.
pub(super) struct Code<'a> {
    data: &'a [u8],
    maps: Vec<Map>,
    /// Encrypted file ranges `[from, to)`.
    crypt: Vec<(u64, u64)>,
    /// Sections `(addr, end, name contains "_stubs")`, load order.
    sections: Vec<(u64, u64, bool)>,
    /// Patched pointer slots.
    slots: super::classes::Slots,
    /// `[start, end)` of the import slots past the image the patched
    /// pointers point at; Rizin maps them (`reloc-targets`) as zeros.
    targets: (u64, u64),
    /// `(start, backed, off)` of a map [`Code::word`] reads directly.
    fast: (u64, u64, u64),
}

impl<'a> Code<'a> {
    pub(super) fn new(data: &'a [u8], lc: &LoadCommands) -> Code<'a> {
        let len = data.len() as u64;
        let mut maps: Vec<Map> = lc
            .segments
            .iter()
            .filter(|g| g.vmsize > 0 && g.initprot != 0)
            .filter_map(|g| {
                let end = g.vmaddr.checked_add(g.vmsize)?;
                let backed = g.filesize.min(g.vmsize).min(len.saturating_sub(g.fileoff));
                Some(Map { start: g.vmaddr, end, backed, off: g.fileoff, exec: g.initprot & 4 != 0 })
            })
            .collect();
        maps.sort_by_key(|m| m.start);
        let crypt: Vec<(u64, u64)> = lc
            .encryption
            .iter()
            .filter(|e| e.cryptid != 0)
            .map(|e| (u64::from(e.cryptoff), u64::from(e.cryptoff) + u64::from(e.cryptsize)))
            .collect();
        let sections =
            lc.sections.iter().map(|s| (s.addr, s.addr.saturating_add(s.size), s.sectname.contains("_stubs"))).collect();
        // The largest executable map, when it overlaps no other and nothing
        // is encrypted: its words are read without a lookup.
        let fast = maps
            .iter()
            .enumerate()
            .filter(|&(i, m)| {
                m.exec && maps.iter().enumerate().all(|(j, o)| j == i || o.end <= m.start || o.start >= m.end)
            })
            .max_by_key(|(_, m)| m.backed)
            .filter(|_| crypt.is_empty())
            .map_or((0, 0, 0), |(_, m)| (m.start, m.backed, m.off));
        Code { data, maps, crypt, sections, slots: super::classes::Slots::default(), targets: (0, 0), fast }
    }

    fn map(&self, a: u64) -> Option<(usize, &Map)> {
        let i = self.maps.partition_point(|m| m.start <= a);
        let m = self.maps.get(i.checked_sub(1)?)?;
        (a < m.end).then_some((i - 1, m))
    }

    pub(super) fn mapped(&self, a: u64) -> bool {
        self.map(a).is_some()
    }

    pub(super) fn exec(&self, a: u64) -> bool {
        self.map(a).is_some_and(|(_, m)| m.exec)
    }

    fn encrypted(&self, off: u64) -> bool {
        self.crypt.iter().any(|&(f, t)| f <= off && off < t)
    }

    /// The little-endian word at `a`: 0 in a segment's zero-fill part,
    /// `0xFFFF_FFFF` where nothing (readable) is.
    pub(super) fn word(&self, a: u64) -> u32 {
        let (start, backed, off) = self.fast;
        let d = a.wrapping_sub(start);
        if d < backed && backed - d >= 4 {
            // `off + backed` is inside the file (see `Map::backed`).
            if let Some(b) = usize::try_from(off + d).ok().and_then(|o| self.data.get(o..o + 4)) {
                return u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        let Some((_, m)) = self.map(a) else { return INVALID };
        let d = a - m.start;
        if d >= m.backed {
            return 0;
        }
        if m.backed < d.saturating_add(4) {
            return INVALID;
        }
        let Some(o) = m.off.checked_add(d) else { return INVALID };
        let Some(b) = usize::try_from(o).ok().and_then(|o| self.data.get(o..o.checked_add(4)?)) else {
            return INVALID;
        };
        if !self.crypt.is_empty() && (self.encrypted(o) || self.encrypted(o + 3)) {
            return INVALID;
        }
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    /// The byte at `a`: 0 in a segment's zero-fill part, `None` where
    /// nothing (readable) is.
    /// Reads the patched pointer slots the emulation reads through.
    pub(super) fn load_slots(&mut self, lc: &LoadCommands) {
        let top = self.maps.iter().map(|m| m.end).max().unwrap_or(0);
        let slots = super::classes::Slots::new(self.data, lc, top);
        // One 8-byte slot per import from just past the image; a value
        // further out is an unpatched pointer, not an import slot.
        let past = slots.past();
        let limit = top.saturating_add(8 * (past.len() as u64 + 1));
        let (lo, hi) = past.iter().filter(|&&v| v <= limit).fold((u64::MAX, 0), |(l, h), &v| (l.min(v), h.max(v)));
        self.targets = if lo <= hi { (lo, hi.saturating_add(8)) } else { (0, 0) };
        self.slots = slots;
    }

    /// A byte as the emulation reads it: [`Code::byte`], except that a
    /// segment's zero-fill tail reads the file's bytes past its `filesize`
    /// where the file has them, and patched pointer slots read their value.
    pub(super) fn byte_file(&self, a: u64) -> Option<u8> {
        let Some((_, m)) = self.map(a) else {
            // Black-box: `px` over the `reloc-targets` map reads zeros.
            return (self.targets.0 <= a && a < self.targets.1).then_some(0);
        };
        let d = a - m.start;
        let o = m.off.checked_add(d)?;
        if !self.slots.is_empty() {
            if let Some((off, val, _)) = self.slots.get(self.data, o) {
                return Some((val >> (8 * (o - off))) as u8);
            }
        }
        if d < m.backed {
            return self.byte(a);
        }
        let Some(&b) = usize::try_from(o).ok().and_then(|o| self.data.get(o)) else { return Some(0) };
        if !self.crypt.is_empty() && self.encrypted(o) {
            return None;
        }
        Some(b)
    }

    /// `n` (at most 8) bytes at `a` as [`Code::byte_file`] reads them,
    /// little-endian, `fill` for a byte it has none for.
    pub(super) fn read_file(&self, a: u64, n: u32, fill: u8) -> u64 {
        // Fast path: inside one map's file-backed part, no patched slot
        // near, nothing encrypted.
        if let Some((_, m)) = self.map(a) {
            let d = a - m.start;
            let k = u64::from(n);
            if d.checked_add(k).is_some_and(|e| e <= m.backed) && self.crypt.is_empty() {
                if let Some(o) = m.off.checked_add(d) {
                    let near = !self.slots.is_empty() && self.slots.any_start(o.saturating_sub(7), o + k);
                    let bytes = usize::try_from(o).ok().and_then(|o| self.data.get(o..o.checked_add(n as usize)?));
                    if let (false, Some(b)) = (near, bytes) {
                        let mut v = 0u64;
                        for (i, &x) in b.iter().enumerate() {
                            v |= u64::from(x) << (8 * i);
                        }
                        return v;
                    }
                }
            }
        }
        // Nothing mapped at any of the bytes (as for the emulated stack).
        let e = a.wrapping_add(u64::from(n));
        if e > a {
            let i = self.maps.partition_point(|m| m.start < e);
            if (i == 0 || self.maps[i - 1].end <= a) && (e <= self.targets.0 || self.targets.1 <= a) {
                return u64::from_le_bytes([fill; 8]) & (u64::MAX >> (64 - 8 * n.clamp(1, 8)));
            }
        }
        let mut v = 0u64;
        for i in 0..n {
            let b = self.byte_file(a.wrapping_add(u64::from(i))).unwrap_or(fill);
            v |= u64::from(b) << (8 * i);
        }
        v
    }

    /// The bytes of `[a, e)` when they are all plain file bytes for
    /// [`Code::word`] (inside one map's file-backed part, nothing
    /// encrypted).
    pub(super) fn plain(&self, a: u64, e: u64) -> Option<&'a [u8]> {
        let (_, m) = self.map(a)?;
        let d = a - m.start;
        if e < a || d.checked_add(e - a)? > m.backed || !self.crypt.is_empty() {
            return None;
        }
        let o = usize::try_from(m.off.checked_add(d)?).ok()?;
        self.data.get(o..o.checked_add(usize::try_from(e - a).ok()?)?)
    }

    pub(super) fn byte(&self, a: u64) -> Option<u8> {
        let (_, m) = self.map(a)?;
        let d = a - m.start;
        if d >= m.backed {
            return Some(0);
        }
        let o = m.off.checked_add(d)?;
        let b = *self.data.get(usize::try_from(o).ok()?)?;
        if !self.crypt.is_empty() && self.encrypted(o) {
            return None;
        }
        Some(b)
    }

    fn in_stubs(&self, a: u64) -> bool {
        self.sections.iter().find(|s| s.0 <= a && a < s.1).is_some_and(|s| s.2)
    }
}

/// `addr` carries an import flag at analysis times `from ≤ t < to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Import {
    pub addr: u64,
    pub from: u32,
    pub to: u32,
}

type Pred<'a> = Option<&'a (dyn Fn(u64) -> bool + Sync)>;

/// What one analysis sees of the binary and the other functions.
#[derive(Clone)]
pub(super) struct Ctx<'a> {
    pub code: &'a Code<'a>,
    /// Every function entry, sorted.
    pub entries: &'a [u64],
    /// Sorted.
    pub imports: &'a [Import],
    /// `(entry, time)` sorted by entry.
    pub order: &'a [(u64, u32)],
    /// Another function has a block starting here.
    pub block_at: Pred<'a>,
    /// The address is inside another function's block.
    pub covered: Pred<'a>,
    pub budget: &'a AtomicI64,
    pub decoder: InstDecoder,
}

impl Ctx<'_> {
    fn block_at(&self, a: u64) -> bool {
        self.block_at.is_some_and(|f| f(a))
    }

    fn covered(&self, a: u64) -> bool {
        self.covered.is_some_and(|f| f(a))
    }

    fn is_entry(&self, a: u64) -> bool {
        self.entries.binary_search(&a).is_ok()
    }

    fn import_at(&self, a: u64, t: u32) -> bool {
        let i = self.imports.partition_point(|x| x.addr < a);
        self.imports[i..].iter().take_while(|x| x.addr == a).any(|x| x.from <= t && t < x.to)
    }
}

/// The coarse instruction classes the walk needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Call(u64),
    Jmp(u64),
    CJmp(u64),
    RJmp,
    RCall,
    Ret,
    Trap,
    Ill,
    Nop,
    Lea(u64),
    Cmp(Option<u64>),
    Other,
    Invalid,
}

impl Class {
    fn skippable(self) -> bool {
        matches!(self, Class::Nop | Class::Trap | Class::Ill)
    }
}

/// Whether the instruction `w` at `pc` ends a block walk (any control
/// transfer other than a call, or no instruction).
pub(super) fn ends_walk(w: u32, pc: u64, decoder: &InstDecoder) -> bool {
    w == INVALID
        || matches!(
            classify(w, pc, decoder),
            Class::Ill | Class::Trap | Class::Ret | Class::Invalid | Class::RJmp | Class::Jmp(_) | Class::CJmp(_)
        )
}

/// Sign-extends the low `bits` bits of `v`.
fn sext(v: u32, bits: u32) -> i64 {
    (i64::from(v) << (64 - bits)) >> (64 - bits)
}

fn target(pc: u64, imm: u32, bits: u32) -> u64 {
    pc.wrapping_add((sext(imm, bits) as u64).wrapping_mul(4))
}

/// Hint-space pointer-authentication instructions.
const PAC_HINTS: [u32; 13] = [
    0xD503_211F, 0xD503_215F, 0xD503_219F, 0xD503_21DF, 0xD503_231F, 0xD503_233F, 0xD503_235F, 0xD503_237F,
    0xD503_239F, 0xD503_23BF, 0xD503_23DF, 0xD503_23FF, 0xD503_20FF,
];

/// Encodings capstone 6 decodes and yaxpeax-arm 0.5 does not.
const CAPSTONE_ONLY: [(u32, u32); 12] = [
    (0xBFE0_FC00, 0x0E80_9C00),
    (0xBFC0_F400, 0x0F80_F000),
    (0xBFC0_F400, 0x0F00_F000),
    (0xDFE0_F400, 0x4E80_A400),
    (0xBFE0_FC00, 0x2E40_FC00),
    (0xBFC0_F400, 0x0F40_F000),
    (0xFFE0_FC00, 0x6E40_EC00),
    (0xBFE0_FC00, 0x2EC0_FC00),
    (0xBFC0_F400, 0x0FC0_F000),
    (0xBFFF_FC00, 0x0EA1_6800),
    (0xFFFF_FC00, 0x1E63_4000),
    (0x3F20_0C00, 0x1D00_0800),
];

fn capstone_only(w: u32) -> bool {
    if (w >> 25) & 0xf == 0b0010 {
        return true;
    }
    CAPSTONE_ONLY.iter().enumerate().any(|(i, &(mask, value))| {
        if w & mask != value {
            return false;
        }
        match i {
            // LDAPUR/STLUR SIMD&FP: 128-bit opc with a non-zero size.
            11 => !(w & (1 << 23) != 0 && w >> 30 != 0),
            // SMMLA/UMMLA/USMMLA: U and B both set.
            3 => !(w & (1 << 29) != 0 && w & (1 << 11) != 0),
            _ => true,
        }
    })
}

pub(super) fn valid(w: u32, decoder: &InstDecoder) -> bool {
    // Decoding is most of the analysis's time and the same words recur:
    // the last answers per thread, by word. (Every analysis decodes with
    // the default decoder, so the word alone decides.)
    const EMPTY: u64 = u64::MAX;
    thread_local! {
        static SEEN: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let slot = (w.wrapping_mul(0x9e37_79b1) >> (32 - VALID_BITS)) as usize;
    let hit = SEEN.with_borrow(|t| t.get(slot).copied().filter(|&e| e != EMPTY && (e >> 1) as u32 == w));
    if let Some(e) = hit {
        return e & 1 == 1;
    }
    let bytes = w.to_le_bytes();
    let mut r = U8Reader::new(&bytes);
    let ok = decoder.decode(&mut r).is_ok() || capstone_only(w);
    SEEN.with_borrow_mut(|t| {
        if t.is_empty() {
            t.resize(1 << VALID_BITS, EMPTY);
        }
        t[slot] = (u64::from(w) << 1) | u64::from(ok);
    });
    ok
}

/// Words [`valid`] remembers per thread: `1 << VALID_BITS`.
const VALID_BITS: u32 = 12;

fn branch_reg(w: u32) -> Class {
    let opc = (w >> 21) & 0xf;
    let op2 = (w >> 16) & 0x1f;
    let op3 = (w >> 10) & 0x3f;
    let rn = (w >> 5) & 0x1f;
    let op4 = w & 0x1f;
    if op2 != 31 {
        return Class::Invalid;
    }
    let plain = op3 == 0 && op4 == 0;
    let pacz = (op3 == 2 || op3 == 3) && op4 == 31;
    let pac = op3 == 2 || op3 == 3;
    match opc {
        0 if plain || pacz => Class::RJmp,
        1 if plain || pacz => Class::RCall,
        2 if plain || (pacz && rn == 31) => Class::Ret,
        4 if (plain || pacz) && rn == 31 => Class::Ret,
        8 if pac => Class::RJmp,
        9 if pac => Class::RCall,
        _ => Class::Invalid,
    }
}

fn classify(w: u32, pc: u64, decoder: &InstDecoder) -> Class {
    if w & 0x7C00_0000 == 0x1400_0000 {
        let t = target(pc, w & 0x03ff_ffff, 26);
        return if w >> 31 != 0 { Class::Call(t) } else { Class::Jmp(t) };
    }
    if w & 0xFF00_0010 == 0x5400_0000 {
        let t = target(pc, (w >> 5) & 0x7_ffff, 19);
        return match w & 0xf {
            0xe => Class::Jmp(t),
            0xf => Class::Nop,
            _ => Class::CJmp(t),
        };
    }
    if w & 0x7E00_0000 == 0x3400_0000 {
        return Class::CJmp(target(pc, (w >> 5) & 0x7_ffff, 19));
    }
    if w & 0x7E00_0000 == 0x3600_0000 {
        return Class::CJmp(target(pc, (w >> 5) & 0x3fff, 14));
    }
    if w & 0xFE00_0000 == 0xD600_0000 {
        return branch_reg(w);
    }
    if matches!(w & 0xFFE0_001F, 0xD420_0000 | 0xD440_0000) {
        return Class::Trap;
    }
    if w & 0xFFFF_0000 == 0 {
        return Class::Ill;
    }
    if w == 0xD503_201F {
        return Class::Nop;
    }
    if w & 0x1F00_0000 == 0x1000_0000 {
        let imm = ((w >> 5) & 0x7_ffff) << 2 | ((w >> 29) & 3);
        let imm = sext(imm, 21);
        return Class::Lea(if w >> 31 == 0 {
            pc.wrapping_add(imm as u64)
        } else {
            (pc & !0xfff).wrapping_add((imm as u64).wrapping_mul(4096))
        });
    }
    if w & 0x3B00_0000 == 0x1800_0000 {
        if w >> 30 < 3 {
            return Class::Lea(target(pc, (w >> 5) & 0x7_ffff, 19));
        }
        return if valid(w, decoder) { Class::Other } else { Class::Invalid };
    }
    if w & 0x1f == 31
        && (w & 0x3F80_0000 == 0x3100_0000 || w & 0x3F20_0000 == 0x2B00_0000 || w & 0x3FE0_0000 == 0x2B20_0000)
    {
        return Class::Cmp(None);
    }
    if w & 0x3FE0_0410 == 0x3A40_0000 {
        return Class::Cmp((w & (1 << 11) != 0).then_some(u64::from((w >> 16) & 0x1f)));
    }
    if (w & 0xFF20_FC07) & !0x00C0_0000 == 0x1E20_2000 {
        return Class::Cmp(None);
    }
    if w & 0xFFFF_C000 == 0xDAC1_0000 || w & 0xFFFF_FBE0 == 0xDAC1_43E0 || w & 0xFFE0_FC00 == 0x9AC0_3000 {
        return Class::Cmp(None);
    }
    if PAC_HINTS.contains(&w) {
        return Class::Cmp(None);
    }
    if valid(w, decoder) { Class::Other } else { Class::Invalid }
}

/// Words whose presence at a jump target makes the jump a tail call.
fn is_prelude_word(w: u32) -> bool {
    matches!(w, 0xD503_237F | 0xF800_0FF0 | 0xD100_00F0 | 0xA900_00F0)
}

/// Where NOP skipping moves a function starting at `entry`.
pub(super) fn skip_nops(ctx: &Ctx, entry: u64) -> u64 {
    let mut a = entry;
    for _ in 0..4096 {
        let w = ctx.code.word(a);
        if w == INVALID || !classify(w, a, &ctx.decoder).skippable() {
            return a;
        }
        let Some(n) = a.checked_add(4) else { return a };
        if ctx.block_at(n) {
            return a;
        }
        a = n;
    }
    a
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Nop,
    Error,
    End,
    Positive,
}

/// The analysis of one function.
struct Walk<'c, 'a> {
    ctx: &'c Ctx<'a>,
    /// The function's current address.
    addr: u64,
    /// Its analysis time (for import flags).
    time: u32,
    /// Stored blocks with their creation numbers.
    blocks: Vec<(Block, u32)>,
    /// Block start → index into `blocks`.
    by_start: BTreeMap<u64, usize>,
    next_num: u32,
    insns: u32,
    credit: i64,
    out: bool,
    stack: Vec<(u64, bool)>,
    pending: HashSet<u64, AddrHash>,
    switches: Vec<(u64, Vec<u64>)>,
}

impl Walk<'_, '_> {
    fn take(&mut self) -> bool {
        if self.out {
            return false;
        }
        if self.credit == 0 {
            let before = self.ctx.budget.fetch_sub(CHUNK, Ordering::Relaxed);
            if before <= 0 {
                self.out = true;
                return false;
            }
            self.credit = CHUNK;
        }
        self.credit -= 1;
        true
    }

    fn num(&mut self) -> u32 {
        let n = self.next_num;
        self.next_num += 1;
        n
    }

    fn store(&mut self, b: Block, num: u32) {
        self.by_start.insert(b.start, self.blocks.len());
        self.blocks.push((b, num));
    }

    /// The stored block containing `a`.
    fn own(&self, a: u64) -> Option<usize> {
        let (_, &i) = self.by_start.range(..=a).next_back()?;
        (a < self.blocks[i].0.end).then_some(i)
    }

    fn other(&self, a: u64) -> bool {
        (a != self.addr && self.ctx.is_entry(a)) || self.ctx.covered(a)
    }

    fn push(&mut self, a: u64, phantom: bool) {
        if self.pending.insert(a) {
            self.stack.push((a, phantom));
        }
    }

    fn split(&mut self, i: usize, x: u64) {
        let b = self.blocks[i].0;
        if x == b.start {
            return;
        }
        let tail = Block { start: x, end: b.end, jump: b.jump, fail: b.fail, cases: b.cases };
        self.blocks[i].0 = Block { start: b.start, end: x, jump: x, fail: NONE, cases: 0 };
        let n = self.num();
        self.store(tail, n);
    }

    fn classify(&self, a: u64) -> Class {
        classify(self.ctx.code.word(a), a, &self.ctx.decoder)
    }

    /// A Cmp's case count: `Some(Some(n))`, or `Some(None)` for "no count".
    fn count_of(v: Option<u64>) -> Option<u64> {
        match v {
            None => Some(TBL_MAX),
            Some(v) if v < 0x200 => Some(v + 1),
            Some(_) => None,
        }
    }

    /// The switch-case targets of a table the Lea at `l` (pointer `p`)
    /// starts, for the block under construction `cur`.
    fn table(&self, l: u64, p: u64, cur: &Block) -> (u64, Vec<u64>) {
        let code = self.ctx.code;
        let mut jump = None;
        for i in 0..14u64 {
            let Some(a) = l.checked_add(4 * i) else { break };
            match self.classify(a) {
                Class::RJmp => {
                    jump = Some(a);
                    break;
                }
                Class::Jmp(_) | Class::CJmp(_) => return (0, Vec::new()),
                _ => {}
            }
        }
        let Some(j) = jump else { return (0, Vec::new()) };
        let d = p.wrapping_add(i64::from(code.word(p) as i32) as u64);
        if !code.mapped(d) || j.checked_sub(4096).is_some_and(|lo| d < lo) || j.checked_add(4096).is_some_and(|hi| d > hi) {
            return (0, Vec::new());
        }
        let mut count: Option<u64> = None;
        if !code.in_stubs(j) {
            let pred = self
                .blocks
                .iter()
                .filter(|(b, _)| b.jump == cur.start || b.fail == cur.start)
                .min_by_key(|(_, n)| *n)
                .map(|(b, _)| *b);
            if let Some(b) = pred {
                let mut a = b.end;
                while a >= b.start.saturating_add(4) {
                    a -= 4;
                    if let Class::Cmp(v) = self.classify(a) {
                        count = Self::count_of(v);
                        break;
                    }
                }
            }
        }
        if count.is_none() {
            let span = j.wrapping_sub(l);
            let mut off = 0u64;
            while off + 8 < span {
                let a = l.wrapping_add(off);
                if let Class::Cmp(v) = self.classify(a) {
                    count = Self::count_of(v);
                    break;
                }
                off += 4;
            }
        }
        let Some(count) = count else { return (0, Vec::new()) };
        let mut out = Vec::new();
        for k in 0..count {
            let Some(at) = p.checked_add(4 * k) else { break };
            let e = code.word(at);
            if e == 0 || e == INVALID {
                break;
            }
            let t = if code.mapped(u64::from(e)) { u64::from(e) } else { p.wrapping_add(i64::from(e as i32) as u64) };
            if !code.mapped(t) {
                break;
            }
            out.push(t);
        }
        (j, out)
    }

    /// Runs one task.
    fn task(&mut self, s: u64, phantom: bool) -> Outcome {
        if phantom || !self.ctx.code.mapped(s) || self.other(s) {
            return Outcome::Error;
        }
        if let Some(i) = self.own(s) {
            self.split(i, s);
            return Outcome::Error;
        }
        let mut num = self.num();
        let mut cur = Block::new(s);
        let mut base = s;
        let mut a = s;
        let mut first = true;
        let (mut overlapped, mut foreign) = (false, false);
        let outcome = loop {
            if !self.take() {
                break Outcome::End;
            }
            let w = self.ctx.code.word(a);
            if w == INVALID {
                break Outcome::Error;
            }
            let class = classify(w, a, &self.ctx.decoder);
            if a == self.addr
                && class.skippable()
                && let Some(n) = a.checked_add(4)
                && !self.by_start.contains_key(&n)
                && !self.ctx.block_at(n)
            {
                self.addr = n;
                cur = Block::new(n);
                base = n;
                a = n;
                continue;
            }
            if !first {
                if !overlapped {
                    let own = self.own(a).is_some();
                    let other = self.other(a);
                    if own || other {
                        cur.jump = a;
                        overlapped = true;
                        foreign = other && !own;
                    }
                } else if !foreign && self.other(a) {
                    foreign = true;
                }
            }
            first = false;
            if !overlapped {
                if self.insns >= MAX_INSNS {
                    break Outcome::Error;
                }
                if (cur.end - cur.start) + 4 >= BB_MAX {
                    cur.jump = a;
                    self.store(cur, num);
                    num = self.num();
                    cur = Block::new(a);
                }
                cur.end = a + 4;
                self.insns += 1;
            }
            match class {
                Class::Ill | Class::Trap | Class::Ret | Class::Invalid => break Outcome::End,
                Class::RJmp => break Outcome::Nop,
                Class::Jmp(t) => {
                    let same_map = match (self.ctx.code.map(t), self.ctx.code.map(base)) {
                        (Some((i, _)), Some((k, _))) => i == k,
                        _ => false,
                    };
                    if self.ctx.import_at(t, self.time) || !same_map {
                        break Outcome::End;
                    }
                    if !overlapped {
                        cur.jump = t;
                        cur.fail = NONE;
                    }
                    if is_prelude_word(self.ctx.code.word(t)) {
                        break Outcome::End;
                    }
                    self.push(t, foreign);
                    break Outcome::Positive;
                }
                Class::CJmp(t) => {
                    let next = a.wrapping_add(4);
                    if !overlapped {
                        cur.jump = t;
                        cur.fail = next;
                    }
                    self.push(next, foreign);
                    self.push(t, foreign);
                    break Outcome::Positive;
                }
                Class::Lea(p) => {
                    let (j, targets) = self.table(a, p, &cur);
                    for &t in &targets {
                        cur.cases += 1;
                        self.push(t, foreign);
                    }
                    if !targets.is_empty() {
                        self.switches.push((j, targets));
                    }
                }
                _ => {}
            }
            match a.checked_add(4) {
                Some(n) => a = n,
                None => break Outcome::Error,
            }
        };
        if cur.end > cur.start {
            self.store(cur, num);
        }
        outcome
    }

    /// One round from `start`.
    fn round(&mut self, start: u64) -> Outcome {
        self.stack.clear();
        self.pending.clear();
        self.push(start, false);
        let mut outcome = Outcome::Error;
        while let Some((s, phantom)) = self.stack.pop() {
            self.pending.remove(&s);
            let o = self.task(s, phantom);
            if !(outcome == Outcome::End && matches!(o, Outcome::Nop | Outcome::Error)) {
                outcome = o;
            }
            if self.out {
                break;
            }
        }
        outcome
    }
}

/// Analyses the function at `entry`; `None` when none is created.
pub(super) fn analyse(ctx: &Ctx, entry: u64) -> Option<Analysed> {
    if !ctx.code.exec(entry) {
        return None;
    }
    let time = match ctx.order.binary_search_by_key(&entry, |p| p.0) {
        Ok(i) => ctx.order[i].1,
        Err(_) => u32::MAX - 1,
    };
    let mut w = Walk {
        ctx,
        addr: entry,
        time,
        blocks: Vec::new(),
        by_start: BTreeMap::new(),
        next_num: 0,
        insns: 0,
        credit: 0,
        out: false,
        stack: Vec::new(),
        pending: HashSet::default(),
        switches: Vec::new(),
    };
    let mut naming = Naming::First;
    let mut prev: Option<u64> = None;
    loop {
        let delta = match (w.by_start.first_key_value(), w.by_start.last_key_value()) {
            (Some((&lo, _)), Some((_, &hi))) => w.blocks[hi].0.end.wrapping_sub(lo),
            _ => 0,
        };
        let Some(start) = w.addr.checked_add(delta) else { break };
        if !ctx.code.exec(start) || prev.is_some_and(|p| start <= p) {
            break;
        }
        prev = Some(start);
        let o = w.round(start);
        if o == Outcome::Nop {
            break;
        }
        naming = Naming::FromFlag;
        if o == Outcome::Error || w.out {
            break;
        }
        if o == Outcome::End {
            if !w.blocks.is_empty() {
                naming = Naming::End;
            }
            break;
        }
    }
    if w.credit > 0 {
        ctx.budget.fetch_add(w.credit, Ordering::Relaxed);
    }
    if w.blocks.is_empty() {
        return None;
    }
    let mut blocks: Vec<Block> = w.blocks.into_iter().map(|(b, _)| b).collect();
    blocks.sort_unstable_by_key(|b| b.start);
    Some(Analysed { cfg: Cfg { blocks }, addr: w.addr, naming, switches: w.switches })
}

/// Function metrics over its blocks.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Metrics {
    pub min: u64,
    pub max: u64,
    pub realsz: u64,
    pub nbbs: u32,
    pub edges: u32,
    pub ebbs: u32,
    pub cc: i32,
    pub loops: u32,
}

pub(super) fn metrics_of(blocks: impl Iterator<Item = Block>) -> Metrics {
    let mut m = Metrics { min: u64::MAX, ..Metrics::default() };
    let mut e: u32 = 0;
    for b in blocks {
        m.nbbs += 1;
        m.min = m.min.min(b.start);
        m.max = m.max.max(b.end);
        m.realsz = m.realsz.wrapping_add(b.end.wrapping_sub(b.start));
        let (j, f) = (b.jump != NONE, b.fail != NONE);
        if !j && !f {
            m.ebbs += 1;
        }
        m.edges += u32::from(j) + u32::from(f);
        m.loops += u32::from(j && b.jump < b.start) + u32::from(f && b.fail < b.start);
        e = e.wrapping_add(if f { 2 } else { u32::from(j) }).wrapping_add(b.cases);
    }
    if m.nbbs == 0 {
        m.min = 0;
    }
    m.cc = e.wrapping_sub(m.nbbs).wrapping_add(m.ebbs.wrapping_mul(2)) as i32;
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cls(w: u32, pc: u64) -> Class {
        classify(w, pc, &InstDecoder::default())
    }

    #[test]
    fn classes() {
        assert_eq!(cls(0x94000010, 0x1000), Class::Call(0x1040));
        assert_eq!(cls(0x17FFFFFF, 0x1000), Class::Jmp(0xFFC));
        assert_eq!(cls(0x54000040, 0x1000), Class::CJmp(0x1008));
        assert_eq!(cls(0x5400004E, 0x1000), Class::Jmp(0x1008));
        assert_eq!(cls(0x5400004F, 0x1000), Class::Nop);
        assert_eq!(cls(0xB4000040, 0x1000), Class::CJmp(0x1008));
        assert_eq!(cls(0x36000040, 0x1000), Class::CJmp(0x1008));
        assert_eq!(cls(0xD65F03C0, 0), Class::Ret);
        assert_eq!(cls(0xD65F0BFF, 0), Class::Ret);
        assert_eq!(cls(0xD61F0200, 0), Class::RJmp);
        assert_eq!(cls(0xD71F0A11, 0), Class::RJmp);
        assert_eq!(cls(0xD63F0100, 0), Class::RCall);
        assert_eq!(cls(0xD4200020, 0), Class::Trap);
        assert_eq!(cls(0, 0), Class::Ill);
        assert_eq!(cls(0xD503201F, 0), Class::Nop);
    }

    #[test]
    fn values_and_validity() {
        // adr x9, +0x3c / adrp x0, page
        assert_eq!(cls(0x100001E9, 0x1001C269C), Class::Lea(0x1001C26D8));
        assert_eq!(cls(0x90000000 | (1 << 5), 0x1000_0123), Class::Lea(0x1000_4000));
        assert_eq!(cls(0x18000050, 0x1000), Class::Lea(0x1008));
        assert_eq!(cls(0xF100051F, 0), Class::Cmp(None)); // cmp x8, 1
        assert_eq!(cls(0x7A4A0904, 0), Class::Cmp(Some(10))); // ccmp w8, 10, 4, eq
        assert_eq!(cls(0x7A560104, 0), Class::Cmp(None)); // ccmp w8, w22, 4, eq
        assert_eq!(cls(0x1E602008, 0), Class::Cmp(None)); // fcmp d0, 0.0
        assert_eq!(cls(0xD503233F, 0), Class::Cmp(None)); // paciasp
        for w in [0x4E829CF0u32, 0x4E80ACF0, 0x44C20440, 0xDD4AB82D, 0xAA0103E0] {
            assert_eq!(cls(w, 0), Class::Other, "{w:#x}");
        }
        assert_eq!(cls(0x5DD49934, 0), Class::Invalid);
    }

    #[test]
    fn metrics() {
        let b = |s, e, j, f, c| Block { start: s, end: e, jump: j, fail: f, cases: c };
        let m = metrics_of([b(0, 4, 8, 4, 0), b(4, 8, 8, NONE, 0), b(8, 12, NONE, NONE, 3)].into_iter());
        assert_eq!((m.nbbs, m.edges, m.ebbs, m.cc, m.realsz, m.max - m.min), (3, 3, 1, 5, 12, 12));
        let m = metrics_of(std::iter::empty());
        assert_eq!((m.min, m.max, m.nbbs, m.cc), (0, 0, 0, 0));
    }

    /// A one-segment executable image at `base` holding `words`.
    fn image(base: u64, words: &[u32]) -> (Vec<u8>, LoadCommands) {
        use crate::macho::{Header, Segment};
        let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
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
        let lc = LoadCommands {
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
        };
        (data, lc)
    }

    fn run(base: u64, words: &[u32], entry: u64) -> Option<Analysed> {
        let (data, lc) = image(base, words);
        let code = Code::new(&data, &lc);
        let budget = AtomicI64::new(i64::MAX);
        let ctx = Ctx {
            code: &code,
            entries: &[],
            imports: &[],
            order: &[],
            block_at: None,
            covered: None,
            budget: &budget,
            decoder: InstDecoder::default(),
        };
        analyse(&ctx, entry)
    }

    #[test]
    fn words_and_maps() {
        let (data, lc) = image(0x1000, &[0x11223344, 0xD503201F]);
        let code = Code::new(&data, &lc);
        assert_eq!(code.word(0x1000), 0x11223344);
        assert_eq!(code.word(0x1002), 0x201f_1122);
        assert_eq!(code.word(0x1006), 0xffff_ffff);
        assert_eq!(code.word(0x0fff), 0xffff_ffff);
        assert!(code.exec(0x1004) && !code.mapped(0x1008));
    }

    #[test]
    fn switch_table_example() {
        // FlurryUtil getOrientationStrFromInterfaceOrientation: (fcn_cfg.md §9.1).
        let base = 0x1001C2680;
        let words = [
            0xD1000448, // sub x8, x2, 1
            0xF1000D1F, // cmp x8, 3
            0x54000069, // b.ls +0xc
            0xD2800000, // mov x0, 0
            0x1400000B, // b 0x1001c26bc
            0xB0001FA0, // adrp x0, ...
            0x9134E000, // add x0, x0, 0xd38
            0x100001E9, // adr x9, 0x1001c26d8
            0xD503201F, // nop
            0xB8A87928, // ldrsw x8, [x9, x8, lsl 2]
            0x8B090108, // add x8, x8, x9
            0xD61F0100, // br x8
            0xB0001FA0, 0x9134E000, 0xD65F03C0, // case 0
            0xD65F03C0, // case 3
            0xB0001FA0, 0x9134E000, 0xD65F03C0, // case 1
            0xB0001FA0, 0x9134E000, 0xD65F03C0, // case 2
            0xFFFFFFD8, 0xFFFFFFE8, 0xFFFFFFF4, 0xFFFFFFE4, 0x6DBD23E9,
        ];
        let a = run(base, &words, base).unwrap();
        let m = metrics_of(a.cfg.blocks.iter().copied());
        assert_eq!((m.max - m.min, m.realsz, m.nbbs, m.edges, m.ebbs, m.cc), (88, 88, 7, 3, 5, 10));
        assert_eq!(a.addr, base);
    }

    #[test]
    fn nops_are_skipped() {
        let a = run(0x1000, &[0xD503201F, 0xD503201F, 0xD65F03C0], 0x1000).unwrap();
        assert_eq!(a.addr, 0x1008);
        assert_eq!(a.cfg.blocks, vec![Block { start: 0x1008, end: 0x100c, jump: NONE, fail: NONE, cases: 0 }]);
        assert_eq!(a.naming, Naming::End);
        let (data, lc) = image(0x1000, &[0xD503201F, 0xD503201F, 0xD65F03C0]);
        let code = Code::new(&data, &lc);
        let budget = AtomicI64::new(i64::MAX);
        let ctx = Ctx {
            code: &code,
            entries: &[],
            imports: &[],
            order: &[],
            block_at: None,
            covered: None,
            budget: &budget,
            decoder: InstDecoder::default(),
        };
        assert_eq!(skip_nops(&ctx, 0x1000), 0x1008);
        assert_eq!(skip_nops(&ctx, 0x1008), 0x1008);
    }
}
