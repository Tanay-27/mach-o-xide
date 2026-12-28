//! `axtj @ addr`: the cross-references *to* an address, as Rizin's `aaa`
//! leaves them for an arm64 Mach-O: `[{"from", "to", "type"}]`, sorted by
//! `from` (Rizin sorts by `from`, then `to`; `to` is always the queried
//! address), with Rizin's type names.
//!
//! What a reference is: one per instruction and address it *computes*, found
//! by one sweep over every code section with a per-function forward dataflow
//! of known register values (ADRP/ADR/ADD/SUB/MOV and pointer loads set
//! them, calls clobber x0-x18/x30, everything else that writes a register
//! forgets it; at a join a value survives when every path agrees, and a join
//! block is also re-run with each predecessor's own values, so a merged tail
//! such as `ldr x1, [x8]; bl _objc_msgSend` reports each path's selector):
//! - `bl` → `CALL`; `b` → `CODE` (every one, as Rizin's `aar` sweep);
//!   `br`/`blr` (and PAC forms) through a known register → `CODE`/`CALL`.
//!   Conditional branches make none (`analysis.jmp.cref` is off).
//! - `adr` → `STRING` (Rizin types the result of every ADR/ADRP so).
//! - `add` on a known register → `DATA` from the `add`, not the `adrp`.
//! - Loads (`ldr*`, `ldur*`, `ldp`, literal): `DATA` to the address read
//!   (both slots for `ldp`) and, for a pointer-sized slot that holds an
//!   in-image pointer, `DATA` to that pointer too (a selector reference's
//!   string, a GOT entry's local target, a lazy pointer's `__stub_helper`
//!   entry), which also becomes the register's value. A register-indexed pointer
//!   load whose index the code bounds (`and` with a mask of under 8 bits,
//!   `ubfx`, or `cmp; b.hi`/`b.hs` just before) reads every entry up to the
//!   bound, the section's end or the first entry that is no pointer, and the
//!   rest of its block runs once per entry. With chained fixups only
//!   real fixup locations hold pointers (the chains are walked); without, the
//!   file's value is the pointer, as Rizin reads it.
//! - An `adrp` whose page is then used at offset 0 also references that page
//!   start (`STRING`).
//!
//! Measured against Rizin (scripts/axt_compare.py, 29 golden binaries; per
//! binary up to 3000 strings, every import stub and 400 functions: 894,513
//! Rizin references): every Rizin reference an instruction really computes is
//! reported but 1 (recall 99.9999%), with Rizin's type for 99.99% (the 61
//! others: an `adr` Rizin's emulation never reached keeps its plain-sweep
//! `DATA`; we always say `STRING`) and Rizin's order for all of them.
//!
//! Deliberate deviations: Rizin references dropped because nothing in the
//! code computes them (counts on the golden set):
//! - 48,617 — an immediate or load displacement taken as an absolute
//!   address (`ldr x0, [sp, #0x28]` → 0x28, `mov w8, #0x8b64`): in images
//!   based at 0 these land in the Mach header or on random code.
//! - 8,419 — stack accesses and SP arithmetic, emulated with a made-up SP.
//! - 2,516 — `CODE` from an `adrp`/`ldr` to an Objective-C method body:
//!   `aalor` guesses that code touching a selector's page calls every
//!   method of that name; dispatch is dynamic, the instruction calls nothing.
//! - 2,474 — a register value the code never establishes on any path to the
//!   instruction (call results, arguments, values loaded from non-pointer
//!   data), including 781 register+register addresses with a made-up index
//!   and 197 arithmetic results: Rizin's emulation carries values over from
//!   unrelated paths and functions and never clobbers registers at calls.
//! - 560 — values Rizin's `aav` finds in `__TEXT` data (unwind info, LSDA,
//!   `__const`, the load commands) that happen to equal an address: none is
//!   a pointer (`__TEXT` has no fixups), and a load command's section address
//!   is metadata, not a use.
//! - 321 — an ADRP's page base when the code then adds a non-zero offset.
//! - 298 — the "value" of a slot in zero-fill memory (`__bss`, `__common`):
//!   no file bytes back it; at run time it starts as zero.
//! - 292 — the value of a 1/2/4-byte load (a lazy-bind offset, an ivar
//!   offset) taken as an address.
//! - 138 — instructions Rizin decodes in data: strings, constants and tables
//!   in `__TEXT` sections without code, the Mach header, and undecodable
//!   words inside `__text`.
//! - 6 — a pointer-table read with a made-up index past the bound the code
//!   checks (`cmp w8, #9; b.hi` before the read), and 4 loads through the
//!   pointer such a read produced; 2 — a `bl` whose encoding targets another
//!   address.
//! - 6 — in code whose blocks an obfuscator scattered (each ends in `b`),
//!   a register Rizin carries linearly from the instruction before a block
//!   that only jumps reach; every jump into it sets the register otherwise.
//!
//! Known miss (counted against recall above): 1 table entry a load indexed
//! by a byte read from memory picks (index 237 of what holds 100 string
//! pointers): the code does not bound the index, so we read entry 0 only.
//!
//! References only we report (864, all computed by the instruction): Rizin
//! emulates only inside its own functions and only the blocks its walk
//! reaches, so `adrp`+`add`/`ldr` pairs in code outside every Rizin function
//! (490), in blocks its walk does not reach, such as the cases of a switch
//! it did not resolve (369, including the entries of bounded pointer tables
//! other than the one Rizin's index picked), and 5 indirect calls through a
//! loaded function pointer are missing there.
//!
//! The index is built once per binary (in parallel, ~0.4 s for a 295 MB
//! app with 46 M instructions) and costs 8 bytes per reference (~94 MB for
//! 11.8 M references); a query is one binary search (≈1 µs).

use rayon::prelude::*;

use crate::binary::MachOBinary;
use crate::image::Image;
use crate::macho::LoadCommands;
use crate::symbols::PtrTarget;
use crate::xrefs::{self, Region};

/// One `axtj` entry: `{"from": …, "to": …, "type": …}`, which is everything
/// Rizin's `axtj` prints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RzXref {
    pub from: u64,
    pub to: u64,
    /// `"CALL"`, `"CODE"`, `"DATA"` or `"STRING"`.
    pub kind: &'static str,
}

/// Longest stretch analysed with one register state (64 Ki instructions).
const MAX_REGION_BYTES: u64 = 1 << 18;

/// Dataflow passes per region before the result is taken as it stands.
const MAX_PASSES: usize = 8;
/// How far back (instructions, same block) an ADRP is matched to the use of
/// its page at offset 0.
const PAGE_LOOKBACK: usize = 16;
/// Predecessor paths re-run separately at a join.
const MAX_JOIN_PATHS: usize = 8;

const CALL: u64 = 0;
const CODE: u64 = 1;
const DATA: u64 = 2;
const STRING: u64 = 3;

fn kind_name(k: u64) -> &'static str {
    match k & 3 {
        CALL => "CALL",
        CODE => "CODE",
        DATA => "DATA",
        _ => "STRING",
    }
}

/// Every reference in the binary, as `(to - base) << 32 | (from - base) | kind`
/// (instructions are 4-byte aligned, so the kind fits in the low two bits of
/// `from`), sorted: 8 bytes per reference, one binary search per query.
pub struct XrefTable {
    base: u64,
    refs: Vec<u64>,
    /// Instructions swept.
    pub instructions: u64,
}

impl XrefTable {
    pub fn build(bin: &MachOBinary) -> XrefTable {
        let lc = &bin.lc;
        let base = lc.image_base();
        let starts: Vec<u64> = bin.functions.iter().map(|f| f.addr).collect();
        // Bounded pieces: a code section without function starts would
        // otherwise be one region whose per-block state grows with its size.
        let regions: Vec<Region> = xrefs::regions(lc, &starts, bin.data().len())
            .into_iter()
            .flat_map(|r| {
                let step = MAX_REGION_BYTES;
                (0..r.end.saturating_sub(r.start).div_ceil(step)).map(move |i| Region {
                    start: r.start + i * step,
                    end: r.start.saturating_add((i + 1) * step).min(r.end),
                    reset_after_branch: r.reset_after_branch,
                })
            })
            .collect();
        let ctx = Ctx::new(bin);
        let chunk = (regions.len() / (rayon::current_num_threads() * 8)).max(64);
        let parts: Vec<(Vec<u64>, u64)> = regions
            .par_chunks(chunk)
            .map(|rs| {
                let mut out = Vec::new();
                let mut n = 0;
                for r in rs {
                    n += ctx.sweep(r, &mut |from, to, kind| {
                        if let Some(p) = pack(base, from, to, kind) {
                            out.push(p);
                        }
                    });
                }
                (out, n)
            })
            .collect();
        let total = parts.iter().map(|p| p.0.len()).sum();
        let mut refs = Vec::with_capacity(total);
        let mut instructions = 0;
        for (p, n) in parts {
            refs.extend_from_slice(&p);
            instructions += n;
        }
        refs.par_sort_unstable();
        refs.dedup_by_key(|r| *r & !3);
        refs.shrink_to_fit();
        XrefTable { base, refs, instructions }
    }

    pub fn len(&self) -> usize {
        self.refs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.refs.is_empty()
    }

    pub fn memory_bytes(&self) -> usize {
        self.refs.capacity() * 8
    }

    /// The references to `addr`, ordered by `from` (Rizin's order).
    pub fn to(&self, addr: u64) -> Vec<RzXref> {
        let Some(rel) = addr.checked_sub(self.base).and_then(|d| u32::try_from(d).ok()) else { return Vec::new() };
        let key = u64::from(rel) << 32;
        let lo = self.refs.partition_point(|&r| r < key);
        let hi = self.refs.partition_point(|&r| r >> 32 <= u64::from(rel));
        self.refs[lo..hi]
            .iter()
            .map(|&r| RzXref { from: self.base + (r & 0xffff_fffc), to: addr, kind: kind_name(r) })
            .collect()
    }
}

fn pack(base: u64, from: u64, to: u64, kind: u64) -> Option<u64> {
    if from == to || from & 3 != 0 {
        return None;
    }
    let f = u32::try_from(from.checked_sub(base)?).ok()?;
    let t = u32::try_from(to.checked_sub(base)?).ok()?;
    Some(u64::from(t) << 32 | u64::from(f) | kind)
}

/// `axtj @ addr`: the sweep's references and those of the branches the
/// function analysis's emulation computed (a `br` through a register whose
/// value the sweep cannot know, such as one derived from a stack slot):
/// `CODE` from the `br`, `DATA` from the instruction that computed it.
/// Builds both tables on first use.
pub fn axtj(bin: &MachOBinary, addr: u64) -> Vec<RzXref> {
    merged(bin.rz_xrefs().to(addr), bin.rz_functions().computed_xrefs_to(addr))
}

/// `a` and `b` (each sorted by `from`) merged by `from`; where both have
/// a reference from the same instruction, `a`'s stays.
pub fn merged(a: Vec<RzXref>, b: Vec<RzXref>) -> Vec<RzXref> {
    if b.is_empty() {
        return a;
    }
    let mut out: Vec<RzXref> = a;
    for x in b {
        if !out.iter().any(|y| y.from == x.from) {
            out.push(x);
        }
    }
    out.sort_by_key(|x| x.from);
    out
}

// ---------------------------------------------------------------------------
// The sweep

const UNKNOWN: u64 = u64::MAX;

#[derive(Clone, PartialEq, Eq)]
struct Regs([u64; 31]);

impl Regs {
    fn unknown() -> Regs {
        Regs([UNKNOWN; 31])
    }
    #[inline]
    fn get(&self, r: u32) -> Option<u64> {
        let v = *self.0.get(r as usize)?;
        (v != UNKNOWN).then_some(v)
    }
    #[inline]
    fn set(&mut self, r: u32, v: u64) {
        if let Some(x) = self.0.get_mut(r as usize) {
            *x = v;
        }
    }
    #[inline]
    fn kill(&mut self, r: u32) {
        self.set(r, UNKNOWN);
    }
    fn clobber_call(&mut self) {
        for r in 0..=18 {
            self.0[r] = UNKNOWN;
        }
        self.0[30] = UNKNOWN;
    }
    /// Keep only the values both states agree on. Returns whether `self` changed.
    fn meet(&mut self, o: &Regs) -> bool {
        let mut changed = false;
        for (a, b) in self.0.iter_mut().zip(o.0.iter()) {
            if *a != *b && *a != UNKNOWN {
                *a = UNKNOWN;
                changed = true;
            }
        }
        changed
    }
}

#[inline]
fn sext(v: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((v << shift) as i64) >> shift
}

#[inline]
fn rel(pc: u64, off: i64) -> u64 {
    (pc as i64).wrapping_add(off) as u64
}

#[inline]
fn adrp_page(ins: u32, pc: u64) -> u64 {
    let imm = sext(u64::from(((ins >> 5) & 0x7_ffff) << 2 | ((ins >> 29) & 3)), 21);
    ((pc & !0xfff) as i64).wrapping_add(imm << 12) as u64
}

/// Pointer-table entries enumerated for one bounded register-indexed load.
const MAX_TABLE_ENTRIES: u64 = 256;
/// Entries a masked index (`and`, `ubfx`) may select: masks of up to 7 bits.
const MAX_MASK_ENTRIES: u64 = 128;

/// `ldr Xt, [Xn, Rm, <ext> #3]`: `(n, m, t, option)`, for the index-scaled
/// 64-bit load with a zero- or sign-extended W or a plain X index.
fn table_load(ins: u32) -> Option<(u32, u32, u32, u32)> {
    let option = (ins >> 13) & 7;
    (ins & 0xffe0_1c00 == 0xf860_1800 && matches!(option, 2 | 3 | 6)).then_some(((ins >> 5) & 31, (ins >> 16) & 31, ins & 31, option))
}

/// The largest value `ins` leaves in register `m`, when it is `and` with a
/// low-bit mask or `ubfx` writing `m`.
fn mask_bound(ins: u32, m: u32) -> Option<u64> {
    if ins & 31 != m {
        return None;
    }
    let (sf, n) = (ins >> 31, (ins >> 22) & 1);
    let (immr, imms) = ((ins >> 16) & 0x3f, (ins >> 10) & 0x3f);
    // AND (immediate): a mask of imms+1 low ones when not rotated and the
    // element is the whole register.
    if ins & 0x7f80_0000 == 0x1200_0000 && immr == 0 && n == sf && (sf == 1 || imms < 0x1f) {
        return Some((1u64 << (imms + 1)) - 1);
    }
    // UBFM with imms >= immr: UBFX of imms-immr+1 bits.
    if ins & 0x7f80_0000 == 0x5300_0000 && n == sf && imms >= immr && (sf == 1 || imms < 0x20) {
        return Some((1u64 << (imms - immr + 1)).wrapping_sub(1));
    }
    None
}

/// Whether `ins` (the last write of a register) leaves its upper 32 bits
/// zero: a 32-bit data-processing result or a zero-extending narrow load.
fn writes_w32(ins: u32) -> bool {
    let op0 = (ins >> 25) & 0xf;
    if matches!(op0, 0x8 | 0x9 | 0x5 | 0xd) {
        return ins >> 31 == 0;
    }
    // LDR/LDRB/LDRH (W) with any addressing mode: opc == 01, size < 3, V == 0.
    ins & 0x3a00_0000 == 0x3800_0000 && (ins >> 26) & 1 == 0 && (ins >> 22) & 3 == 1 && ins >> 30 < 3
}

/// How an instruction leaves its block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    Next,
    /// Conditional branch: falls through and may jump.
    Cond(u64),
    /// Unconditional jump.
    Jump(u64),
    /// No successor in this function (ret, br, trap).
    End,
}

fn flow(ins: u32, pc: u64) -> Flow {
    if ins & 0xff00_0010 == 0x5400_0000 || ins & 0x7e00_0000 == 0x3400_0000 {
        return Flow::Cond(rel(pc, sext(u64::from((ins >> 5) & 0x7_ffff), 19) << 2));
    }
    if ins & 0x7e00_0000 == 0x3600_0000 {
        return Flow::Cond(rel(pc, sext(u64::from((ins >> 5) & 0x3fff), 14) << 2));
    }
    if ins & 0xfc00_0000 == 0x1400_0000 {
        return Flow::Jump(rel(pc, sext(u64::from(ins & 0x03ff_ffff), 26) << 2));
    }
    // BR / RET / ERET and PAC forms (BLR* has opc bit 0 set: a call, not an end)
    if ins & 0xfe00_0000 == 0xd600_0000 && (ins >> 21) & 1 == 0 {
        return Flow::End;
    }
    // BRK / HLT / UDF
    if ins & 0xffe0_001f == 0xd420_0000 || ins & 0xffe0_001f == 0xd440_0000 || ins & 0xffff_0000 == 0 {
        return Flow::End;
    }
    Flow::Next
}

struct Ctx<'a> {
    img: Image<'a>,
    lc: &'a LoadCommands,
    /// Mapped `[start, end)` ranges (segments Rizin maps).
    mapped: Vec<(u64, u64)>,
    /// With chained fixups: every fixup location (offset from the image
    /// base), sorted. Only these slots hold pointers; any other word is data.
    fixups: Option<Vec<u32>>,
}

/// Every chained-fixup location, as offsets from the image base: walk each
/// page's chain from `page_start` by the format's `next` field. Bounded by the
/// segment's file bytes, so a hostile chain cannot loop or run away.
fn chained_locations(bin: &MachOBinary) -> Option<Vec<u32>> {
    use crate::reader::{u16le, u32le, u64le};
    let cf = bin.lc.chained_fixups?;
    let b = bin.data();
    let d = crate::reader::slice(b, cf.off.into(), cf.size.into())?;
    let starts = u32le(d, 4)? as usize;
    let seg_count = u32le(d, starts)? as usize;
    let mut out = Vec::new();
    for s in 0..seg_count.min(bin.lc.segments.len()) {
        let info = u32le(d, starts + 4 + s * 4).unwrap_or(0) as usize;
        if info == 0 {
            continue;
        }
        let at = starts + info;
        let (Some(page_size), Some(format), Some(seg_off), Some(page_count)) =
            (u16le(d, at + 4), u16le(d, at + 6), u64le(d, at + 8), u16le(d, at + 20))
        else {
            continue;
        };
        let (stride, next_mask) = match format {
            1 | 9 | 12 => (8u64, 0x7ffu64),
            2 | 6 => (4, 0xfff),
            _ => continue,
        };
        let seg = &bin.lc.segments[s];
        let seg_end = seg.fileoff.saturating_add(seg.filesize).min(b.len() as u64);
        for p in 0..u64::from(page_count) {
            let Some(start) = u16le(d, at + 22 + 2 * p as usize) else { break };
            if start == 0xffff || start & 0x8000 != 0 {
                continue;
            }
            let page = seg_off.saturating_add(p * u64::from(page_size));
            let page_end = page.saturating_add(u64::from(page_size));
            let mut off = page.saturating_add(u64::from(start));
            // A chain never leaves its page.
            while off < page_end {
                // `off` is relative to the image base; file offset via the segment.
                let Some(foff) = off.checked_sub(seg_off).map(|d| seg.fileoff.saturating_add(d)) else { break };
                if foff.saturating_add(8) > seg_end {
                    break;
                }
                let Some(raw) = u64le(b, foff as usize) else { break };
                match u32::try_from(off) {
                    Ok(o) => out.push(o),
                    Err(_) => break,
                }
                let next = (raw >> 51) & next_mask;
                if next == 0 {
                    break;
                }
                off = off.saturating_add(next * stride);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}

impl<'a> Ctx<'a> {
    fn new(bin: &'a MachOBinary) -> Ctx<'a> {
        let mut mapped: Vec<(u64, u64)> = bin
            .lc
            .segments
            .iter()
            .filter(|s| s.vmsize > 0 && !(s.initprot == 0 && s.maxprot == 0))
            .map(|s| (s.vmaddr, s.vmaddr.saturating_add(s.vmsize)))
            .collect();
        mapped.sort_unstable();
        Ctx { img: bin.image(), lc: &bin.lc, mapped, fixups: chained_locations(bin) }
    }

    #[inline]
    fn valid(&self, a: u64) -> bool {
        a >= 0x100 && self.mapped.iter().any(|&(lo, hi)| a >= lo && a < hi)
    }

    /// The pointer stored at `addr` when the slot holds an in-image pointer.
    /// Without chained fixups that is the file's value, which for a lazy
    /// binding slot is its `__stub_helper` entry (what the stub jumps to
    /// until dyld binds it).
    fn pointer_at(&self, addr: u64) -> Option<u64> {
        if self.img.fixups.is_none() {
            let v = self.img.raw_u64_at(addr)?;
            return self.valid(v).then_some(v);
        }
        if let Some(locs) = &self.fixups {
            let rel = addr.checked_sub(self.img.base).and_then(|d| u32::try_from(d).ok())?;
            locs.binary_search(&rel).ok()?;
        }
        match self.img.ptr_at(addr)? {
            PtrTarget::Addr(a) => {
                let a = a & 0x00ff_ffff_ffff_ffff;
                self.valid(a).then_some(a)
            }
            _ => None,
        }
    }

    /// Whether the slot at `addr` holds a pointer: an in-image one, a
    /// chained-fixup location (an import's too), or null.
    fn pointer_slot(&self, addr: u64) -> bool {
        if self.pointer_at(addr).is_some() || self.img.raw_u64_at(addr) == Some(0) {
            return true;
        }
        let rel = addr.checked_sub(self.img.base).and_then(|d| u32::try_from(d).ok());
        matches!((&self.fixups, rel), (Some(locs), Some(r)) if locs.binary_search(&r).is_ok())
    }

    /// Sweep one region; report every reference. Returns instructions swept.
    fn sweep(&self, r: &Region, emit: &mut dyn FnMut(u64, u64, u64)) -> u64 {
        self.sweep_observed(r, emit, &mut |_, _| {})
    }

    /// [`Self::sweep`], showing `observe` the state before each instruction
    /// of the final pass.
    fn sweep_observed(&self, r: &Region, emit: &mut dyn FnMut(u64, u64, u64), observe: &mut dyn FnMut(u64, &Regs)) -> u64 {
        let Some(off) = self.lc.vm_to_off(r.start) else { return 0 };
        if self.lc.is_encrypted_offset(off) {
            return 0;
        }
        let Some(code) = crate::reader::slice(self.img.b, off, r.end - r.start) else { return 0 };
        let n = code.len() / 4;
        if n == 0 {
            return 0;
        }
        let word = |k: usize| u32::from_le_bytes([code[k * 4], code[k * 4 + 1], code[k * 4 + 2], code[k * 4 + 3]]);
        let start = r.start;
        let end = start + (n as u64) * 4;
        let index_of = |a: u64| (a >= start && a < end && a & 3 == 0).then(|| ((a - start) / 4) as usize);

        // Blocks.
        let mut leader = vec![false; n + 1];
        leader[0] = true;
        leader[n] = true;
        for k in 0..n {
            match flow(word(k), start + 4 * k as u64) {
                Flow::Next => {}
                Flow::Cond(t) | Flow::Jump(t) => {
                    if let Some(i) = index_of(t) {
                        leader[i] = true;
                    }
                    leader[k + 1] = true;
                }
                Flow::End => leader[k + 1] = true,
            }
        }
        let starts: Vec<usize> = (0..=n).filter(|&k| leader[k]).collect();
        let nb = starts.len() - 1;
        let block_of = |k: usize| starts.partition_point(|&s| s <= k) - 1;
        // Successors of each block (inside this region).
        let succs: Vec<[Option<usize>; 2]> = (0..nb)
            .map(|b| {
                let last = starts[b + 1] - 1;
                let pc = start + 4 * last as u64;
                let fall = (starts[b + 1] < n).then_some(b + 1);
                match flow(word(last), pc) {
                    Flow::Next => [fall, None],
                    Flow::Cond(t) => [fall, index_of(t).map(block_of)],
                    Flow::Jump(t) => [index_of(t).map(block_of), None],
                    Flow::End => [None, None],
                }
            })
            .collect();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (b, ss) in succs.iter().enumerate() {
            for &s in ss.iter().flatten() {
                if !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }

        // Forward dataflow: a register is known at a block's entry when every
        // analysed predecessor agrees on its value.
        let mut entry: Vec<Option<Regs>> = vec![None; nb];
        let mut exit: Vec<Option<Regs>> = vec![None; nb];
        for b in 0..nb {
            if b == 0 || preds[b].is_empty() {
                entry[b] = Some(Regs::unknown());
            }
        }
        let mut none = |_: u64, _: u64, _: u64| {};
        for _pass in 0..MAX_PASSES {
            let mut changed = false;
            for b in 0..nb {
                let Some(mut regs) = entry[b].clone() else { continue };
                for k in starts[b]..starts[b + 1] {
                    self.step(word(k), start + 4 * k as u64, &mut regs, &mut none);
                }
                if exit[b].as_ref() == Some(&regs) {
                    continue;
                }
                exit[b] = Some(regs.clone());
                for &s in succs[b].iter().flatten() {
                    match &mut entry[s] {
                        Some(e) => changed |= e.meet(&regs),
                        slot @ None => {
                            *slot = Some(regs.clone());
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for b in 0..nb {
            let first = entry[b].take().unwrap_or_else(Regs::unknown);
            let mut regs = first.clone();
            // Per-entry states of a bounded table read earlier in the block,
            // each dropped once it matches the main path again.
            let mut shadows: Vec<Regs> = Vec::new();
            for k in starts[b]..starts[b + 1] {
                let pc = start + 4 * k as u64;
                observe(pc, &regs);
                let ins = word(k);
                // An object at the very start of a page: the ADRP itself
                // computes its address, so it references it too (STRING, as
                // Rizin types every ADRP/ADR).
                let lo = starts[b].max(k.saturating_sub(PAGE_LOOKBACK));
                let mut with_page = |f: u64, t: u64, kind: u64| {
                    emit(f, t, kind);
                    if kind == DATA && t & 0xfff == 0 && f == pc {
                        let rn = (ins >> 5) & 31;
                        if let Some(j) = (lo..k).rev().find(|&j| {
                            let w = word(j);
                            w & 0x9f00_0000 == 0x9000_0000 && w & 31 == rn && adrp_page(w, start + 4 * j as u64) == t
                        }) {
                            emit(start + 4 * j as u64, t, STRING);
                        }
                    }
                };
                let table = table_load(ins).and_then(|(rn, rm, rt, ext)| {
                    let base = regs.get(rn).filter(|_| rn != 31)?;
                    let bound = self.index_bound(&word, &starts, &preds, b, k, rm, ext)?;
                    Some((base, rt, bound))
                });
                self.step(ins, pc, &mut regs, &mut with_page);
                if !shadows.is_empty() {
                    for r in &mut shadows {
                        self.step(ins, pc, r, emit);
                    }
                    shadows.retain(|r| *r != regs);
                }
                // A pointer table read with an index the code bounds (masked,
                // or range-checked just before): every entry up to the bound
                // is one the instruction can read, so each is reported, and
                // the rest of the block runs once per entry (a selector read
                // through the loaded pointer, say) for as long as its values
                // differ from entry 0's. The step above did entry 0.
                if let Some((base, rt, bound)) = table {
                    // The table ends at its section's end or at the first
                    // entry that is no pointer (nor null).
                    let end = self.lc.section_at(base).map_or(base, |s| s.addr.saturating_add(s.size));
                    for i in 1..=bound {
                        let slot = base.wrapping_add(i * 8);
                        if slot.saturating_add(8) > end || !self.pointer_slot(slot) {
                            break;
                        }
                        let mut r = regs.clone();
                        match self.load(pc, slot, 8, emit) {
                            Some(v) => r.set(rt, v),
                            None => r.kill(rt),
                        }
                        if r != regs && shadows.len() < MAX_TABLE_ENTRIES as usize {
                            shadows.push(r);
                        }
                    }
                }
            }
            // A block several paths reach with different values (a merged
            // tail such as `ldr x1, [x8]; bl _objc_msgSend` after each path
            // set x8): each path's values are real, so report each.
            if preds[b].len() > 1 {
                for &p in preds[b].iter().take(MAX_JOIN_PATHS) {
                    let Some(mut regs) = exit[p].clone().filter(|e| *e != first) else { continue };
                    for k in starts[b]..starts[b + 1] {
                        self.step(word(k), start + 4 * k as u64, &mut regs, emit);
                    }
                }
            }
        }
        n as u64
    }

    /// The largest index register `m` can hold at instruction `k` of block
    /// `b`, when the code bounds it: its last write in the block (or in the
    /// block's only predecessor) is `and #2^n-1` or `ubfx`, or the
    /// predecessor ends `cmp m, #imm; b.hi`/`b.hs` and falls through to `b`.
    /// `None` when unbounded, or the bound is [`MAX_TABLE_ENTRIES`] or more
    /// ([`MAX_MASK_ENTRIES`] for a mask).
    #[allow(clippy::too_many_arguments)]
    fn index_bound(&self, word: &dyn Fn(usize) -> u32, starts: &[usize], preds: &[Vec<usize>], b: usize, k: usize, m: u32, ext: u32) -> Option<u64> {
        if m == 31 {
            return None;
        }
        let writes = |w: u32| {
            let mut r = Regs::unknown();
            r.set(m, 0);
            self.step(w, 0, &mut r, &mut |_, _, _| {});
            r.get(m) != Some(0)
        };
        let ok = |n: u64| (n < MAX_TABLE_ENTRIES).then_some(n);
        // A mask of 8 bits or more is a byte's or halfword's zero-extension
        // (an enum or bool index), which says nothing about the table's size.
        let ok_mask = |n: u64| (n < MAX_MASK_ENTRIES).then_some(n);
        if let Some(j) = (starts[b]..k).rev().find(|&j| writes(word(j))) {
            return ok_mask(mask_bound(word(j), m)?);
        }
        let [p] = preds[b][..] else { return None };
        let last = starts[p + 1] - 1;
        let w = word(last);
        // `b.hi` / `b.hs` (unsigned) that falls through to `b`.
        let unsigned_exit = matches!(w & 0xff00_001f, 0x5400_0008 | 0x5400_0002);
        // (and whose taken edge goes elsewhere)
        let jumps_to_b = sext(u64::from((w >> 5) & 0x7_ffff), 19) == 1;
        if p + 1 == b && last > starts[p] && unsigned_exit && !jumps_to_b {
            let c = word(last - 1);
            if c & 0x7f80_001f == 0x7100_001f && (c >> 5) & 31 == m {
                let imm = u64::from((c >> 10) & 0xfff) << if (c >> 22) & 1 == 1 { 12 } else { 0 };
                let bound = if w & 0xf == 8 { imm } else { imm.checked_sub(1)? };
                // A 32-bit compare bounds a 64-bit index only when the
                // register's last write zero-extended a 32-bit value.
                let wide_index = ext & 1 == 1;
                if c >> 31 == 0 && wide_index {
                    let j = (starts[p]..last - 1).rev().find(|&j| writes(word(j)))?;
                    if !writes_w32(word(j)) {
                        return None;
                    }
                }
                return ok(bound);
            }
        }
        let j = (starts[p]..starts[p + 1]).rev().find(|&j| writes(word(j)))?;
        ok_mask(mask_bound(word(j), m)?)
    }

    /// Emit the references of a load of `size` bytes at `addr`, and return the
    /// pointer it loads (if a pointer-sized slot holding one).
    fn load(&self, pc: u64, addr: u64, size: u32, emit: &mut dyn FnMut(u64, u64, u64)) -> Option<u64> {
        if !self.valid(addr) {
            return None;
        }
        emit(pc, addr, DATA);
        if size != 8 {
            return None;
        }
        let v = self.pointer_at(addr)?;
        emit(pc, v, DATA);
        Some(v)
    }

    /// Execute one instruction on `regs`, reporting the references it makes.
    fn step(&self, ins: u32, pc: u64, regs: &mut Regs, emit: &mut dyn FnMut(u64, u64, u64)) {
        let rd = ins & 31;
        let rn = (ins >> 5) & 31;

        // ADRP
        if ins & 0x9f00_0000 == 0x9000_0000 {
            regs.set(rd, adrp_page(ins, pc));
            return;
        }
        // ADR
        if ins & 0x9f00_0000 == 0x1000_0000 {
            let imm = sext(u64::from(((ins >> 5) & 0x7_ffff) << 2 | ((ins >> 29) & 3)), 21);
            let t = rel(pc, imm);
            regs.set(rd, t);
            if self.valid(t) {
                emit(pc, t, STRING);
            }
            return;
        }
        // ADD / SUB (immediate), 64-bit, no flags
        if ins & 0xbf80_0000 == 0x9100_0000 {
            let sub = ins & 0x4000_0000 != 0;
            let mut imm = u64::from((ins >> 10) & 0xfff);
            if (ins >> 22) & 1 == 1 {
                imm <<= 12;
            }
            match regs.get(rn) {
                Some(v) if rn != 31 => {
                    let t = if sub { v.wrapping_sub(imm) } else { v.wrapping_add(imm) };
                    regs.set(rd, t);
                    if !sub && self.valid(t) {
                        emit(pc, t, DATA);
                    }
                }
                _ => regs.kill(rd),
            }
            return;
        }
        // MOV Xd, Xm (ORR Xd, XZR, Xm)
        if ins & 0xffe0_ffe0 == 0xaa00_03e0 {
            match regs.get((ins >> 16) & 31) {
                Some(v) => regs.set(rd, v),
                None => regs.kill(rd),
            }
            return;
        }
        // BL
        if ins & 0xfc00_0000 == 0x9400_0000 {
            let t = rel(pc, sext(u64::from(ins & 0x03ff_ffff), 26) << 2);
            if self.valid(t) {
                emit(pc, t, CALL);
            }
            regs.clobber_call();
            return;
        }
        // B
        if ins & 0xfc00_0000 == 0x1400_0000 {
            let t = rel(pc, sext(u64::from(ins & 0x03ff_ffff), 26) << 2);
            if self.valid(t) {
                emit(pc, t, CODE);
            }
            return;
        }
        // BR / BLR / RET and their PAC forms
        if ins & 0xfe00_0000 == 0xd600_0000 {
            let opc = (ins >> 21) & 0xf;
            if opc <= 1 || opc == 8 || opc == 9 {
                if let Some(t) = regs.get(rn) {
                    let t = t & 0x00ff_ffff_ffff_ffff;
                    if self.valid(t) {
                        emit(pc, t, if opc & 1 == 1 { CALL } else { CODE });
                    }
                }
            }
            if opc & 1 == 1 {
                regs.clobber_call();
            }
            return;
        }
        // LDR (literal)
        if ins & 0x3b00_0000 == 0x1800_0000 {
            let t = rel(pc, sext(u64::from((ins >> 5) & 0x7_ffff), 19) << 2);
            let opc = ins >> 30;
            let v = (ins >> 26) & 1;
            if opc == 3 && v == 0 {
                return; // PRFM
            }
            let size = match (v, opc) {
                (0, 0) | (0, 2) | (1, 0) => 4,
                (1, 2) => 16,
                _ => 8,
            };
            let val = self.load(pc, t, size, emit);
            if v == 0 {
                match val.filter(|_| opc == 1) {
                    Some(p) => regs.set(rd, p),
                    None => regs.kill(rd),
                }
            }
            return;
        }
        // Load/store register (unsigned immediate, unscaled, pre/post-index,
        // register offset)
        if ins & 0x3a00_0000 == 0x3800_0000 {
            let size = ins >> 30;
            let v = (ins >> 26) & 1;
            let opc = (ins >> 22) & 3;
            let bytes = if v == 1 && opc & 2 != 0 { 16 } else { 1u32 << size };
            let is_load = if v == 1 { opc & 1 == 1 } else { opc != 0 };
            let is_prfm = v == 0 && size == 3 && opc == 2;
            // Address and writeback.
            let (addr, wb) = if ins & 0x0100_0000 != 0 {
                (regs.get(rn).map(|b| b.wrapping_add(u64::from((ins >> 10) & 0xfff) << if v == 1 && opc & 2 != 0 { 4 } else { size })), false)
            } else if ins & 0x0020_0000 == 0 {
                let imm9 = sext(u64::from((ins >> 12) & 0x1ff), 9);
                match (ins >> 10) & 3 {
                    0 | 2 => (regs.get(rn).map(|b| (b as i64).wrapping_add(imm9) as u64), false),
                    1 => (regs.get(rn), true),
                    _ => (regs.get(rn).map(|b| (b as i64).wrapping_add(imm9) as u64), true),
                }
            } else if (ins >> 10) & 3 == 2 {
                // register offset: the index is not known; the base is the table
                (regs.get(rn), false)
            } else {
                // atomics
                (None, false)
            };
            let addr = addr.filter(|_| rn != 31);
            let indexed = ins & 0x0120_0c00 == 0x0020_0800;
            let known_form = ins & 0x0100_0000 != 0 || ins & 0x0020_0000 == 0 || indexed;
            let mut val = None;
            if is_load && !is_prfm {
                if let Some(a) = addr {
                    // With an unknown index this is the table's first entry:
                    // a real one, though not the only one the code may read.
                    val = self.load(pc, a, bytes, emit);
                }
            }
            if wb {
                regs.kill(rn);
            }
            if v == 0 && !is_prfm {
                if !known_form {
                    // atomics and pointer-authenticated loads: Rt (and Rs) written
                    regs.kill(rd);
                    regs.kill((ins >> 16) & 31);
                } else if is_load {
                    match val.filter(|_| bytes == 8 && opc == 1) {
                        Some(p) => regs.set(rd, p),
                        None => regs.kill(rd),
                    }
                }
            }
            return;
        }
        // Load/store pair
        if ins & 0x3a00_0000 == 0x2800_0000 {
            let opc = ins >> 30;
            let v = (ins >> 26) & 1;
            let load = (ins >> 22) & 1 == 1;
            let idx = (ins >> 23) & 3;
            let bytes: u32 = if v == 1 { 4 << opc.min(2) } else if opc == 2 { 8 } else { 4 };
            let rt2 = (ins >> 10) & 31;
            let imm = sext(u64::from((ins >> 15) & 0x7f), 7) * i64::from(bytes);
            let base = regs.get(rn).filter(|_| rn != 31);
            let (mut v1, mut v2) = (None, None);
            if load {
                if let Some(b) = base {
                    let a = if idx == 1 { b } else { (b as i64).wrapping_add(imm) as u64 };
                    v1 = self.load(pc, a, bytes, emit);
                    v2 = self.load(pc, a.wrapping_add(u64::from(bytes)), bytes, emit);
                }
                if v == 0 {
                    let wide = opc == 2;
                    match v1.filter(|_| wide) {
                        Some(p) => regs.set(rd, p),
                        None => regs.kill(rd),
                    }
                    match v2.filter(|_| wide) {
                        Some(p) => regs.set(rt2, p),
                        None => regs.kill(rt2),
                    }
                }
            }
            if idx == 1 || idx == 3 {
                regs.kill(rn);
            }
            return;
        }
        // Load/store exclusive, acquire/release, and the rest of the class
        if ins & 0x0a00_0000 == 0x0800_0000 {
            if (ins >> 26) & 1 == 0 {
                regs.kill(rd);
                regs.kill((ins >> 16) & 31);
                regs.kill((ins >> 10) & 31);
            }
            return;
        }
        // System: MRS writes Rt; hints, barriers, MSR write nothing.
        if ins & 0xfff0_0000 == 0xd530_0000 {
            regs.kill(rd);
            return;
        }
        if ins & 0xffc0_0000 == 0xd500_0000 {
            return;
        }
        // PAC / AUT / XPAC on a register: the address is unchanged.
        if ins & 0xffff_c000 == 0xdac1_0000 {
            return;
        }
        // Data processing (immediate / register / SIMD-to-GP): writes Rd.
        let op0 = (ins >> 25) & 0xf;
        if matches!(op0, 0x8 | 0x9 | 0x5 | 0xd | 0x7 | 0xf) {
            regs.kill(rd);
        }
    }
}

/// The register values our analysis knows just before the instruction at
/// each of `pcs` executes (`None` per unknown register; `None` overall when
/// the address is not in an analysed code region). A diagnostic for
/// comparing against Rizin.
#[doc(hidden)]
pub fn registers_at(bin: &MachOBinary, pcs: &[u64]) -> Vec<Option<Vec<Option<u64>>>> {
    let starts: Vec<u64> = bin.functions.iter().map(|f| f.addr).collect();
    let regions = xrefs::regions(&bin.lc, &starts, bin.data().len());
    let ctx = Ctx::new(bin);
    let mut out = vec![None; pcs.len()];
    let mut by_region: std::collections::BTreeMap<(u64, u64), Vec<usize>> = std::collections::BTreeMap::new();
    for (i, &pc) in pcs.iter().enumerate() {
        let k = regions.partition_point(|r| r.start <= pc);
        let Some(r) = k.checked_sub(1).map(|k| &regions[k]).filter(|r| pc < r.end) else { continue };
        let piece = r.start + (pc - r.start) / MAX_REGION_BYTES * MAX_REGION_BYTES;
        by_region.entry((piece, piece.saturating_add(MAX_REGION_BYTES).min(r.end))).or_default().push(i);
    }
    for ((start, end), idx) in by_region {
        let r = Region { start, end, reset_after_branch: false };
        ctx.sweep_observed(&r, &mut |_, _, _| {}, &mut |at, regs| {
            for &i in &idx {
                if pcs[i] == at {
                    out[i] = Some(regs.0.iter().map(|&v| (v != UNKNOWN).then_some(v)).collect());
                }
            }
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const V: u64 = 0x1_0000_0000;

    fn put(b: &mut [u8], at: usize, bytes: &[u8]) {
        b[at..at + bytes.len()].copy_from_slice(bytes);
    }
    fn put32(b: &mut [u8], at: usize, v: u32) {
        put(b, at, &v.to_le_bytes());
    }
    fn put64(b: &mut [u8], at: usize, v: u64) {
        put(b, at, &v.to_le_bytes());
    }
    fn section(b: &mut [u8], at: usize, name: &str, addr: u64, size: u64, flags: u32) {
        put(b, at, name.as_bytes());
        put(b, at + 16, b"__TEXT");
        put64(b, at + 32, addr);
        put64(b, at + 40, size);
        put32(b, at + 48, (addr - V) as u32);
        put32(b, at + 64, flags);
    }

    fn adrp(rd: u32, pages: u32) -> u32 {
        0x9000_0000 | (pages & 3) << 29 | (pages >> 2) << 5 | rd
    }
    fn add(rd: u32, rn: u32, imm: u32) -> u32 {
        0x9100_0000 | imm << 10 | rn << 5 | rd
    }
    fn ldr(rt: u32, rn: u32, imm: u32) -> u32 {
        0xf940_0000 | (imm / 8) << 10 | rn << 5 | rt
    }
    fn bl(from: u64, to: u64) -> u32 {
        0x9400_0000 | ((to.wrapping_sub(from) as u32) >> 2 & 0x03ff_ffff)
    }
    fn b(from: u64, to: u64) -> u32 {
        0x1400_0000 | ((to.wrapping_sub(from) as u32) >> 2 & 0x03ff_ffff)
    }
    fn adr(rd: u32, off: u32) -> u32 {
        0x1000_0000 | (off & 3) << 29 | (off >> 2 & 0x7_ffff) << 5 | rd
    }
    fn cbz(rt: u32, off: u32) -> u32 {
        0xb400_0000 | (off >> 2 & 0x7_ffff) << 5 | rt
    }
    const RET: u32 = 0xd65f_03c0;

    /// One rwx segment at `V` (file offset = vaddr - V): `__text` at +0x1000,
    /// `__cstring` at +0x1800 ("hello"), `__const` at +0x1900 holding a pointer
    /// to the string.
    fn sample() -> Vec<u8> {
        let mut bytes = vec![0u8; 0x2000];
        let m = &mut bytes[..];
        put32(m, 0, 0xfeed_facf);
        put32(m, 4, 0x0100_000c);
        put32(m, 12, 2);
        put32(m, 16, 1);
        put32(m, 20, 72 + 3 * 80);
        put32(m, 32, 0x19);
        put32(m, 36, 72 + 3 * 80);
        put(m, 40, b"__TEXT");
        put64(m, 56, V);
        put64(m, 64, 0x2000);
        put64(m, 72, 0);
        put64(m, 80, 0x2000);
        put32(m, 88, 7);
        put32(m, 92, 7);
        put32(m, 96, 3);
        section(m, 104, "__text", V + 0x1000, 0x100, 0x8000_0400);
        section(m, 184, "__cstring", V + 0x1800, 0x100, 2);
        section(m, 264, "__const", V + 0x1900, 0x100, 0);
        put(m, 0x1800, b"hello\0");
        put64(m, 0x1900, V + 0x1800);
        let code: Vec<u32> = vec![
            /* 0x1000 */ adrp(8, 0),
            /* 0x1004 */ add(0, 8, 0x800),
            /* 0x1008 */ ldr(1, 8, 0x900),
            /* 0x100c */ bl(V + 0x100c, V + 0x1020),
            /* 0x1010 */ ldr(2, 8, 0x900), // x8 is caller-saved: no longer known
            /* 0x1014 */ adr(3, 0x7ec),
            /* 0x1018 */ b(V + 0x1018, V + 0x1020),
            /* 0x101c */ RET,
            /* 0x1020 */ RET,
            // Two paths reach 0x1038 with different x9: each is reported.
            /* 0x1024 */ cbz(0, 0x10),
            /* 0x1028 */ adrp(9, 0),
            /* 0x102c */ add(9, 9, 0x800),
            /* 0x1030 */ b(V + 0x1030, V + 0x1038),
            /* 0x1034 */ adr(9, 0x8cc),
            /* 0x1038 */ add(10, 9, 0),
            /* 0x103c */ RET,
            // A page-aligned target used at offset 0: the ADRP references it too.
            /* 0x1040 */ adrp(11, 0),
            /* 0x1044 */ ldr(12, 11, 0),
            /* 0x1048 */ RET,
        ];
        for (i, w) in code.iter().enumerate() {
            put32(m, 0x1000 + 4 * i, *w);
        }
        bytes
    }

    fn refs(bin: &MachOBinary, addr: u64) -> Vec<(u64, &'static str)> {
        axtj(bin, addr).iter().map(|x| (x.from - V, x.kind)).collect()
    }

    #[test]
    fn computed_references_and_types() {
        let bin = MachOBinary::from_bytes(sample()).unwrap();
        // The string: adrp+add (from the add), the loaded pointer, adr, and
        // both paths into the join; never the ldr after the call.
        assert_eq!(
            refs(&bin, V + 0x1800),
            [(0x1004, "DATA"), (0x1008, "DATA"), (0x1014, "STRING"), (0x102c, "DATA"), (0x1038, "DATA")]
        );
        // The pointer slot: loaded at 0x1008 only; reached through x9 at the join.
        assert_eq!(refs(&bin, V + 0x1900), [(0x1008, "DATA"), (0x1034, "STRING"), (0x1038, "DATA")]);
        // Calls and jumps.
        assert_eq!(refs(&bin, V + 0x1020), [(0x100c, "CALL"), (0x1018, "CODE")]);
        assert_eq!(refs(&bin, V + 0x1038), [(0x1030, "CODE")]);
        // Page start: the ADRP whose page is used as is, and the load.
        assert_eq!(refs(&bin, V + 0x1000), [(0x1040, "STRING"), (0x1044, "DATA")]);
        // `to` is always the queried address; nothing for unmapped addresses.
        assert!(axtj(&bin, V + 0x1800).iter().all(|x| x.to == V + 0x1800));
        assert!(axtj(&bin, 0).is_empty());
        assert!(axtj(&bin, u64::MAX).is_empty());
    }

    #[test]
    fn bounded_table_reads_every_entry() {
        let mut m = sample();
        // Three more pointers after the one at 0x1900.
        for i in 1..4u64 {
            put64(&mut m, 0x1900 + 8 * i as usize, V + 0x1800 + i);
        }
        let ldr_idx = |rt: u32, rn: u32, rm: u32, option: u32| 0xf860_1800 | rm << 16 | option << 13 | rn << 5 | rt;
        let code: Vec<u32> = vec![
            // Masked index: entries 0 and 1.
            /* 0x1060 */ 0x1200_0001, // and w1, w0, #0x1
            /* 0x1064 */ adrp(9, 0),
            /* 0x1068 */ add(9, 9, 0x900),
            /* 0x106c */ ldr_idx(2, 9, 1, 2), // ldr x2, [x9, w1, uxtw #3]
            /* 0x1070 */ RET,
            // Range-checked index (cmp x0, #2; b.hi): entries 0 to 2, and the
            // block after the read runs once per entry.
            /* 0x1074 */ 0xf100_081f, // cmp x0, #2
            /* 0x1078 */ 0x5400_0000 | 5 << 5 | 8, // b.hi 0x108c
            /* 0x107c */ adrp(9, 0),
            /* 0x1080 */ add(9, 9, 0x900),
            /* 0x1084 */ ldr_idx(2, 9, 0, 3), // ldr x2, [x9, x0, lsl #3]
            /* 0x1088 */ add(3, 2, 0x10),
            /* 0x108c */ RET,
            // Unbounded index: entry 0 only.
            /* 0x1090 */ adrp(9, 0),
            /* 0x1094 */ add(9, 9, 0x900),
            /* 0x1098 */ ldr_idx(2, 9, 0, 3),
            /* 0x109c */ RET,
            // A byte's zero-extension bounds nothing: entry 0 only.
            /* 0x10a0 */ 0x1200_1c01, // and w1, w0, #0xff
            /* 0x10a4 */ adrp(9, 0),
            /* 0x10a8 */ add(9, 9, 0x900),
            /* 0x10ac */ ldr_idx(2, 9, 1, 2),
            /* 0x10b0 */ RET,
        ];
        for (i, w) in code.iter().enumerate() {
            put32(&mut m, 0x1060 + 4 * i, *w);
        }
        let bin = MachOBinary::from_bytes(m).unwrap();
        let from = |a: u64| refs(&bin, V + a).into_iter().map(|r| r.0).filter(|&f| f >= 0x1060).collect::<Vec<_>>();
        assert_eq!(from(0x1900), [0x1068, 0x106c, 0x1080, 0x1084, 0x1094, 0x1098, 0x10a8, 0x10ac]);
        assert_eq!(from(0x1908), [0x106c, 0x1084]);
        assert_eq!(from(0x1910), [0x1084]);
        assert!(from(0x1918).is_empty());
        // Entry 2 holds V+0x1802; the add after the read sees it.
        assert_eq!(from(0x1802), [0x1084]);
        assert_eq!(from(0x1812), [0x1088]);
    }

    #[test]
    fn register_probe() {
        let bin = MachOBinary::from_bytes(sample()).unwrap();
        let r = registers_at(&bin, &[V + 0x1004, V + 0x1010, V + 0x1038, V]);
        assert_eq!(r[0].as_ref().unwrap()[8], Some(V + 0x1000));
        assert_eq!(r[1].as_ref().unwrap()[8], None);
        assert_eq!(r[2].as_ref().unwrap()[9], None, "paths disagree");
        assert!(r[3].is_none(), "not code");
    }

    #[test]
    fn index_is_compact_and_cached() {
        let bin = MachOBinary::from_bytes(sample()).unwrap();
        let t = bin.rz_xrefs();
        assert!(std::ptr::eq(t, bin.rz_xrefs()));
        assert_eq!(t.memory_bytes(), t.len() * 8);
        assert_eq!(t.instructions, 0x40);
    }

    #[test]
    fn packing_rejects_what_does_not_fit() {
        assert_eq!(pack(V, V + 4, V + 4, CALL), None, "from == to");
        assert_eq!(pack(V, V + 2, V + 8, CALL), None, "unaligned");
        assert_eq!(pack(V, V - 4, V + 8, CALL), None, "below the base");
        assert_eq!(pack(V, V + 4, V + (1 << 33), CALL), None, "beyond 4 GiB");
        assert_eq!(pack(V, V + 4, V + 8, DATA), Some(8 << 32 | 4 | DATA));
    }

    #[test]
    fn hostile_variants_do_not_panic() {
        let base = sample();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..3000 {
            let mut b = base.clone();
            for _ in 0..1 + round % 8 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let at = (seed % b.len() as u64) as usize;
                b[at] = (seed >> 32) as u8;
            }
            if round % 5 == 0 {
                b.truncate((seed >> 40) as usize % base.len());
            }
            if let Ok(bin) = MachOBinary::from_bytes(b) {
                for a in [V, V + 0x1000, V + 0x1800, V + 0x1900, 0, u64::MAX] {
                    let _ = axtj(&bin, a);
                }
                let _ = registers_at(&bin, &[V + 0x1000, u64::MAX]);
            }
        }
    }
}
