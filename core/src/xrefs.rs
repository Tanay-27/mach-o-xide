//! One linear arm64 sweep over the code sections that records every reference an
//! instruction *computes*, stored as flat arrays.
//!
//! Register tracking: ADRP/ADR/ADD/SUB/MOV propagate known addresses; any other
//! instruction that writes a general-purpose register forgets it, and calls clobber
//! the caller-saved set. That is what keeps stale pages from turning into false
//! references (the failure mode of whole-program analysers that guess register
//! values across unrelated code). State resets at every function start.
//!
//! Storage: addresses are kept as u32 offsets from the image base, ~13 bytes per
//! reference including the by-target permutation.

use rayon::prelude::*;

use crate::macho::{LoadCommands, Section};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RefKind {
    /// BL
    Call = 0,
    /// B to a target outside the current function (tail call / stub jump)
    TailCall = 1,
    /// ADR, or ADRP+ADD: an address materialised in a register
    Addr = 2,
    /// Load from a computed address (LDR [Xn, #imm] / LDR literal)
    Load = 3,
    /// Store to a computed address
    Store = 4,
}

impl RefKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RefKind::Call => "call",
            RefKind::TailCall => "tailcall",
            RefKind::Addr => "addr",
            RefKind::Load => "load",
            RefKind::Store => "store",
        }
    }
    fn from_u8(v: u8) -> RefKind {
        match v {
            0 => RefKind::Call,
            1 => RefKind::TailCall,
            2 => RefKind::Addr,
            3 => RefKind::Load,
            _ => RefKind::Store,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ref {
    pub from: u64,
    pub to: u64,
    pub kind: RefKind,
}

/// A code range swept with fresh register state.
#[derive(Debug, Clone, Copy)]
pub struct Region {
    pub start: u64,
    pub end: u64,
    /// Forget everything after BR/RET (stub sections: each stub is independent).
    pub reset_after_branch: bool,
}

#[derive(Debug, Default)]
pub struct RefIndex {
    base: u64,
    from: Vec<u32>,
    to: Vec<u32>,
    kind: Vec<u8>,
    /// Indices into the arrays above, sorted by (to, from).
    by_to: Vec<u32>,
    pub instructions: u64,
}

impl RefIndex {
    pub fn len(&self) -> usize {
        self.from.len()
    }
    pub fn is_empty(&self) -> bool {
        self.from.is_empty()
    }
    pub fn memory_bytes(&self) -> usize {
        self.from.capacity() * 4 + self.to.capacity() * 4 + self.kind.capacity() + self.by_to.capacity() * 4
    }

    fn at(&self, i: usize) -> Ref {
        Ref {
            from: self.base + u64::from(self.from[i]),
            to: self.base + u64::from(self.to[i]),
            kind: RefKind::from_u8(self.kind[i]),
        }
    }

    /// Every reference whose target is exactly `addr`.
    pub fn to(&self, addr: u64) -> Vec<Ref> {
        self.to_range(addr, addr.saturating_add(1))
    }

    /// Every reference whose target lies in [lo, hi).
    pub fn to_range(&self, lo: u64, hi: u64) -> Vec<Ref> {
        if hi <= lo {
            return Vec::new();
        }
        let (Some(lo), Some(hi)) = (self.rel(lo), self.rel_end(hi)) else { return Vec::new() };
        let first = self.by_to.partition_point(|&i| self.to[i as usize] < lo);
        let last = self.by_to.partition_point(|&i| self.to[i as usize] < hi);
        self.by_to[first..last].iter().map(|&i| self.at(i as usize)).collect()
    }

    /// Every reference made by an instruction in [lo, hi). Sorted by `from`.
    pub fn from_range(&self, lo: u64, hi: u64) -> Vec<Ref> {
        if hi <= lo {
            return Vec::new();
        }
        let (Some(lo), Some(hi)) = (self.rel(lo), self.rel_end(hi)) else { return Vec::new() };
        let first = self.from.partition_point(|&f| f < lo);
        let last = self.from.partition_point(|&f| f < hi);
        (first..last).map(|i| self.at(i)).collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = Ref> + '_ {
        (0..self.len()).map(|i| self.at(i))
    }

    fn rel(&self, a: u64) -> Option<u32> {
        let d = a.saturating_sub(self.base);
        u32::try_from(d).ok().or(Some(u32::MAX))
    }
    fn rel_end(&self, a: u64) -> Option<u32> {
        if a <= self.base {
            return Some(0);
        }
        Some(u32::try_from(a - self.base).unwrap_or(u32::MAX))
    }
}

#[inline]
fn sext(v: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((v << shift) as i64) >> shift
}

struct Regs([u64; 32]);
const UNKNOWN: u64 = u64::MAX;

impl Regs {
    fn reset(&mut self) {
        self.0 = [UNKNOWN; 32];
    }
    #[inline]
    fn kill(&mut self, r: u32) {
        if r < 31 {
            self.0[r as usize] = UNKNOWN;
        }
    }
    #[inline]
    fn get(&self, r: u32) -> Option<u64> {
        if r >= 31 {
            return None; // SP / ZR: never an address we track
        }
        let v = self.0[r as usize];
        (v != UNKNOWN).then_some(v)
    }
    #[inline]
    fn set(&mut self, r: u32, v: u64) {
        if r < 31 {
            self.0[r as usize] = v;
        }
    }
    fn clobber_call(&mut self) {
        for r in 0..=18 {
            self.0[r] = UNKNOWN;
        }
        self.0[30] = UNKNOWN;
    }
}

/// Sweep one region. `code` is the region's bytes; `pc0` its first address.
fn sweep_region(code: &[u8], region: Region, out: &mut Vec<Ref>) -> u64 {
    let mut regs = Regs([UNKNOWN; 32]);
    let n = code.len() / 4;
    let pc0 = region.start;
    for k in 0..n {
        let pc = pc0 + (k as u64) * 4;
        let ins = u32::from_le_bytes([code[k * 4], code[k * 4 + 1], code[k * 4 + 2], code[k * 4 + 3]]);
        let rd = ins & 31;
        let rn = (ins >> 5) & 31;

        // ADRP
        if ins & 0x9f00_0000 == 0x9000_0000 {
            let imm = sext(u64::from(((ins >> 5) & 0x7_ffff) << 2 | ((ins >> 29) & 3)), 21);
            regs.set(rd, ((pc & !0xfff) as i64).wrapping_add(imm << 12) as u64);
            continue;
        }
        // ADR
        if ins & 0x9f00_0000 == 0x1000_0000 {
            let imm = sext(u64::from(((ins >> 5) & 0x7_ffff) << 2 | ((ins >> 29) & 3)), 21);
            let t = (pc as i64).wrapping_add(imm) as u64;
            regs.set(rd, t);
            out.push(Ref { from: pc, to: t, kind: RefKind::Addr });
            continue;
        }
        // ADD (immediate), 64-bit
        if ins & 0xff80_0000 == 0x9100_0000 {
            let mut imm = u64::from((ins >> 10) & 0xfff);
            if (ins >> 22) & 1 == 1 {
                imm <<= 12;
            }
            match regs.get(rn) {
                Some(v) => {
                    let t = v.wrapping_add(imm);
                    regs.set(rd, t);
                    out.push(Ref { from: pc, to: t, kind: RefKind::Addr });
                }
                None => regs.kill(rd),
            }
            continue;
        }
        // SUB (immediate), 64-bit: propagate, do not record
        if ins & 0xff80_0000 == 0xd100_0000 {
            let mut imm = u64::from((ins >> 10) & 0xfff);
            if (ins >> 22) & 1 == 1 {
                imm <<= 12;
            }
            match regs.get(rn) {
                Some(v) => regs.set(rd, v.wrapping_sub(imm)),
                None => regs.kill(rd),
            }
            continue;
        }
        // MOV Xd, Xm (ORR Xd, XZR, Xm)
        if ins & 0xffe0_ffe0 == 0xaa00_03e0 {
            let rm = (ins >> 16) & 31;
            match regs.get(rm) {
                Some(v) => regs.set(rd, v),
                None => regs.kill(rd),
            }
            continue;
        }
        // BL
        if ins & 0xfc00_0000 == 0x9400_0000 {
            let t = (pc as i64).wrapping_add(sext(u64::from(ins & 0x03ff_ffff), 26) << 2) as u64;
            out.push(Ref { from: pc, to: t, kind: RefKind::Call });
            regs.clobber_call();
            continue;
        }
        // B
        if ins & 0xfc00_0000 == 0x1400_0000 {
            let t = (pc as i64).wrapping_add(sext(u64::from(ins & 0x03ff_ffff), 26) << 2) as u64;
            if t < region.start || t >= region.end {
                out.push(Ref { from: pc, to: t, kind: RefKind::TailCall });
            }
            if region.reset_after_branch {
                regs.reset();
            }
            continue;
        }
        // Unconditional branch (register): BR / BLR / RET and their PAC forms
        if ins & 0xfe00_0000 == 0xd600_0000 {
            let opc = (ins >> 21) & 0xf;
            if opc == 1 {
                regs.clobber_call(); // BLR*
            } else if region.reset_after_branch {
                regs.reset();
            }
            continue;
        }
        // LDR (literal)
        if ins & 0x3b00_0000 == 0x1800_0000 {
            let t = (pc as i64).wrapping_add(sext(u64::from((ins >> 5) & 0x7_ffff), 19) << 2) as u64;
            out.push(Ref { from: pc, to: t, kind: RefKind::Load });
            if (ins >> 26) & 1 == 0 {
                regs.kill(rd);
            }
            continue;
        }
        // Load/store register (unsigned immediate)
        if ins & 0x3b00_0000 == 0x3900_0000 {
            let size = ins >> 30;
            let v = (ins >> 26) & 1;
            let opc = (ins >> 22) & 3;
            let scale = if v == 1 && opc & 2 != 0 { 4 } else { size };
            let is_load = if v == 1 { opc & 1 == 1 } else { opc != 0 };
            let is_prfm = v == 0 && size == 3 && opc == 2;
            if let Some(base) = regs.get(rn) {
                let t = base.wrapping_add(u64::from((ins >> 10) & 0xfff) << scale);
                out.push(Ref { from: pc, to: t, kind: if is_load { RefKind::Load } else { RefKind::Store } });
            }
            if is_load && v == 0 && !is_prfm {
                regs.kill(rd);
            }
            continue;
        }
        // Load/store pair
        if ins & 0x3a00_0000 == 0x2800_0000 {
            let load = (ins >> 22) & 1 == 1;
            let v = (ins >> 26) & 1;
            if load && v == 0 {
                regs.kill(rd);
                regs.kill((ins >> 10) & 31);
            }
            let idx = (ins >> 23) & 3;
            if idx == 1 || idx == 3 {
                regs.kill(rn); // writeback
            }
            continue;
        }
        // Any other load/store: forget the destination (and writeback base)
        if ins & 0x0a00_0000 == 0x0800_0000 {
            if (ins >> 26) & 1 == 0 {
                regs.kill(rd);
                regs.kill((ins >> 16) & 31); // exclusives' status register
            }
            if ins & 0x3b20_0000 == 0x3800_0000 && matches!((ins >> 10) & 3, 1 | 3) {
                regs.kill(rn);
            }
            continue;
        }
        // System: MRS writes Rt
        if ins & 0xfff0_0000 == 0xd530_0000 {
            regs.kill(rd);
            continue;
        }
        if ins & 0xffc0_0000 == 0xd500_0000 {
            continue; // hints, barriers, MSR
        }
        // Data processing (immediate / register / SIMD-to-GP): writes Rd
        let op0 = (ins >> 25) & 0xf;
        if matches!(op0, 0x8 | 0x9 | 0x5 | 0xd | 0x7 | 0xf) {
            regs.kill(rd);
        }
    }
    n as u64
}

/// Regions to sweep: functions inside __text (from `function_starts`, which must
/// be sorted), and every other code section as one region with per-stub resets.
pub fn regions(lc: &LoadCommands, function_starts: &[u64], file_len: usize) -> Vec<Region> {
    let mut out = Vec::new();
    for s in lc.sections.iter().filter(|s| s.has_code() && !s.is_zerofill() && s.size > 0) {
        let end = s.addr.saturating_add(s.backed_len(file_len));
        if end <= s.addr {
            continue;
        }
        let lo = function_starts.partition_point(|&a| a < s.addr);
        let hi = function_starts.partition_point(|&a| a < end);
        let starts = &function_starts[lo..hi];
        if starts.is_empty() || is_stub_section(s) {
            out.push(Region { start: s.addr, end, reset_after_branch: true });
            continue;
        }
        if starts[0] > s.addr {
            out.push(Region { start: s.addr, end: starts[0], reset_after_branch: false });
        }
        for (i, &st) in starts.iter().enumerate() {
            let e = starts.get(i + 1).copied().unwrap_or(end);
            if e > st {
                out.push(Region { start: st, end: e, reset_after_branch: false });
            }
        }
    }
    out.sort_unstable_by_key(|r| r.start);
    out
}

fn is_stub_section(s: &Section) -> bool {
    matches!(s.sectname.as_str(), "__stubs" | "__auth_stubs" | "__objc_stubs" | "__stub_helper")
}

/// Sweep all regions in parallel and build the index.
pub fn build(b: &[u8], lc: &LoadCommands, regions: &[Region]) -> RefIndex {
    let base = lc.image_base();
    let chunk = (regions.len() / (rayon::current_num_threads() * 8)).max(256);
    let parts: Vec<(Vec<Ref>, u64)> = regions
        .par_chunks(chunk)
        .map(|rs| {
            let mut v = Vec::new();
            let mut insns = 0;
            for r in rs {
                let Some(off) = lc.vm_to_off(r.start) else { continue };
                if lc.is_encrypted_offset(off) {
                    continue;
                }
                let Some(code) = crate::reader::slice(b, off, r.end - r.start) else { continue };
                insns += sweep_region(code, *r, &mut v);
            }
            (v, insns)
        })
        .collect();

    let total: usize = parts.iter().map(|p| p.0.len()).sum();
    let mut idx = RefIndex { base, ..Default::default() };
    idx.from.reserve_exact(total);
    idx.to.reserve_exact(total);
    idx.kind.reserve_exact(total);
    for (refs, insns) in parts {
        idx.instructions += insns;
        for r in refs {
            // Keep only targets inside the image's 4 GiB window.
            let (Some(f), Some(t)) = (r.from.checked_sub(base), r.to.checked_sub(base)) else { continue };
            let (Ok(f), Ok(t)) = (u32::try_from(f), u32::try_from(t)) else { continue };
            if lc.segment_index_at(r.to).is_none() {
                continue; // not a mapped address: arithmetic, not a reference
            }
            idx.from.push(f);
            idx.to.push(t);
            idx.kind.push(r.kind as u8);
        }
    }
    let mut by_to: Vec<u32> = (0..idx.from.len() as u32).collect();
    by_to.par_sort_unstable_by_key(|&i| (idx.to[i as usize], idx.from[i as usize]));
    idx.by_to = by_to;
    idx
}

// ---------------------------------------------------------------------------
// Control flow (per function, on demand)

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicBlock {
    pub start: u64,
    pub end: u64,
    /// Taken branch target, or the fall-through successor of a non-branch block.
    pub jump: Option<u64>,
    /// Not-taken successor of a conditional branch.
    pub fail: Option<u64>,
    pub ninstr: u32,
}

fn cond_target(ins: u32, pc: u64) -> Option<u64> {
    if ins & 0xff00_0010 == 0x5400_0000 {
        return Some((pc as i64).wrapping_add(sext(u64::from((ins >> 5) & 0x7_ffff), 19) << 2) as u64);
    }
    if ins & 0x7e00_0000 == 0x3400_0000 {
        return Some((pc as i64).wrapping_add(sext(u64::from((ins >> 5) & 0x7_ffff), 19) << 2) as u64);
    }
    if ins & 0x7e00_0000 == 0x3600_0000 {
        return Some((pc as i64).wrapping_add(sext(u64::from((ins >> 5) & 0x3fff), 14) << 2) as u64);
    }
    None
}

/// BRK / HLT / UDF: traps end a block with no successor.
fn is_trap(ins: u32) -> bool {
    ins & 0xffe0_001f == 0xd420_0000 || ins & 0xffe0_001f == 0xd440_0000 || ins & 0xffff_0000 == 0
}

/// Basic blocks of the function occupying [start, end).
///
/// Block semantics follow Rizin's so complexity scores line up (measured against
/// Rizin `aaa` on real frameworks):
/// - BR/RET and traps (BRK/UDF/HLT) end a block with no successor;
/// - a branch out of the function is an exit when it lands on an import stub
///   (`is_function`), otherwise it keeps its target as an edge (even into
///   another in-image function);
/// - every other block falls through to the next address, even past the end of
///   the function (calls are never treated as no-return).
pub fn basic_blocks(code: &[u8], start: u64, end: u64, is_function: &dyn Fn(u64) -> bool) -> Vec<BasicBlock> {
    let n = (code.len() / 4).min(((end.saturating_sub(start)) / 4) as usize);
    if n == 0 {
        return Vec::new();
    }
    // Only whole instructions belong to the function.
    let end = start + (n as u64) * 4;
    let ins_at = |k: usize| u32::from_le_bytes([code[k * 4], code[k * 4 + 1], code[k * 4 + 2], code[k * 4 + 3]]);
    let inside = |a: u64| a >= start && a < end && (a - start) % 4 == 0;
    let is_ret_or_br = |ins: u32| ins & 0xfe00_0000 == 0xd600_0000 && (ins >> 21) & 0xf != 1;
    let outside_edge = |t: u64| if inside(t) { Some(t) } else if is_function(t) { None } else { Some(t) };
    let mut leaders = vec![start];
    for k in 0..n {
        let pc = start + (k as u64) * 4;
        let ins = ins_at(k);
        let next = pc + 4;
        if let Some(t) = cond_target(ins, pc) {
            if inside(t) {
                leaders.push(t);
            }
            leaders.push(next);
        } else if ins & 0xfc00_0000 == 0x1400_0000 {
            let t = (pc as i64).wrapping_add(sext(u64::from(ins & 0x03ff_ffff), 26) << 2) as u64;
            if inside(t) {
                leaders.push(t);
            }
            leaders.push(next);
        } else if is_ret_or_br(ins) || is_trap(ins) {
            leaders.push(next);
        }
    }
    leaders.retain(|&a| a < end);
    leaders.sort_unstable();
    leaders.dedup();
    let mut blocks = Vec::with_capacity(leaders.len());
    for (i, &bs) in leaders.iter().enumerate() {
        let be = leaders.get(i + 1).copied().unwrap_or(end);
        let last = ((be - 4 - start) / 4) as usize;
        let ins = ins_at(last);
        let lpc = be - 4;
        let (mut jump, mut fail) = (None, None);
        if let Some(t) = cond_target(ins, lpc) {
            jump = outside_edge(t);
            fail = Some(be);
        } else if ins & 0xfc00_0000 == 0x1400_0000 {
            jump = outside_edge((lpc as i64).wrapping_add(sext(u64::from(ins & 0x03ff_ffff), 26) << 2) as u64);
        } else if is_ret_or_br(ins) || is_trap(ins) {
            // no successor (jump tables are not resolved)
        } else {
            jump = Some(be);
        }
        blocks.push(BasicBlock { start: bs, end: be, jump, fail, ninstr: ((be - bs) / 4) as u32 });
    }
    blocks
}

/// Cyclomatic complexity as Rizin computes it: E - N + 2P, where P counts exit
/// blocks (no successor).
pub fn cyclomatic(blocks: &[BasicBlock]) -> u32 {
    let edges: i64 = blocks.iter().map(|b| b.jump.is_some() as i64 + b.fail.is_some() as i64).sum();
    let exits = blocks.iter().filter(|b| b.jump.is_none() && b.fail.is_none()).count() as i64;
    (edges - blocks.len() as i64 + 2 * exits).max(0) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn adrp_add_ref_and_invalidation() {
        // 0x1000: adrp x8, #0x5000 (page delta +4 from 0x1000 page)
        // 0x1004: add  x8, x8, #0x10       -> ref to 0x5010
        // 0x1008: ldr  x8, [x0]            -> kills x8
        // 0x100c: add  x8, x8, #0x20       -> unknown base, no ref
        let code = enc(&[
            0x9000_0000 | (1 << 5) | 8, // adrp x8, +4 pages (immhi=1, immlo=0)
            0x9100_4108,                // add x8, x8, #0x10
            0xf940_0008,                // ldr x8, [x0]
            0x9100_8108,                // add x8, x8, #0x20
        ]);
        let mut out = Vec::new();
        sweep_region(&code, Region { start: 0x1000, end: 0x1010, reset_after_branch: false }, &mut out);
        assert_eq!(out, vec![Ref { from: 0x1004, to: 0x5010, kind: RefKind::Addr }]);
    }

    #[test]
    fn bl_and_tailcall() {
        let code = enc(&[
            0x9400_0010, // bl +0x40
            0x1400_0001, // b +4 (inside region: not recorded)
            0x1400_0100, // b +0x400 (outside: tail call)
        ]);
        let mut out = Vec::new();
        sweep_region(&code, Region { start: 0x2000, end: 0x200c, reset_after_branch: false }, &mut out);
        assert_eq!(
            out,
            vec![
                Ref { from: 0x2000, to: 0x2040, kind: RefKind::Call },
                Ref { from: 0x2008, to: 0x2408, kind: RefKind::TailCall },
            ]
        );
    }

    #[test]
    fn short_or_ragged_functions_do_not_panic() {
        assert!(basic_blocks(&[0, 0], 0x100, 0x102, &|_| false).is_empty());
        let b = basic_blocks(&enc(&[0xd65f_03c0, 0]), 0x100, 0x106, &|_| false);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].end, 0x104);
        let idx = RefIndex::default();
        assert!(idx.to_range(10, 5).is_empty());
        assert!(idx.from_range(u64::MAX, 0).is_empty());
    }

    #[test]
    fn blocks_and_cc() {
        // 0: cbz x0, +8 ; 4: mov ; 8: ret
        let code = enc(&[0xb400_0040, 0xaa01_03e0, 0xd65f_03c0]);
        let b = basic_blocks(&code, 0x100, 0x10c, &|_| false);
        assert_eq!(b.len(), 3);
        assert_eq!(b[0].jump, Some(0x108));
        assert_eq!(b[0].fail, Some(0x104));
        assert_eq!(b[1].jump, Some(0x108));
        // E=3, N=3, P=1 -> 2
        assert_eq!(cyclomatic(&b), 2);
    }

    #[test]
    fn tail_jumps_and_traps() {
        // 0: cbz x0, +8 ; 4: b <known function> ; 8: brk #1
        let code = enc(&[0xb400_0040, 0x1400_0100, 0xd420_0020]);
        let b = basic_blocks(&code, 0x100, 0x10c, &|t| t == 0x504);
        assert_eq!(b.len(), 3);
        assert_eq!((b[0].jump, b[0].fail), (Some(0x108), Some(0x104)));
        assert_eq!((b[1].jump, b[1].fail), (None, None), "tail call to a function is an exit");
        assert_eq!((b[2].jump, b[2].fail), (None, None), "trap");
        // E=2, N=3, P=2 -> 3
        assert_eq!(cyclomatic(&b), 3);
        // Unknown target keeps the edge.
        let b = basic_blocks(&code, 0x100, 0x10c, &|_| false);
        assert_eq!(b[1].jump, Some(0x504));
    }
}
