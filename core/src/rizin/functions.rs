//! `aflj` / `afij`: the function list Rizin's `aaa` produces for an arm64
//! Mach-O, named and measured as Rizin does.
//!
//! Which functions, in `aaa`'s order:
//! - `aa`: the entry point, every symbol (import stubs and
//!   `LC_FUNCTION_STARTS` included), main and the constructors;
//! - `aac`: every BL target, unless every call to it comes from inside the
//!   function that already contains it;
//! - `aap`: every function prelude (`pacibsp`, `str x, [sp, #-n]!`,
//!   `sub sp, sp, #n`, `stp x, x, [sp, #-n]!`) not inside a function yet,
//!   in segments under 20 MB;
//! - plus the functions our own index knows (exports, Objective-C method
//!   implementations), which are real functions Rizin may miss.
//!
//! Names follow `__core_analysis_fcn` ([`super::fcn_cfg::Naming`]): the
//! class method or flag at the entry, renamed after the flag (or
//! `fcn.<addr>`) unless analysis ended on an indirect branch; `entry0` for
//! the entry point. Type `sym` for `aa` functions named `sym.*`/`main*`
//! (Rizin retypes those at the end of `aa`), else `fcn`.
//!
//! Metrics come from Rizin's own block analysis ([`super::fcn_cfg`]): `size`
//! is `maxbound - minbound`, `realsz` the sum of block sizes,
//! `cc = E - N + 2P`. No function is noreturn: with production's settings
//! Rizin's type database marks none so on arm64 Mach-O (every golden agrees),
//! so calls never end a block and nothing is chopped.
//!
//! Deliberate deviations (quality over bug-compatibility):
//! - No functions outside code sections. Rizin analyses whole executable
//!   *segments*, so data in `__TEXT` (`__const`, `__cstring`, Swift metadata,
//!   `__gcc_except_tab`, …) becomes "functions" wherever a symbol, a
//!   prelude-looking word, a BL-looking word or a pointer-looking value
//!   (`aav.*`) lands, and strings referenced as data get `str.*` functions.
//!   None of these are code, so none are listed, and only BL instructions
//!   and preludes inside code sections (4-byte aligned) count.
//! - The `__stub_helper` lazy-binding trampolines, which Rizin only finds
//!   through data pointers to them, are not listed either.
//! - Rizin's result depends on the order it creates functions in (a block
//!   reached first by one function stays with it); we compute the
//!   order-independent end state, where a function owns what its entry
//!   reaches without crossing another function's entry.
//! - Functions Rizin only finds by emulating code (`aaa`'s ESIL pass turns
//!   the computed target of a `br`/`blr` into a function: switch-table
//!   cases, and the dispatch targets of obfuscated code) are not listed:
//!   they are blocks inside other functions, not functions.
//! - Where Rizin's result depends on which of two functions it analysed
//!   first (the first `__stubs` entry swallowed by the function before it,
//!   say), we give the order-independent answer.
//! - Objective-C methods Rizin skips (it reads no classes from some
//!   binaries) are still listed, as `method.<class>.<selector>`.
//! - `nargs` is 0: Rizin derives it from type propagation, not reproduced.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::AtomicI64;

use rayon::prelude::*;
use yaxpeax_arm::armv8::a64::InstDecoder;

use super::fcn_cfg::{self, Block, Code, Ctx, Naming};
use super::fcn_flags::{self, Flags};
use crate::binary::MachOBinary;
use crate::macho::Section;

/// `analysis.prelude.limit`: `aap` skips executable maps this large.
const PRELUDE_LIMIT: u64 = 20 * 1024 * 1024;

/// One `aflj` / `afij` record (the fields we compute faithfully).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RzFunction {
    pub offset: u64,
    pub name: String,
    /// `maxbound - minbound`.
    pub size: u64,
    /// Sum of the block sizes.
    pub realsz: u64,
    pub noreturn: bool,
    /// Cyclomatic complexity `E - N + 2P` (Rizin computes it in `ut32` and
    /// prints it as `int`, so it can be negative).
    pub cc: i32,
    pub loops: u32,
    pub bits: u32,
    /// Rizin's `type`: `"sym"` or `"fcn"`.
    pub type_: &'static str,
    pub nbbs: u32,
    pub edges: u32,
    pub ebbs: u32,
    pub nargs: u32,
    pub minbound: u64,
    pub maxbound: u64,
}

fn is_code(s: &Section) -> bool {
    s.has_code() && !s.is_zerofill() && s.size > 0 && s.sectname != "__stub_helper"
}

/// Code sections as sorted `[start, end)` ranges.
struct CodeRanges(Vec<(u64, u64)>);

impl CodeRanges {
    fn contains(&self, a: u64) -> bool {
        let i = self.0.partition_point(|r| r.0 <= a);
        i > 0 && a < self.0[i - 1].1
    }
}

/// Every BL instruction in a code section (`aac`): `(site, target)` for
/// targets in a code section whose first word is not zero and that `keep`
/// accepts.
fn bl_calls(code: &Code, ranges: &CodeRanges, keep: impl Fn(u64) -> bool + Sync) -> Vec<(u64, u64)> {
    let mut chunks: Vec<(u64, u64)> = Vec::new();
    for &(lo, hi) in &ranges.0 {
        let mut a = (lo + 3) & !3;
        while a < hi {
            let e = hi.min(a.saturating_add(1 << 20));
            chunks.push((a, e));
            a = e;
        }
    }
    chunks
        .par_iter()
        .flat_map_iter(|&(lo, hi)| {
            (lo..hi).step_by(4).filter_map(move |pc| {
                let ins = code.word(pc);
                if ins & 0xfc00_0000 != 0x9400_0000 {
                    return None;
                }
                let imm = ((u64::from(ins & 0x03ff_ffff) << 38) as i64) >> 36;
                Some((pc, (pc as i64).wrapping_add(imm) as u64))
            })
        })
        .filter(|&(_, t)| ranges.contains(t) && code.exec(t) && code.word(t) != 0 && keep(t))
        .collect()
}

/// Union of address ranges, for "is this address inside some function yet".
#[derive(Default)]
struct Coverage(BTreeMap<u64, u64>);

impl Coverage {
    fn contains(&self, a: u64) -> bool {
        self.0.range(..=a).next_back().is_some_and(|(_, &e)| a < e)
    }

    fn add(&mut self, mut s: u64, mut e: u64) {
        if let Some((&ps, &pe)) = self.0.range(..=s).next_back() {
            if pe >= s {
                s = ps;
                e = e.max(pe);
            }
        }
        let overl: Vec<u64> = self.0.range(s..=e).map(|(&k, _)| k).collect();
        for k in overl {
            if let Some(ke) = self.0.remove(&k) {
                e = e.max(ke);
            }
        }
        self.0.insert(s, e);
    }
}

/// One analysed function before naming.
struct Func {
    /// The address analysis started at (before NOP skipping).
    raw: u64,
    /// The entry after skipping leading NOPs.
    addr: u64,
    /// Its blocks, in the build's [`Store`].
    span: Span,
    naming: Naming,
    /// Created by `aa` (so `sym.*` names get type `sym`).
    from_aa: bool,
    /// Created by `aap` with other functions' blocks in the way; its blocks
    /// are kept, as they cannot be rebuilt in isolation.
    stored: bool,
}

/// A block as the build keeps it (32 bytes instead of 40). Blocks are split
/// at 63K, so the size fits; a larger one would be clamped, never wrapped.
#[derive(Debug, Clone, Copy)]
struct Packed {
    start: u64,
    jump: u64,
    fail: u64,
    size: u32,
    cases: u32,
}

impl Packed {
    fn new(b: &Block) -> Packed {
        let size = u32::try_from(b.end.saturating_sub(b.start)).unwrap_or(u32::MAX);
        Packed { start: b.start, jump: b.jump, fail: b.fail, size, cases: b.cases }
    }

    fn end(&self) -> u64 {
        self.start.saturating_add(u64::from(self.size))
    }

    fn block(&self) -> Block {
        Block { start: self.start, end: self.end(), jump: self.jump, fail: self.fail, cases: self.cases }
    }
}

/// Where a function's blocks are in the [`Store`].
#[derive(Debug, Clone, Copy, Default)]
struct Span {
    seg: u32,
    start: u32,
    len: u32,
}

/// The blocks of every function the build analyses, in a few large
/// segments rather than one allocation per function.
#[derive(Default)]
struct Store {
    segs: Vec<Vec<Packed>>,
    /// Whether `push` may append to the last segment.
    open: bool,
}

impl Store {
    fn blocks(&self, s: Span) -> &[Packed] {
        let start = s.start as usize;
        self.segs.get(s.seg as usize).and_then(|v| v.get(start..start + s.len as usize)).unwrap_or(&[])
    }

    /// Appends one function's blocks.
    fn push(&mut self, blocks: &[Block]) -> Span {
        let n = blocks.len().min(u32::MAX as usize);
        let fits = |v: &Vec<Packed>| u32::try_from(v.len() + n).is_ok();
        if !self.open || !self.segs.last().is_some_and(fits) {
            self.segs.push(Vec::new());
            self.open = true;
        }
        let seg = self.segs.len() - 1;
        let v = &mut self.segs[seg];
        let start = v.len() as u32;
        v.extend(blocks[..n].iter().map(Packed::new));
        Span { seg: seg as u32, start, len: n as u32 }
    }

    /// Adds segments built elsewhere; the index the first one gets.
    fn append(&mut self, segs: Vec<Vec<Packed>>) -> u32 {
        let base = self.segs.len() as u32;
        self.segs.extend(segs);
        self.open = false;
        base
    }
}

/// Compact, indexed `aflj` result: build once, query many times.
pub struct FunctionTable {
    rows: Vec<Row>,
    names: String,
    /// Row indices sorted by name (then index).
    by_name: Vec<u32>,
    /// `max(offset + size)` over rows `0..=i`.
    prefix_end: Vec<u64>,
    /// Rows sorted by minbound with prefix max of maxbound (for `afij`).
    by_min: Vec<u32>,
    by_min_prefix_max: Vec<u64>,
    /// Blocks of the wide functions (bounds over [`WIDE_SPAN`], which
    /// `by_min` leaves out), as `(start, end, row)` sorted, with the running
    /// maximum of `end`.
    wide: Vec<(u64, u64, u32)>,
    wide_prefix_end: Vec<u64>,
    model: Model,
}

/// Functions whose bounds span more than this (a block far from the rest)
/// are looked up by their blocks rather than their bounds: they would
/// otherwise make every bounds query near them scan and re-analyse
/// everything in between.
const WIDE_SPAN: u64 = 1 << 18;

/// One function (64 bytes on 64-bit targets). Its name runs from `name_start` to the next
/// row's (names are stored in row order); where analysis started is in
/// `Model::raws` when it is not `offset`.
#[derive(Debug, Clone, Copy)]
struct Row {
    offset: u64,
    realsz: u64,
    minbound: u64,
    maxbound: u64,
    name_start: usize,
    cc: i32,
    loops: u32,
    nbbs: u32,
    edges: u32,
    ebbs: u32,
    sym: bool,
}

/// The analysis inputs needed to rebuild a function's blocks on demand.
struct Model {
    entries: Vec<u64>,
    imports: Vec<fcn_cfg::Import>,
    order: Vec<(u64, u32)>,
    /// Final blocks of functions that cannot be rebuilt in isolation.
    stored: HashMap<u64, Vec<Block>>,
    /// `(offset, start)` of the functions whose analysis started before
    /// their offset (NOP skipping), sorted.
    raws: Vec<(u64, u64)>,
}

impl Model {
    fn ctx<'a>(&'a self, code: &'a Code<'a>, budget: &'a AtomicI64) -> Ctx<'a> {
        Ctx {
            code,
            entries: &self.entries,
            imports: &self.imports,
            order: &self.order,
            block_at: None,
            covered: None,
            budget,
            decoder: InstDecoder::default(),
        }
    }

    /// Where analysis of the function at `offset` started.
    fn raw(&self, offset: u64) -> u64 {
        self.raws.binary_search_by_key(&offset, |p| p.0).map_or(offset, |i| self.raws[i].1)
    }

    /// The final blocks of the function at `offset`.
    fn blocks(&self, code: &Code, offset: u64) -> Vec<Block> {
        if let Some(b) = self.stored.get(&offset) {
            return b.clone();
        }
        let raw = self.raw(offset);
        let budget = AtomicI64::new(i64::MAX);
        let ctx = self.ctx(code, &budget);
        match fcn_cfg::analyse(&ctx, raw) {
            Some(a) => a.cfg.blocks,
            None => Vec::new(),
        }
    }
}

impl FunctionTable {
    pub fn build(bin: &MachOBinary) -> FunctionTable {
        let lc = &bin.lc;
        let code = Code::new(bin.data(), lc);
        let mut flags = fcn_flags::build(bin);
        let mut ranges: Vec<(u64, u64)> =
            lc.sections
                .iter()
                .filter(|s| is_code(s))
                // Only bytes the file backs can be code; this also bounds all
                // the work below by the file size, whatever the headers say.
                .map(|s| (s.addr, s.addr.saturating_add(s.backed_len(bin.data().len()))))
                .filter(|r| r.0 < r.1)
                .collect();
        ranges.sort_unstable();
        // Overlapping sections (hostile headers) are scanned once.
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for (lo, hi) in ranges {
            match merged.last_mut() {
                Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
                _ => merged.push((lo, hi)),
            }
        }
        let ranges = CodeRanges(merged);
        // Generous bound on total work: every instruction of every code
        // section many times over. Real binaries use about one pass.
        let words: u64 = ranges.0.iter().map(|&(lo, hi)| (hi - lo) / 4).sum();
        let budget = AtomicI64::new(i64::try_from(words.saturating_mul(16).saturating_add(1 << 22)).unwrap_or(i64::MAX));
        // Import stubs that start with a NOP (older linkers emit
        // `nop; ldr x16, =ptr; br x16`) become functions one instruction
        // in, and renaming the function moves its `sym.imp.*` flag there
        // when `aa` reaches the stub's symbol: functions analysed before
        // see the flag at the stub, later ones at the shifted address.
        let order = std::mem::take(&mut flags.order);
        let plain = Ctx {
            code: &code,
            entries: &[],
            imports: &[],
            order: &[],
            block_at: None,
            covered: None,
            budget: &budget,
            decoder: InstDecoder::default(),
        };
        // aa: roots, plus the functions our index knows. (NOP skipping
        // looks at no import.)
        let mut raw: Vec<u64> = flags.roots.iter().copied().chain(bin.functions.iter().map(|f| f.addr)).collect();
        raw.retain(|&a| a != 0 && ranges.contains(a));
        raw.par_sort_unstable();
        raw.dedup();
        let mut entries: Vec<u64> = raw.par_iter().map(|&r| fcn_cfg::skip_nops(&plain, r)).collect();
        entries.par_sort_unstable();
        entries.dedup();
        // Import stubs, sorted.
        let stubs: Vec<u64> = flags.import_addrs();
        let is_stub = |a: u64| stubs.binary_search(&a).is_ok();
        // Only calls to a stub (for the import times below) or to an
        // address no phase-one function starts at (for `aac`) matter;
        // sorted by target, then site.
        let mut calls = bl_calls(&code, &ranges, |t| is_stub(t) || entries.binary_search(&t).is_err());
        calls.par_sort_unstable_by_key(|&(s, t)| (t, s));
        let imports: Vec<fcn_cfg::Import> = {
            let ctx = plain.clone();
            let at = |a: u64| match order.binary_search_by_key(&a, |p| p.0) {
                Ok(i) => order[i].1,
                Err(_) => 0,
            };
            // `aa` analyses a function's callees right after it, so a stub
            // is analysed (and its flag moved) once the first function
            // calling it has been. A call is attributed to the nearest
            // root at or before it.
            let mut first_call: HashMap<u64, u32> = HashMap::new();
            for &(site, target) in &calls {
                if !is_stub(target) {
                    continue;
                }
                let i = order.partition_point(|p| p.0 <= site);
                let t = if i == 0 { u32::MAX - 1 } else { order[i - 1].1 };
                let e = first_call.entry(target).or_insert(t);
                *e = (*e).min(t);
            }
            let at = |a: u64| at(a).min(first_call.get(&a).copied().unwrap_or(u32::MAX - 1));
            let mut v: Vec<fcn_cfg::Import> = stubs
                .par_iter()
                .copied()
                .flat_map_iter(|a| {
                    let is_imp = |n: Option<String>| n.is_some_and(|n| n.contains("imp."));
                    let before = is_imp(flags.get_at(a));
                    let s = fcn_cfg::skip_nops(&ctx, a);
                    let mut out = Vec::new();
                    if s == a {
                        if before {
                            out.push(fcn_cfg::Import { addr: a, from: 0, to: u32::MAX });
                        }
                        return out;
                    }
                    // The stub's function is named after the method or
                    // the first flag by space; that flag moves.
                    let moved = at(a).saturating_add(1);
                    let name = flags.function_name(a).map(|n| fcn_flags::name_filter(&n));
                    let after_a = is_imp(flags.get_at_except(a, name.as_deref()));
                    let after_s = is_imp(name);
                    if before {
                        out.push(fcn_cfg::Import { addr: a, from: 0, to: moved });
                    }
                    if after_a {
                        out.push(fcn_cfg::Import { addr: a, from: moved, to: u32::MAX });
                    }
                    if after_s {
                        out.push(fcn_cfg::Import { addr: s, from: moved, to: u32::MAX });
                    }
                    out
                })
                .collect();
            v.par_sort_unstable();
            v.dedup();
            v
        };
        // From here on only `aac` needs the calls: those to addresses no
        // function starts at (stubs are roots, so their calls go).
        calls.retain(|c| entries.binary_search(&c.1).is_err());
        calls.shrink_to_fit();
        drop(stubs);
        let base = Ctx {
            code: &code,
            entries: &[],
            imports: &imports,
            order: &order,
            block_at: None,
            covered: None,
            budget: &budget,
            decoder: InstDecoder::default(),
        };
        let roots: &[u64] = &flags.roots;
        let mut store = Store::default();
        let mut fns: Vec<Func> = {
            let ctx = Ctx { entries: &entries, ..base.clone() };
            dedup_by_offset(analyse_fns(&ctx, &raw, roots, &mut store))
        };
        drop(raw);
        // A function NOP skipping moved that is named after a flag at its
        // original address takes that flag along (renaming sets the flag by
        // name, which moves it).
        let moved: HashMap<u64, String> = {
            let none = HashMap::new();
            fns.par_iter()
                .filter(|f| f.raw != f.addr)
                .filter_map(|f| {
                    let n = function_name(&flags, &none, f);
                    flags.has_name_at(f.raw, &n).then_some((f.raw, n))
                })
                .collect()
        };
        // An address `aa` analyses twice whose first function NOP skipping
        // moved gets a second function there: the skip is now blocked by
        // the first function's block.
        let again: Vec<u64> = fns
            .iter()
            .filter(|f| f.raw != f.addr && flags.repeated.binary_search(&f.raw).is_ok())
            .map(|f| f.raw)
            .collect();

        // aac: a BL target becomes a function unless one starts there or
        // every call to it comes from inside the function containing it.
        let index = BlockIndex::new(&fns, &store);
        let block_at = |a: u64| index.blocks.binary_search_by_key(&a, |b| b.0).is_ok();
        // A root inside another function's block (one whose start NOP
        // skipping moved away, so phase one walked over it): there
        // `run_basic_block_analysis` splits the existing block and returns
        // an error at once, so the new function is the tail block alone,
        // which leaves the other function; that one now ends with an edge
        // to it, as if the root had been an entry all along. Without a
        // symbol flag there, `is_skippable_addr` skips the root instead.
        let mut offsets: Vec<u64> = fns.iter().map(|f| f.addr).collect();
        offsets.par_sort_unstable();
        let tails: Vec<Block> = flags
            .roots
            .par_iter()
            .filter(|&&r| offsets.binary_search(&r).is_err() && ranges.contains(r) && flags.has_symbol_flag(r))
            .filter_map(|&r| {
                let g = index
                    .functions_containing(r)
                    .into_iter()
                    .filter(|&g| fns[g].addr != r)
                    .min_by_key(|&g| fns[g].addr)?;
                let b = store.blocks(fns[g].span).iter().find(|b| b.start <= r && r < b.end())?;
                Some(Block { start: r, end: b.end(), jump: b.jump, fail: b.fail, cases: b.cases })
            })
            .collect();
        let tails: Vec<Func> = tails
            .iter()
            .map(|b| Func {
                raw: b.start,
                addr: b.start,
                span: store.push(std::slice::from_ref(b)),
                naming: Naming::First,
                from_aa: true,
                stored: true,
            })
            .collect();
        drop(offsets);
        let mut tail_set: Vec<u64> = tails.iter().map(|f| f.raw).collect();
        tail_set.sort_unstable();
        tail_set.dedup();
        let mut kept: Vec<u64> = {
            // The calls to each target no phase-one function starts at:
            // runs of `calls`, which is sorted by target.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let mut i = 0;
            while i < calls.len() {
                let t = calls[i].1;
                let j = i + calls[i..].partition_point(|c| c.1 == t);
                if entries.binary_search(&t).is_err() {
                    runs.push((i, j));
                }
                i = j;
            }
            runs.into_par_iter()
                .filter(|&(i, j)| {
                    let owners = index.functions_containing(calls[i].1);
                    owners.is_empty()
                        || calls[i..j]
                            .iter()
                            .any(|&(s, _)| index.functions_containing(s).iter().all(|f| !owners.contains(f)))
                })
                .map(|(i, _)| calls[i].1)
                .collect()
        };
        drop(calls);
        kept.extend(again);
        kept.retain(|t| tail_set.binary_search(t).is_err());
        kept.par_sort_unstable();
        kept.dedup();
        if !kept.is_empty() || !tails.is_empty() {
            let new_entries: Vec<u64> = {
                let ctx = Ctx { block_at: Some(&block_at), ..base.clone() };
                let mut v: Vec<u64> = kept.par_iter().map(|&r| fcn_cfg::skip_nops(&ctx, r)).collect();
                v.extend(tail_set.iter().copied());
                v.par_sort_unstable();
                v.dedup();
                v
            };
            entries.extend(new_entries.iter().copied());
            entries.par_sort_unstable();
            entries.dedup();
            // Functions that reached a new entry are cut there now. (Every
            // function has its own `raw`.)
            let mut affected: Vec<usize> = new_entries.iter().flat_map(|&e| index.functions_containing(e)).collect();
            affected.sort_unstable();
            affected.dedup();
            let redone: Vec<Func> = {
                let ctx = Ctx { entries: &entries, ..base.clone() };
                let redo: Vec<u64> = affected.iter().map(|&i| fns[i].raw).collect();
                analyse_fns(&ctx, &redo, &[], &mut store)
            };
            // `redone` is in `affected` order, less the failures.
            let mut redone = redone.into_iter().peekable();
            for &i in &affected {
                if let Some(a) = redone.next_if(|a| a.raw == fns[i].raw) {
                    let f = &mut fns[i];
                    (f.addr, f.span, f.naming) = (a.addr, a.span, a.naming);
                }
            }
            let mut have: Vec<u64> = fns.iter().map(|f| f.addr).collect();
            have.par_sort_unstable();
            let has = |a: u64| have.binary_search(&a).is_ok();
            let found = {
                let ctx = Ctx { entries: &entries, block_at: Some(&block_at), ..base.clone() };
                analyse_fns(&ctx, &kept, roots, &mut store)
            };
            let mut added = dedup_by_offset(found);
            added.retain(|f| !has(f.addr));
            // Where an existing block kept NOP skipping from moving the
            // start, the blocks cannot be rebuilt in isolation: keep them.
            for f in &mut added {
                f.stored = f.raw == f.addr && fcn_cfg::skip_nops(&base, f.raw) != f.raw;
            }
            fns.extend(added);
            fns.extend(tails.into_iter().filter(|f| !has(f.addr)));
        }
        drop(index);

        // aap: preludes not inside any function yet, one keyword at a time.
        let small = lc.segments.iter().filter(|g| g.initprot & 4 != 0 && g.vmsize > 0).all(|g| g.vmsize < PRELUDE_LIMIT);
        if small {
            prelude_functions(&mut fns, &mut store, &mut entries, &ranges, &code, &base);
        }

        let mut model = Model { entries, imports, order, stored: HashMap::new(), raws: Vec::new() };

        // Offset order (offsets are distinct by now). The blocks are only
        // needed for the metrics, so they go before names and rows are
        // built.
        fns.par_sort_unstable_by_key(|f| f.addr);
        let metrics: Vec<fcn_cfg::Metrics> =
            fns.par_iter().map(|f| fcn_cfg::metrics_of(store.blocks(f.span).iter().map(Packed::block))).collect();
        for f in fns.iter().filter(|f| f.stored) {
            model.stored.insert(f.addr, store.blocks(f.span).iter().map(Packed::block).collect());
        }
        // In offset order, as `fns` is.
        model.raws = fns.iter().filter(|f| f.raw != f.addr).map(|f| (f.addr, f.raw)).collect();
        drop(store);
        // Names in parallel chunks of one string each (with the name
        // lengths), then joined into the arena.
        let named: Vec<(String, Vec<usize>)> = fns
            .par_chunks(NAME_CHUNK)
            .map(|c| {
                let mut s = String::new();
                let lens = c
                    .iter()
                    .map(|f| {
                        let n = function_name(&flags, &moved, f);
                        s.push_str(&n);
                        n.len()
                    })
                    .collect();
                (s, lens)
            })
            .collect();
        drop(flags);
        drop(moved);
        let mut rows = Vec::with_capacity(fns.len());
        let mut text = String::with_capacity(named.iter().map(|c| c.0.len()).sum());
        let mut left = fns.iter().zip(&metrics);
        for (chunk, lens) in named {
            let mut name_start = text.len();
            text.push_str(&chunk);
            drop(chunk);
            for len in lens {
                let Some((f, m)) = left.next() else { break };
                let name = &text[name_start..name_start + len];
                rows.push(Row {
                    offset: f.addr,
                    realsz: m.realsz,
                    minbound: m.min,
                    maxbound: m.max,
                    name_start,
                    cc: m.cc,
                    loops: m.loops,
                    nbbs: m.nbbs,
                    edges: m.edges,
                    ebbs: m.ebbs,
                    sym: f.from_aa && (name.starts_with("sym.") || name.starts_with("main")),
                });
                name_start += len;
            }
        }
        drop(fns);
        drop(metrics);
        let by_name = by_name(&rows, &text);
        let mut prefix_end = Vec::with_capacity(rows.len());
        let mut hi = 0u64;
        for r in &rows {
            hi = hi.max(r.offset.saturating_add(r.maxbound - r.minbound));
            prefix_end.push(hi);
        }
        let is_wide = |r: &Row| r.maxbound.saturating_sub(r.minbound) > WIDE_SPAN;
        let mut by_min: Vec<u32> = (0..rows.len() as u32).filter(|&i| !is_wide(&rows[i as usize])).collect();
        by_min.shrink_to_fit();
        by_min.par_sort_unstable_by_key(|&i| (rows[i as usize].minbound, i));
        let mut by_min_prefix_max = Vec::with_capacity(by_min.len());
        let mut hi = 0u64;
        for &i in &by_min {
            hi = hi.max(rows[i as usize].maxbound);
            by_min_prefix_max.push(hi);
        }
        // The wide functions' blocks, as the queries would rebuild them.
        let wide_rows: Vec<u32> = (0..rows.len() as u32).filter(|&i| is_wide(&rows[i as usize])).collect();
        let mut wide: Vec<(u64, u64, u32)> = wide_rows
            .par_iter()
            .flat_map_iter(|&i| model.blocks(&code, rows[i as usize].offset).into_iter().map(move |b| (b.start, b.end, i)))
            .collect();
        wide.par_sort_unstable();
        let mut hi = 0u64;
        let wide_prefix_end = wide
            .iter()
            .map(|b| {
                hi = hi.max(b.1);
                hi
            })
            .collect();
        FunctionTable { rows, names: text, by_name, prefix_end, by_min, by_min_prefix_max, wide, wide_prefix_end, model }
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The name of row `i`.
    pub fn name(&self, i: usize) -> &str {
        row_name(&self.rows, &self.names, i)
    }

    pub fn offset(&self, i: usize) -> u64 {
        self.rows[i].offset
    }

    pub fn size(&self, i: usize) -> u64 {
        self.rows[i].maxbound - self.rows[i].minbound
    }

    pub fn get(&self, i: usize) -> RzFunction {
        let r = &self.rows[i];
        RzFunction {
            offset: r.offset,
            name: self.name(i).to_string(),
            size: r.maxbound - r.minbound,
            realsz: r.realsz,
            noreturn: false,
            cc: r.cc,
            loops: r.loops,
            bits: 64,
            type_: if r.sym { "sym" } else { "fcn" },
            nbbs: r.nbbs,
            edges: r.edges,
            ebbs: r.ebbs,
            nargs: 0,
            minbound: r.minbound,
            maxbound: r.maxbound,
        }
    }

    /// Index of the row at exactly `offset`.
    pub fn at(&self, offset: u64) -> Option<usize> {
        self.rows.binary_search_by_key(&offset, |r| r.offset).ok()
    }

    /// The smallest index `i` with `offset_i == addr`, or
    /// `size_i > 0 && offset_i <= addr < offset_i + size_i`.
    pub fn covering(&self, addr: u64) -> Option<usize> {
        // Rows with offset <= addr are 0..k.
        let k = self.rows.partition_point(|r| r.offset <= addr);
        if k == 0 {
            return None;
        }
        // The first row whose running maximum end passes addr covers it.
        let i = self.prefix_end[..k].partition_point(|&e| e <= addr);
        if i < k {
            return Some(i);
        }
        (self.rows[k - 1].offset == addr).then_some(k - 1)
    }

    /// Rows named exactly `name`, in order.
    pub fn named(&self, name: &str) -> Vec<usize> {
        let lo = self.by_name.partition_point(|&i| self.name(i as usize) < name);
        self.by_name[lo..].iter().take_while(|&&i| self.name(i as usize) == name).map(|&i| i as usize).collect()
    }

    /// Rows whose ASCII-lowercased name contains `lower_needle`, in order.
    pub fn search_ci(&self, lower_needle: &str) -> Vec<usize> {
        let needle = lower_needle.as_bytes();
        (0..self.rows.len())
            .into_par_iter()
            .filter(|&i| {
                let n = self.name(i).as_bytes();
                needle.is_empty()
                    || n.windows(needle.len()).any(|w| w.iter().zip(needle).all(|(a, b)| a.to_ascii_lowercase() == *b))
            })
            .collect()
    }

    /// Rows with a block containing `addr` (`afij`), ordered by that block
    /// (a function's first block containing it, by start).
    pub fn containing(&self, bin: &MachOBinary, addr: u64) -> Vec<usize> {
        let code = Code::new(bin.data(), &bin.lc);
        let mut hits: Vec<(u64, usize)> = Vec::new();
        for i in self.rows_overlapping(addr, addr.saturating_add(1)) {
            let blocks = self.model.blocks(&code, self.rows[i].offset);
            if let Some(b) = blocks.iter().find(|b| b.start <= addr && addr < b.end) {
                hits.push((b.start, i));
            }
        }
        let mut wide: Vec<(usize, u64)> =
            self.wide_overlapping(addr, addr.saturating_add(1)).map(|(start, _, i)| (i, start)).collect();
        wide.sort_unstable();
        wide.dedup_by_key(|w| w.0);
        hits.extend(wide.into_iter().map(|(i, start)| (start, i)));
        hits.sort_unstable();
        hits.into_iter().map(|(_, i)| i).collect()
    }

    /// The non-wide rows whose bounds overlap `[lo, hi)`.
    fn rows_overlapping(&self, lo: u64, hi: u64) -> impl Iterator<Item = usize> + '_ {
        let k = self.by_min.partition_point(|&i| self.rows[i as usize].minbound < hi);
        (0..k)
            .rev()
            .take_while(move |&j| self.by_min_prefix_max[j] > lo)
            .map(|j| self.by_min[j] as usize)
            .filter(move |&i| self.rows[i].maxbound > lo)
    }

    /// The wide rows' blocks overlapping `[lo, hi)`, as `(start, end, row)`.
    fn wide_overlapping(&self, lo: u64, hi: u64) -> impl Iterator<Item = (u64, u64, usize)> + '_ {
        let k = self.wide.partition_point(|b| b.0 < hi);
        (0..k)
            .rev()
            .take_while(move |&j| self.wide_prefix_end[j] > lo)
            .map(|j| self.wide[j])
            .filter(move |b| b.1 > lo)
            .map(|(s, e, i)| (s, e, i as usize))
    }

    /// The blocks of every function but row `skip` that overlap one of
    /// `ranges`, as `(start, row, end)` sorted, each once.
    pub(crate) fn blocks_overlapping(&self, bin: &MachOBinary, ranges: &[(u64, u64)], skip: usize) -> Vec<(u64, usize, u64)> {
        let code = Code::new(bin.data(), &bin.lc);
        let overlaps = |s: u64, e: u64| ranges.iter().any(|&(lo, hi)| s < hi && e > lo);
        let mut rows: Vec<usize> = ranges.iter().flat_map(|&(lo, hi)| self.rows_overlapping(lo, hi)).collect();
        rows.sort_unstable();
        rows.dedup();
        let mut out: Vec<(u64, usize, u64)> = Vec::new();
        for i in rows.into_iter().filter(|&i| i != skip) {
            for b in self.model.blocks(&code, self.rows[i].offset) {
                if overlaps(b.start, b.end) {
                    out.push((b.start, i, b.end));
                }
            }
        }
        for &(lo, hi) in ranges {
            out.extend(self.wide_overlapping(lo, hi).filter(|b| b.2 != skip).map(|(s, e, i)| (s, i, e)));
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Row `i`'s `maxbound`.
    pub(crate) fn maxbound(&self, i: usize) -> u64 {
        self.rows[i].maxbound
    }

    /// Approximate heap use of the table.
    pub fn memory_bytes(&self) -> usize {
        self.rows.capacity() * std::mem::size_of::<Row>()
            + self.names.capacity()
            + self.by_name.capacity() * 4
            + self.prefix_end.capacity() * 8
            + self.by_min.capacity() * 4
            + self.by_min_prefix_max.capacity() * 8
            + self.wide.capacity() * std::mem::size_of::<(u64, u64, u32)>()
            + self.wide_prefix_end.capacity() * 8
            + self.model.entries.capacity() * 8
            + self.model.raws.capacity() * 16
            + self.model.stored.values().map(|v| v.capacity() * std::mem::size_of::<Block>()).sum::<usize>()
    }
}

/// The name of row `i`: from its start to the next row's.
fn row_name<'a>(rows: &[Row], names: &'a str, i: usize) -> &'a str {
    let end = rows.get(i + 1).map_or(names.len(), |r| r.name_start);
    names.get(rows[i].name_start..end).unwrap_or("")
}

/// Row indices sorted by name, then index.
fn by_name(rows: &[Row], names: &str) -> Vec<u32> {
    let mut v: Vec<u32> = (0..rows.len() as u32).collect();
    v.par_sort_unstable_by(|&a, &b| {
        row_name(rows, names, a as usize).cmp(row_name(rows, names, b as usize)).then(a.cmp(&b))
    });
    v
}

/// Names per parallel chunk when naming functions.
const NAME_CHUNK: usize = 4096;

/// Addresses per parallel chunk of analysis (each chunk keeps its blocks in
/// one segment).
const ANALYSE_CHUNK: usize = 4096;

/// Analyses every address of `todo` in parallel, in `todo` order (those
/// that yield no function left out); `aa` creates those listed in `roots`
/// (sorted). The blocks go to `store`.
fn analyse_fns(ctx: &Ctx, todo: &[u64], roots: &[u64], store: &mut Store) -> Vec<Func> {
    let parts: Vec<(Vec<Func>, Vec<Vec<Packed>>)> = todo
        .par_chunks(ANALYSE_CHUNK)
        .map(|c| {
            let mut local = Store::default();
            let fns = c
                .iter()
                .filter_map(|&raw| {
                    let an = fcn_cfg::analyse(ctx, raw)?;
                    Some(Func {
                        raw,
                        addr: an.addr,
                        span: local.push(&an.cfg.blocks),
                        naming: an.naming,
                        from_aa: roots.binary_search(&raw).is_ok(),
                        stored: false,
                    })
                })
                .collect();
            (fns, local.segs)
        })
        .collect();
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.0.len()).sum());
    for (fns, segs) in parts {
        let base = store.append(segs);
        out.extend(fns.into_iter().map(|mut f| {
            f.span.seg += base;
            f
        }));
    }
    out
}

/// One function per offset: entries that NOP skipping moves onto the same
/// address yield one function (the one starting there wins the name, else
/// the first by start address). `found` is in start-address order.
fn dedup_by_offset(mut found: Vec<Func>) -> Vec<Func> {
    // By offset, then by start (the order the functions were found in).
    found.par_sort_unstable_by_key(|f| (f.addr, f.raw));
    // `dedup_by` hands over (later, kept): the later one replaces the kept
    // one unless that one starts at its offset or came first among moved
    // ones.
    found.dedup_by(|f, old| {
        if f.addr != old.addr {
            return false;
        }
        if !(old.raw == old.addr || (f.raw != f.addr && old.raw < f.raw)) {
            std::mem::swap(f, old);
        }
        true
    });
    found
}

/// The prelude patterns `aap` searches for, in search order, as
/// `(mask, value)`: `pacibsp`; a pre-indexed 64-bit `str`/`ldr` of x16-x30
/// (or xzr) on sp; a 64-bit `sub` (immediate) from x7/x15/x23/sp into
/// x16-x30/sp; a signed-offset or pre-indexed 64-bit `stp`/`ldp` of x16-x30
/// on x7/x15/x23/sp.
const PRELUDES: [(u32, u32); 4] =
    [(0xffff_ffff, 0xd503_237f), (0xff00_0ff0, 0xf800_0ff0), (0xff00_00f0, 0xd100_00f0), (0xff00_00f0, 0xa900_00f0)];

/// `aap`: every word in a code range matching a prelude pattern that no
/// function holds yet becomes a function, one pattern after the other.
/// Each new function's blocks are in the way of the later hits.
fn prelude_functions(
    fns: &mut Vec<Func>,
    store: &mut Store,
    entries: &mut Vec<u64>,
    ranges: &CodeRanges,
    code: &Code,
    base: &Ctx,
) {
    let mut covered = Coverage::default();
    let mut have: HashSet<u64> = HashSet::with_capacity(fns.len());
    for f in fns.iter() {
        have.insert(f.addr);
        for b in store.blocks(f.span) {
            covered.add(b.start, b.end());
        }
    }
    // The hits of every pattern, collected before any is analysed.
    let hits: Vec<Vec<u64>> = {
        let words: Vec<(u64, u64)> = ranges.0.clone();
        let per_range: Vec<[Vec<u64>; 4]> = words
            .par_iter()
            .map(|&(lo, hi)| {
                let mut out: [Vec<u64>; 4] = Default::default();
                let mut a = lo.saturating_add(3) & !3;
                while a.checked_add(4).is_some_and(|e| e <= hi) {
                    let w = code.word(a);
                    for (k, &(mask, value)) in PRELUDES.iter().enumerate() {
                        if w & mask == value {
                            out[k].push(a);
                        }
                    }
                    a += 4;
                }
                out
            })
            .collect();
        (0..4).map(|k| per_range.iter().flat_map(|r| r[k].iter().copied()).collect()).collect()
    };
    let incoming: &[u64] = entries;
    let mut found: Vec<u64> = Vec::new();
    for pattern in &hits {
        for &a in pattern {
            if have.contains(&a) || covered.contains(a) || incoming.binary_search(&a).is_ok() {
                continue;
            }
            let analysed = {
                let cov = |x: u64| covered.contains(x);
                let ctx = Ctx { covered: Some(&cov), entries: incoming, ..base.clone() };
                fcn_cfg::analyse(&ctx, a)
            };
            let Some(an) = analysed else { continue };
            for b in &an.cfg.blocks {
                covered.add(b.start, b.end);
            }
            have.insert(an.addr);
            found.push(an.addr);
            fns.push(Func {
                raw: a,
                addr: an.addr,
                span: store.push(&an.cfg.blocks),
                naming: an.naming,
                from_aa: false,
                stored: true,
            });
        }
    }
    entries.extend(found);
    entries.sort_unstable();
    entries.dedup();
}

/// `fcn.` + the address in at least 8 hex digits.
fn fcn_name(a: u64) -> String {
    format!("fcn.{a:08x}")
}

/// The name of an analysed function. `moved` maps an analysis start to the
/// flag that left it with its NOP-skipped function.
fn function_name(flags: &Flags, moved: &HashMap<u64, String>, f: &Func) -> String {
    let (raw, addr) = (f.raw, f.addr);
    if flags.entry0.is_some_and(|e| e == raw || e == addr) {
        return "entry0".into();
    }
    let gone = if raw == addr { moved.get(&addr).map(String::as_str) } else { None };
    let first = || {
        match gone {
            Some(g) => flags.method_at(raw).or_else(|| flags.by_spaces_except(raw, g)),
            None => flags.function_name(raw),
        }
        .unwrap_or_else(|| fcn_name(raw))
    };
    let flag = || match gone {
        Some(g) => flags.by_spaces_except(addr, g),
        None => flags.by_spaces(addr),
    };
    match f.naming {
        Naming::First => first(),
        Naming::FromFlag => match flag() {
            Some(n) if !n.starts_with("sect") => n,
            Some(n) if {
                let fi = first();
                fi.starts_with("fcn.") || fi.starts_with("loc.")
            } =>
            {
                n
            }
            _ => fcn_name(addr),
        },
        Naming::End => match flag() {
            Some(n) if !n.starts_with("sect") => {
                if flags.is_entry_flag(addr) {
                    flags.entry_symbol(addr).unwrap_or(n)
                } else {
                    n
                }
            }
            _ => fcn_name(addr),
        },
    }
}

/// Blocks of all functions, for "which functions contain this address".
struct BlockIndex {
    /// `(start, size, function)` sorted.
    blocks: Vec<(u64, u32, u32)>,
    /// Running maximum of `end`, less the block's start (at most the
    /// largest size so far, as starts only grow).
    prefix_max: Vec<u32>,
}

impl BlockIndex {
    fn new(fns: &[Func], store: &Store) -> BlockIndex {
        let mut blocks: Vec<(u64, u32, u32)> = fns
            .iter()
            .enumerate()
            .flat_map(|(i, f)| store.blocks(f.span).iter().map(move |b| (b.start, b.size, i as u32)))
            .collect();
        blocks.par_sort_unstable();
        let mut prefix_max = Vec::with_capacity(blocks.len());
        let mut hi = 0u64;
        for b in &blocks {
            hi = hi.max(b.0.saturating_add(u64::from(b.1)));
            prefix_max.push(u32::try_from(hi - b.0).unwrap_or(u32::MAX));
        }
        BlockIndex { blocks, prefix_max }
    }

    fn functions_containing(&self, a: u64) -> Vec<usize> {
        let k = self.blocks.partition_point(|b| b.0 <= a);
        let mut out = Vec::new();
        for j in (0..k).rev() {
            let (s, size, f) = self.blocks[j];
            if s.saturating_add(u64::from(self.prefix_max[j])) <= a {
                break;
            }
            if a < s.saturating_add(u64::from(size)) {
                out.push(f as usize);
            }
        }
        out
    }
}

/// `aflj`: every function, sorted by offset.
pub fn aflj(bin: &MachOBinary) -> Vec<RzFunction> {
    let t = bin.rz_functions();
    (0..t.len()).map(|i| t.get(i)).collect()
}

/// `afbj @ addr`: the blocks of the function at exactly `addr`, as
/// `(addr, size, jump, fail)` with `u64::MAX` for a missing edge.
pub fn afbj(bin: &MachOBinary, addr: u64) -> Vec<(u64, u64, u64, u64)> {
    let t = bin.rz_functions();
    let Some(i) = t.at(addr) else { return Vec::new() };
    let r = &t.rows[i];
    let code = Code::new(bin.data(), &bin.lc);
    t.model.blocks(&code, r.offset).iter().map(|b| (b.start, b.end - b.start, b.jump, b.fail)).collect()
}

/// `afij @ addr`: every function with a block containing `addr`.
pub fn afij(bin: &MachOBinary, addr: u64) -> Vec<RzFunction> {
    let t = bin.rz_functions();
    t.containing(bin, addr).into_iter().map(|i| t.get(i)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(rows: &[(u64, u64, &str)]) -> FunctionTable {
        let mut names = String::new();
        let rows: Vec<Row> = rows
            .iter()
            .map(|&(offset, size, name)| {
                let name_start = names.len();
                names.push_str(name);
                Row {
                    offset,
                    realsz: size,
                    minbound: offset,
                    maxbound: offset + size,
                    name_start,
                    cc: 1,
                    loops: 0,
                    nbbs: 1,
                    edges: 0,
                    ebbs: 1,
                    sym: false,
                }
            })
            .collect();
        let by_name = by_name(&rows, &names);
        let mut hi = 0;
        let prefix_end = rows
            .iter()
            .map(|r| {
                hi = u64::max(hi, r.offset + (r.maxbound - r.minbound));
                hi
            })
            .collect();
        let by_min: Vec<u32> = (0..rows.len() as u32).collect();
        let mut hi = 0;
        let by_min_prefix_max = rows
            .iter()
            .map(|r| {
                hi = u64::max(hi, r.maxbound);
                hi
            })
            .collect();
        FunctionTable {
            rows,
            names,
            by_name,
            prefix_end,
            by_min,
            by_min_prefix_max,
            wide: vec![],
            wide_prefix_end: vec![],
            model: Model { entries: vec![], imports: vec![], order: vec![], stored: HashMap::new(), raws: vec![] },
        }
    }

    #[test]
    fn covering_picks_smallest_index() {
        // A large function containing a smaller one, then an empty one.
        let t = table(&[(0x100, 0x100, "sym.big"), (0x120, 0x10, "fcn.inner"), (0x300, 0, "sym.empty")]);
        assert_eq!(t.covering(0xff), None);
        assert_eq!(t.covering(0x100), Some(0));
        assert_eq!(t.covering(0x125), Some(0));
        assert_eq!(t.covering(0x1ff), Some(0));
        assert_eq!(t.covering(0x200), None);
        // Size 0 covers only its own offset.
        assert_eq!(t.covering(0x300), Some(2));
        assert_eq!(t.covering(0x301), None);
        assert_eq!(t.at(0x120), Some(1));
        assert_eq!(t.size(1), 0x10);
    }

    #[test]
    fn name_lookups() {
        let t = table(&[(0x10, 4, "sym.Foo"), (0x20, 4, "fcn.00000020"), (0x30, 4, "sym.Foo"), (0x40, 4, "method.A.fooBar")]);
        assert_eq!(t.named("sym.Foo"), vec![0, 2]);
        assert!(t.named("sym.Fo").is_empty());
        assert_eq!(t.search_ci("foo"), vec![0, 2, 3]);
        assert_eq!(t.search_ci(""), vec![0, 1, 2, 3]);
        assert_eq!(t.get(3).name, "method.A.fooBar");
        assert_eq!(t.get(3).type_, "fcn");
    }

    #[test]
    fn range_queries_split_wide_functions_out() {
        let mut t = table(&[(0x100, 0x20, "sym.a"), (0x140, 0x10, "sym.b"), (0x200, 0x8, "sym.c")]);
        let got: Vec<usize> = t.rows_overlapping(0x110, 0x148).collect();
        assert_eq!(got, vec![1, 0]);
        assert!(t.rows_overlapping(0x120, 0x140).next().is_none());
        // A wide function: two blocks far apart, found by block only.
        t.wide = vec![(0x110, 0x118, 7), (0x9000, 0x9010, 7)];
        t.wide_prefix_end = vec![0x118, 0x9010];
        let got: Vec<(u64, u64, usize)> = t.wide_overlapping(0x114, 0x115).collect();
        assert_eq!(got, vec![(0x110, 0x118, 7)]);
        assert!(t.wide_overlapping(0x118, 0x9000).next().is_none());
        assert_eq!(t.wide_overlapping(0x9008, 0x9009).count(), 1);
    }

    #[test]
    fn coverage_merges_ranges() {
        let mut c = Coverage::default();
        c.add(10, 20);
        c.add(30, 40);
        c.add(18, 32);
        assert_eq!(c.0.len(), 1);
        assert!(c.contains(10) && c.contains(39) && !c.contains(40) && !c.contains(9));
        c.add(50, 60);
        assert!(!c.contains(45) && c.contains(55));
    }

    #[test]
    fn code_ranges_and_block_index() {
        let r = CodeRanges(vec![(0x100, 0x200), (0x400, 0x500)]);
        assert!(r.contains(0x100) && r.contains(0x1fc) && !r.contains(0x200) && r.contains(0x400) && !r.contains(0x50));
        let blk = |start, end| Block { start, end, jump: fcn_cfg::NONE, fail: fcn_cfg::NONE, cases: 0 };
        let mut store = Store::default();
        let mut f = |blocks: Vec<Block>| Func {
            raw: blocks[0].start,
            addr: blocks[0].start,
            span: store.push(&blocks),
            naming: Naming::First,
            from_aa: true,
            stored: false,
        };
        let fns = vec![f(vec![blk(0x100, 0x140), blk(0x180, 0x190)]), f(vec![blk(0x120, 0x130)])];
        assert_eq!(store.blocks(fns[0].span)[1].block(), blk(0x180, 0x190));
        assert_eq!(store.blocks(fns[1].span).len(), 1);
        let idx = BlockIndex::new(&fns, &store);
        let mut got = idx.functions_containing(0x124);
        got.sort_unstable();
        assert_eq!(got, vec![0, 1]);
        assert_eq!(idx.functions_containing(0x184), vec![0]);
        assert!(idx.functions_containing(0x150).is_empty());
    }
}
