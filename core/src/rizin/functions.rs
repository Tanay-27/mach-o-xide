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
//! - emulation: the computed target of every `br` in a function's blocks
//!   ([`super::emu`]) not inside a function yet, unless it moves with what
//!   unmapped memory reads as or what a call returns;
//! - plus the functions our own index knows, which are real functions
//!   Rizin may miss: exports and Objective-C selector stubs as `aa` roots,
//!   Objective-C method implementations last, where no function is yet
//!   (Rizin makes a method only where `aac` or `aap` finds it, so as a
//!   root a method would hold code those split off, as Rizin's
//!   `sub sp, sp, #n` prelude hits right after a method's register saves).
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
//! - `__stub_helper` is code: its shared header (a prelude, when `aap`
//!   runs) and each lazy-binding helper an import stub's `br x16` reaches
//!   through its lazy pointer are listed, as Rizin lists them. Which helper
//!   Rizin hands the header block to depends on an order we do not
//!   reproduce; ours goes to the helper of the lowest stub.
//! - Rizin's result depends on the order it creates functions in (a block
//!   reached first by one function stays with it); we compute the
//!   order-independent end state, where a function owns what its entry
//!   reaches without crossing another function's entry.
//! - Where Rizin's result depends on which of two functions it analysed
//!   first (the first `__stubs` entry swallowed by the function before it,
//!   say), we give the order-independent answer.
//! - Objective-C methods Rizin skips (it reads no classes from some
//!   binaries) are still listed, as `method.<class>.<selector>`.
//! - `nargs` is 0, except for functions found by emulation, where it counts
//!   the stack slots above the entry stack pointer the walk reads, as
//!   Rizin's variable analysis does there; elsewhere it comes from type
//!   propagation, not reproduced. `signature` is `name(args);` with those
//!   slots as `unknown_t arg_<offset>h` (Rizin's types from type matching,
//!   `const char *` for a string argument, are not reproduced).
//! - A method whose tail jump reaches a stub `aa` has not made a function
//!   yet is named after its class (`method.<class>.<selector>`, the
//!   category unfiltered), otherwise after its flag
//!   (`method.class.<class>.<selector>` for class methods); see
//!   [`walked_into_stubs`].
//!
//! [`Profile::Aa`] is Rizin's `aa` alone, run to completion, for a quick
//! check of the functions `aa` finds. It stops after `aa`: the
//! roots and, recursively, what they call (as `afr` does; not a call into
//! the caller's own bounds), names as the flags give them before `aaa`
//! renames methods and ObjC stubs, and shared code left to the function
//! `aa` made first ([`first_owner`]). No `aac`, `aap`, emulation or
//! lazy-binding helpers, and so no emulated `nargs`. Filler functions
//! (`analysis.nopskip` sliding an LC_FUNCTION_STARTS entry on data in
//! `__text` onto `udf`/zero words) stay out, as in `aaa`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

use rayon::prelude::*;
use yaxpeax_arm::armv8::a64::InstDecoder;

use super::fcn_cfg::{self, AddrHash, Block, Code, Ctx, Naming};
use super::fcn_flags::{self, Flags};
use crate::binary::{MachOBinary, NameSource};
use crate::macho::Section;

/// `analysis.prelude.limit`: `aap` skips executable maps this large.
const PRELUDE_LIMIT: u64 = 20 * 1024 * 1024;

/// Which Rizin analysis a [`FunctionTable`] reproduces. Both use the same
/// `e` settings (`analysis.jmp.ref=false`, `analysis.calls=false`,
/// `analysis.esil=false`, ...); they differ in the commands run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Profile {
    /// `aaa`: `aa`, `aac`, `aap` and `aaef`'s
    /// emulation (computed jump targets, the lazy-binding helpers among
    /// them).
    #[default]
    Aaa,
    /// Rizin's `aa` alone, run to completion, for a quick check of the
    /// functions `aa` finds: the entry point, the symbols, main and the
    /// constructors. No `aac` call targets, no preludes, no emulation (so
    /// no lazy-binding helpers).
    Aa,
}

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
    /// Rizin's `signature`: `name(args);`, the arguments being the stack
    /// slots `nargs` counts, as `unknown_t arg_<offset>h` by offset.
    pub signature: String,
    pub minbound: u64,
    pub maxbound: u64,
}

fn is_code(s: &Section) -> bool {
    s.has_code() && !s.is_zerofill() && s.size > 0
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
    branch_sites(code, ranges, false, keep)
}

/// [`bl_calls`], with plain `b` as well when `with_b`.
fn branch_sites(code: &Code, ranges: &CodeRanges, with_b: bool, keep: impl Fn(u64) -> bool + Sync) -> Vec<(u64, u64)> {
    let mut chunks: Vec<(u64, u64)> = Vec::new();
    for &(lo, hi) in &ranges.0 {
        let mut a = (lo + 3) & !3;
        while a < hi {
            let e = hi.min(a.saturating_add(1 << 20));
            chunks.push((a, e));
            a = e;
        }
    }
    let bl = |pc: u64, ins: u32| -> Option<(u64, u64)> {
        if ins & 0xfc00_0000 != 0x9400_0000 && !(with_b && ins & 0xfc00_0000 == 0x1400_0000) {
            return None;
        }
        let imm = ((u64::from(ins & 0x03ff_ffff) << 38) as i64) >> 36;
        let t = (pc as i64).wrapping_add(imm) as u64;
        // `keep` first: it rejects most targets for a narrow search.
        (keep(t) && ranges.contains(t) && code.exec(t) && code.word(t) != 0).then_some((pc, t))
    };
    chunks
        .par_iter()
        .flat_map_iter(|&(lo, hi)| {
            let mut out = Vec::new();
            // The words at `lo, lo + 4, ..` below `hi`: plain file bytes
            // read directly where they all are.
            let end = lo.saturating_add((hi - lo + 3) & !3);
            match code.plain(lo, end) {
                Some(bytes) => {
                    for (i, w) in bytes.chunks_exact(4).enumerate() {
                        let pc = lo + 4 * i as u64;
                        out.extend(bl(pc, u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
                    }
                }
                None => {
                    for pc in (lo..hi).step_by(4) {
                        out.extend(bl(pc, code.word(pc)));
                    }
                }
            }
            out
        })
        .collect()
}

/// A method whose walk ends in a tail jump to a stub (`b T`, where `T`'s
/// code runs straight to a `br`) that is not yet a function when `aa`
/// analyses the method, and that no earlier walk has reached, is walked on
/// into the stub's code. Its first round then ends at the stub's `br`, and
/// the method keeps the name its class gives it (`method.<class>.<sel>`)
/// rather than its flag's (class methods' flags are `method.class.*`,
/// category names are filtered). The stub's code leaves the method once the
/// stub becomes a function, so only the name changes. `T` exists when `aa`
/// reached it earlier: its own analysis time, that of the root before a
/// `b T` elsewhere, or that of a normally ended function calling it.
fn walked_into_stubs(fns: &mut [Func], store: &Store, code: &Code, ranges: &CodeRanges, order: &[(u64, u32)], flags: &Flags) {
    let time = |a: u64| order.binary_search_by_key(&a, |p| p.0).map_or(u32::MAX - 1, |i| order[i].1);
    let is_entry = |a: u64| fns.binary_search_by_key(&a, |f| f.addr).is_ok();
    // Straight-line code ending in `br` within a stub's length.
    let stub_like = |t: u64| {
        for k in 0..8 {
            let w = code.word(t.wrapping_add(4 * k));
            if is_br(w) {
                return true;
            }
            // Any other control transfer (b/bl, b.cond, cbz/tbz, ret/blr)
            // or a trap: not a stub.
            if w & 0x7c00_0000 == 0x1400_0000
                || w & 0xff00_0010 == 0x5400_0000
                || w & 0x7c00_0000 == 0x3400_0000
                || w & 0xfe00_0000 == 0xd600_0000
                || w & 0xff00_0000 == 0xd400_0000
                || w == 0
            {
                return false;
            }
        }
        false
    };
    // (function index, stub) for every candidate tail jump.
    let cands: Vec<(usize, u64)> = fns
        .par_iter()
        .enumerate()
        .filter(|(_, f)| f.naming == Naming::FromFlag && flags.method_at(f.raw).is_some())
        .flat_map_iter(|(i, f)| {
            store
                .blocks(f.span)
                .iter()
                .map(Packed::block)
                .filter(|b| b.end > b.start && code.word(b.end - 4) & 0xfc00_0000 == 0x1400_0000)
                .filter(|b| b.jump != f.addr && is_entry(b.jump) && stub_like(b.jump))
                .map(move |b| (i, b.jump))
                .collect::<Vec<_>>()
        })
        .collect();
    if cands.is_empty() {
        return;
    }
    let mut targets: Vec<u64> = cands.iter().map(|c| c.1).collect();
    targets.par_sort_unstable();
    targets.dedup();
    // The earliest time `aa` reaches each target.
    let mut reached: Vec<u32> = targets.iter().map(|&t| time(t)).collect();
    let sites = branch_sites(code, ranges, true, |t| targets.binary_search(&t).is_ok());
    for (site, t) in sites {
        let i = order.partition_point(|p| p.0 <= site);
        if i == 0 {
            continue;
        }
        let (root, at) = order[i - 1];
        // A call makes its target a function only once the walk of the
        // function calling it ended normally; a jump walks on into it.
        if code.word(site) & 0xfc00_0000 == 0x9400_0000
            && !fns.binary_search_by_key(&root, |f| f.addr).is_ok_and(|k| fns[k].naming == Naming::End)
        {
            continue;
        }
        if let Ok(k) = targets.binary_search(&t) {
            reached[k] = reached[k].min(at);
        }
    }
    let first: Vec<usize> = cands
        .into_iter()
        .filter(|&(i, t)| {
            let k = targets.binary_search(&t).unwrap_or(0);
            reached[k] >= time(fns[i].raw)
        })
        .map(|c| c.0)
        .collect();
    for i in first {
        fns[i].naming = Naming::First;
    }
}

/// The references of computed branches `(br, target)`, as
/// `(to, from, kind)` sorted and unique (see
/// [`FunctionTable::computed_xrefs_to`]). The instruction that computed
/// the register is looked for in the straight-line code just before the
/// `br`, through register copies and over calls.
fn computed_xrefs(code: &Code, mut jumps: Vec<(u64, u64)>) -> Vec<(u64, u64, &'static str)> {
    jumps.sort_unstable();
    jumps.dedup();
    let mut out = Vec::with_capacity(jumps.len() * 2);
    for (br, t) in jumps {
        out.push((t, br, "CODE"));
        let mut reg = (code.word(br) >> 5) & 31;
        let mut a = br;
        for _ in 0..16 {
            let Some(p) = a.checked_sub(4) else { break };
            a = p;
            let w = code.word(a);
            // A call leaves the registers as they are (the emulation's
            // view); any other control transfer: the code before is
            // another path's.
            if w & 0xfc00_0000 == 0x9400_0000 {
                continue;
            }
            if w & 0x1c00_0000 == 0x1400_0000 {
                break;
            }
            // `mov xd, xm` only copies: the value comes from before.
            if w & 0xffe0_ffe0 == 0xaa00_03e0 && w & 31 == reg {
                reg = (w >> 16) & 31;
                continue;
            }
            // Data processing (immediate: op0 100x; register: x101) writes
            // Rd in bits 0-4; anything else writing the register (a load)
            // ends the search without a reference.
            let dp = w & 0x1c00_0000 == 0x1000_0000 || w & 0x0e00_0000 == 0x0a00_0000;
            if dp && w & 31 == reg {
                if a != br {
                    out.push((t, a, "DATA"));
                }
                break;
            }
            if !dp && w & 0x0a00_0000 == 0x0800_0000 && w & 31 == reg {
                break;
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// What the build computes before it needs the whole flag table.
struct Early<'a> {
    code: Code<'a>,
    begun: fcn_flags::Begun,
    /// Where `aa` starts, sorted and unique.
    raw: Vec<u64>,
    /// `raw` after NOP skipping, sorted and unique.
    entries: Vec<u64>,
    /// Import stubs, sorted.
    stubs: Vec<u64>,
    /// [`bl_calls`] to a stub or to no entry, by target then site.
    calls: Vec<(u64, u64)>,
    /// The earliest `aa` time of a root a stub's call follows, by stub.
    first_call: HashMap<u64, u32>,
}

fn early_calls<'a>(
    bin: &MachOBinary,
    full: bool,
    code: Code<'a>,
    begun: fcn_flags::Begun,
    ranges: &CodeRanges,
    budget: &AtomicI64,
) -> Early<'a> {
    let plain = Ctx {
        code: &code,
        entries: &[],
        imports: &[],
        order: &[],
        block_at: None,
        covered: None,
        budget,
        decoder: InstDecoder::default(),
    };
    // aa: the roots, plus the functions our index knows other than
    // Objective-C methods (selector stubs, which Rizin makes right after
    // `aa`). (NOP skipping looks at no import.) The methods come after
    // `aap` ([`known_functions`]): as `aa` roots they would hold the code
    // `aac` and `aap` find functions in, and Rizin makes a method only
    // where one of those finds it. (`aa` alone has only its own roots.)
    let mut raw: Vec<u64> = begun.roots.clone();
    if full {
        raw.extend(bin.functions.iter().filter(|f| f.source != NameSource::Objc).map(|f| f.addr));
        raw.par_sort_unstable();
        raw.dedup();
    }
    // Sorted: the ranges are walked along.
    let mut r = 0;
    raw.retain(|&a| {
        while r < ranges.0.len() && ranges.0[r].1 <= a {
            r += 1;
        }
        a != 0 && r < ranges.0.len() && ranges.0[r].0 <= a
    });
    let mut entries: Vec<u64> = raw.par_iter().map(|&r| fcn_cfg::skip_nops(&plain, r)).collect();
    entries.par_sort_unstable();
    entries.dedup();
    let stubs: Vec<u64> = begun.imports.clone();
    let is_stub = |a: u64| stubs.binary_search(&a).is_ok();
    // Only calls to a stub (for the import times) or to an address no
    // phase-one function starts at (for `aac`) matter; sorted by target,
    // then site.
    let mut calls = bl_calls(&code, ranges, |t| is_stub(t) || entries.binary_search(&t).is_err());
    calls.par_sort_unstable_by_key(|&(s, t)| (t, s));
    // `aa` analyses a function's callees right after it, so a stub is
    // analysed (and its flag moved) once the first function calling it
    // has been. A call is attributed to the nearest root at or before it.
    // `calls` is sorted by target: one run per stub, in parallel.
    let order = &begun.order;
    // `calls` is sorted by target: per chunk, the least time of each
    // stub's run in it.
    let parts: Vec<Vec<(u64, u32)>> = calls
        .par_chunks(1 << 14)
        .map(|c| {
            let mut out: Vec<(u64, u32)> = Vec::new();
            for &(site, target) in c {
                if !is_stub(target) {
                    continue;
                }
                let i = order.partition_point(|p| p.0 <= site);
                let t = if i == 0 { u32::MAX - 1 } else { order[i - 1].1 };
                match out.last_mut() {
                    Some(last) if last.0 == target => last.1 = last.1.min(t),
                    _ => out.push((target, t)),
                }
            }
            out
        })
        .collect();
    let mut first_call: HashMap<u64, u32> = HashMap::with_capacity(stubs.len());
    for (target, t) in parts.into_iter().flatten() {
        let e = first_call.entry(target).or_insert(t);
        *e = (*e).min(t);
    }
    Early { code, begun, raw, entries, stubs, calls, first_call }
}

/// Union of address ranges, for "is this address inside some function yet".
#[derive(Default)]
struct Coverage(BTreeMap<u64, u64>);

impl Coverage {
    /// Some address of `[s, e)` is covered.
    fn overlaps(&self, s: u64, e: u64) -> bool {
        self.0.range(..e).next_back().is_some_and(|(_, &pe)| pe > s)
    }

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
        while let Some((&k, &ke)) = self.0.range(s..=e).next() {
            self.0.remove(&k);
            e = e.max(ke);
        }
        self.0.insert(s, e);
    }
}

/// One analysed function before naming.
#[derive(Clone, Copy)]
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
    /// Created at a target found by emulation (stack arguments are counted).
    emulated: bool,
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

/// Inclusive bounds for [`FunctionTable::filtered`]; `None` leaves that end
/// of a field open.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FunctionFilter {
    pub min_size: Option<u64>,
    pub max_size: Option<u64>,
    pub min_cc: Option<i64>,
    pub max_cc: Option<i64>,
    pub min_nbbs: Option<u32>,
    pub max_nbbs: Option<u32>,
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
    /// `(offset, stack argument offsets)` of the functions with stack
    /// arguments, sorted.
    nargs: Vec<(u64, Box<[u64]>)>,
    /// References the emulation's computed branches make, as
    /// `(to, from, kind)` sorted (see [`FunctionTable::computed_xrefs_to`]).
    computed: Vec<(u64, u64, &'static str)>,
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
    /// A `case.*` function (type `loc`).
    loc: bool,
    /// Found by emulation: the only rows `nargs` can be nonzero for (in
    /// the struct's padding, so the row stays 64 bytes).
    emulated: bool,
}

/// Final blocks of some functions, by offset: pushed in offset order.
#[derive(Default)]
struct Stored {
    /// `(offset, end of its blocks in `blocks`)`, by offset.
    index: Vec<(u64, u32)>,
    blocks: Vec<Block>,
}

impl Stored {
    fn push(&mut self, offset: u64, blocks: impl Iterator<Item = Block>) {
        self.blocks.extend(blocks);
        self.index.push((offset, self.blocks.len() as u32));
    }

    fn get(&self, offset: u64) -> Option<&[Block]> {
        let i = self.index.binary_search_by_key(&offset, |p| p.0).ok()?;
        let from = if i == 0 { 0 } else { self.index[i - 1].1 as usize };
        Some(&self.blocks[from..self.index[i].1 as usize])
    }


    fn memory_bytes(&self) -> usize {
        self.index.capacity() * 16 + self.blocks.capacity() * std::mem::size_of::<Block>()
    }
}

/// The analysis inputs needed to rebuild a function's blocks on demand.
struct Model {
    entries: Vec<u64>,
    imports: Vec<fcn_cfg::Import>,
    order: Vec<(u64, u32)>,
    /// Final blocks of functions that cannot be rebuilt in isolation.
    stored: Stored,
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
        if let Some(b) = self.stored.get(offset) {
            return b.to_vec();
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
        Self::build_profile(bin, Profile::Aaa)
    }

    /// The table `profile`'s commands leave (see [`Profile`]).
    pub fn build_profile(bin: &MachOBinary, profile: Profile) -> FunctionTable {
        // On a pool thread: the many small parallel steps below then start
        // without handing work over from an outside thread each time.
        rayon::scope(|_| Self::build_on_pool(bin, profile))
    }

    fn build_on_pool(bin: &MachOBinary, profile: Profile) -> FunctionTable {
        let full = profile == Profile::Aaa;
        let lc = &bin.lc;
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
        let work = i64::try_from(words.saturating_mul(16).saturating_add(1 << 22)).unwrap_or(i64::MAX);
        let budget = AtomicI64::new(work);
        // The classes are read while everything up to the import times
        // (which need the whole flag table) is done.
        let (classes, early) = rayon::join(
            || super::classes::icj(bin),
            || {
                let (code, begun) = rayon::join(
                    || {
                        let mut code = Code::new(bin.data(), lc);
                        // (The patched slots matter to emulation alone.)
                        if full {
                            code.load_slots(lc);
                        }
                        code
                    },
                    || fcn_flags::begin(bin),
                );
                early_calls(bin, full, code, begun, &ranges, &budget)
            },
        );
        let Early { code, mut begun, raw, mut entries, stubs, calls, first_call } = early;
        // Import stubs that start with a NOP (older linkers emit
        // `nop; ldr x16, =ptr; br x16`) become functions one instruction
        // in, and renaming the function moves its `sym.imp.*` flag there
        // when `aa` reaches the stub's symbol: functions analysed before
        // see the flag at the stub, later ones at the shifted address.
        let order = std::mem::take(&mut begun.order);
        let mut flags = begun.finish(bin, classes);
        if !full {
            flags.aa_only();
        }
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
        let imports: Vec<fcn_cfg::Import> = {
            let ctx = plain.clone();
            let at = |a: u64| match order.binary_search_by_key(&a, |p| p.0) {
                Ok(i) => order[i].1,
                Err(_) => 0,
            };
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
        // (`calls` is sorted by target: one lookup per target.)
        let calls: Vec<(u64, u64)> = calls
            .par_chunk_by(|a, b| a.1 == b.1)
            .filter(|run| entries.binary_search(&run[0].1).is_err())
            .flat_map_iter(|run| run.iter().copied())
            .collect();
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
        let mut switches: Vec<Switch> = Vec::new();
        let mut fns: Vec<Func> = {
            let ctx = Ctx { entries: &entries, ..base.clone() };
            // (`aa` analyses again below, and keeps that walk's tables.)
            dedup_by_offset(analyse_fns_with(&ctx, &raw, roots, &mut store, full.then_some(&mut switches)))
        };
        let case_names: HashMap<u64, String> = if !full {
            (fns, store, switches) = aa_callees(fns, store, raw, &mut entries, &calls, &plain, &base, roots, work);
            let mut index = BlockIndex::new(&fns, &store);
            let mut times = aa_times(&fns, &index, &order, &calls);
            let ct = CallTimes { code: &code, ranges: &ranges, order: &order };
            let old = fns.len();
            let (cases, redone, takes) = apply_cases(&mut fns, &mut store, &switches, &mut entries, &base, &ct, &times);
            times.extend(cases.iter().map(|c| c.time));
            if !cases.is_empty() {
                index.replace(&fns, &store, &redone, old);
            }
            first_owner(&mut fns, &mut store, &base, &entries, &times, &takes, &switches, index);
            in_order(&mut fns, old);
            cases.into_iter().map(|c| (c.addr, c.name)).collect()
        } else {
            drop(raw);
            let time = |raw: u64| order.binary_search_by_key(&raw, |p| p.0).map_or(u32::MAX - 1, |i| order[i].1);
            let times: Vec<(u32, u32)> = fns.par_iter().map(|f| (time(f.raw), 0)).collect();
            let ct = CallTimes { code: &code, ranges: &ranges, order: &order };
            let old = fns.len();
            let (cases, _, _) = apply_cases(&mut fns, &mut store, &switches, &mut entries, &base, &ct, &times);
            in_order(&mut fns, old);
            cases.into_iter().map(|c| (c.addr, c.name)).collect()
        };
        drop(switches);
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
                stored: true, emulated: false,
            })
            .collect();
        drop(offsets);
        let mut tail_set: Vec<u64> = tails.iter().map(|f| f.raw).collect();
        tail_set.sort_unstable();
        tail_set.dedup();
        // (`aa` alone stops before `aac`: no call targets.)
        let mut kept: Vec<u64> = if !full {
            Vec::new()
        } else {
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
                    (f.addr, f.span) = (a.addr, a.span);
                    if f.naming != Naming::Case {
                        f.naming = a.naming;
                    }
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
        // Emulation: computed jump targets. The functions a round makes are
        // emulated in the next one, after every earlier function. The
        // walks of the functions so far need none of aap's: both at once.
        // (`aa` alone runs neither.)
        let emulation = full.then(|| {
            let small = lc.segments.iter().filter(|g| g.initprot & 4 != 0 && g.vmsize > 0).all(|g| g.vmsize < PRELUDE_LIMIT);
            let ((made, own), (mut jumps, mut old)) = rayon::join(
                || if small { prelude_functions(&fns, &store, &entries, &ranges, &code, &base) } else { (Vec::new(), Store::default()) },
                || {
                    rayon::join(
                        || emulated_jumps_of(&fns, &store, &code, &ranges),
                        || {
                            let mut o = OldBlocks::new(&ranges);
                            o.add(&fns, &store);
                            o
                        },
                    )
                },
            );
            let mut take = |(made, own): (Vec<Func>, Store), fns: &mut Vec<Func>, store: &mut Store, entries: &mut Vec<u64>| {
                if made.is_empty() {
                    return;
                }
                let seg = store.append(own.segs);
                let n = fns.len();
                entries.extend(made.iter().map(|f| f.addr));
                entries.sort_unstable();
                entries.dedup();
                fns.extend(made.into_iter().map(|mut f| {
                    f.span.seg += seg;
                    f
                }));
                jumps.extend(emulated_jumps_of(&fns[n..], store, &code, &ranges));
                old.add(&fns[n..], store);
            };
            take((made, own), &mut fns, &mut store, &mut entries);
            // Then the Objective-C methods our index knows where no
            // function is yet: Rizin makes none there, but they are real
            // functions. Made last, they take no code from the functions
            // Rizin makes.
            let known = known_functions(bin, &fns, &store, &entries, &ranges, &base);
            take(known, &mut fns, &mut store, &mut entries);
            (jumps, old)
        });
        // Offset order (offsets are distinct by now).
        fns.par_sort_unstable_by_key(|f| f.addr);
        if full {
            walked_into_stubs(&mut fns, &store, &code, &ranges, &order, &flags);
        }
        let mut subs: HashMap<u64, String> = HashMap::new();
        // The emulation's functions, kept apart (`fns` is not grown).
        let mut late: Vec<Func> = Vec::new();
        let name_of = |f: &Func| match f.naming {
            Naming::Case => case_names.get(&f.addr).cloned().unwrap_or_else(|| fcn_name(f.addr)),
            _ => function_name(&flags, &moved, f),
        };
        // `(br, target)` of every branch the emulation computed.
        let mut computed: Vec<(u64, u64)> = Vec::new();
        let named = match emulation {
            None => name_chunks(&fns, name_of),
            Some((jumps, mut old)) => {
                let stub_names: HashMap<u64, String> = flags
                    .import_addrs()
                    .into_iter()
                    .filter_map(|a| {
                        let n = flags.get_at(a)?;
                        let i = n.find("imp.")?;
                        Some((a, n[i + 4..].to_string()))
                    })
                    .collect();
                // The names of the functions so far need nothing the
                // emulation makes: both at once.
                let (named, ()) = rayon::join(
                    || name_chunks(&fns, name_of),
                    || {
                        let mut from = 0;
                        let mut first = Some(jumps);
                        for _ in 0..EMU_ROUNDS {
                            let n = late.len();
                            let ctx = EmuCtx { entries: &entries, code: &code, base: &base, stub_names: &stub_names };
                            let jumps = first.take().unwrap_or_else(|| emulated_jumps_of(&late[from..], &store, &code, &ranges));
                            computed.extend(jumps.iter().map(|j| (j.1, j.2)));
                            emulated_functions(jumps, &mut late, &mut store, &mut old, &ctx, &mut subs);
                            if late.len() == n {
                                break;
                            }
                            from = n;
                        }
                        drop(old);
                    },
                );
                named
            }
        };
        // Stack arguments of the functions found by emulation.
        let mut nargs: Vec<(u64, Box<[u64]>)> = late
            .par_iter()
            .with_min_len(EMU_MIN_LEN)
            .map(|f| (f.addr, stack_args(&code, &base.decoder, f.addr, store.blocks(f.span))))
            .filter(|p| !p.1.is_empty())
            .collect();
        nargs.par_sort_unstable_by_key(|p| p.0);
        let mut model = Model { entries, imports, order, stored: Stored::default(), raws: Vec::new() };

        // Offset order. The blocks are only needed for the metrics, so they
        // go before rows are built.
        late.sort_unstable_by_key(|f| f.addr);
        let late_named: Vec<String> = late
            .par_iter()
            .with_min_len(EMU_MIN_LEN)
            .map(|f| match subs.get(&f.addr) {
                Some(x) => format!("sub.{x}"),
                None => function_name(&flags, &moved, f),
            })
            .collect();
        drop(flags);
        drop(moved);
        let all: Vec<&Func> = merge_sorted(&fns, &late);
        let metrics: Vec<fcn_cfg::Metrics> =
            all.par_iter().map(|f| fcn_cfg::metrics_of(store.blocks(f.span).iter().map(Packed::block))).collect();
        // In offset order, as `all` is.
        for f in all.iter().filter(|f| f.stored) {
            model.stored.push(f.addr, store.blocks(f.span).iter().map(Packed::block));
        }
        // In offset order, as `all` is.
        model.raws = all.iter().filter(|f| f.raw != f.addr).map(|f| (f.addr, f.raw)).collect();
        drop(store);
        // The rows in offset order, the names joined into the arena: each
        // chunk of `fns` names, with the emulation's functions that fall
        // among them put in.
        let row = |f: &Func, m: &fcn_cfg::Metrics, name_start: usize, name: &str| Row {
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
            loc: f.naming == Naming::Case,
            emulated: f.emulated,
        };
        let mut rows = Vec::with_capacity(all.len());
        let size = named.iter().map(|c| c.0.len()).sum::<usize>() + late_named.iter().map(String::len).sum::<usize>();
        let mut text = String::with_capacity(size);
        let mut left = all.iter().zip(&metrics);
        let mut lates = late.iter().zip(&late_named).peekable();
        type Left<'x> = std::iter::Zip<std::slice::Iter<'x, &'x Func>, std::slice::Iter<'x, fcn_cfg::Metrics>>;
        let put_late = |text: &mut String, rows: &mut Vec<Row>, left: &mut Left, (f, n): (&Func, &String)| {
            let Some((g, m)) = left.next() else { return };
            debug_assert_eq!(f.addr, g.addr);
            rows.push(row(g, m, text.len(), n));
            text.push_str(n);
        };
        let mut i = 0;
        for (chunk, lens) in named {
            // `chunk[..copied]` is in `text`.
            let (mut copied, mut off) = (0, 0);
            for len in lens {
                let Some(f) = fns.get(i) else { break };
                while let Some(l) = lates.next_if(|l| l.0.addr < f.addr) {
                    text.push_str(&chunk[copied..off]);
                    copied = off;
                    put_late(&mut text, &mut rows, &mut left, l);
                }
                let Some((g, m)) = left.next() else { break };
                debug_assert_eq!(f.addr, g.addr);
                rows.push(row(g, m, text.len() + (off - copied), &chunk[off..off + len]));
                off += len;
                i += 1;
            }
            text.push_str(&chunk[copied..]);
        }
        for l in lates {
            put_late(&mut text, &mut rows, &mut left, l);
        }
        drop(all);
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
        let computed = computed_xrefs(&code, computed);
        FunctionTable { rows, names: text, by_name, prefix_end, by_min, by_min_prefix_max, wide, wide_prefix_end, nargs, computed, model }
    }

    /// The references to `addr` the emulation's computed branches make
    /// (none outside `aaa`), ordered by `from`: `CODE` from the `br` to
    /// its target, and `DATA` from the instruction that computed the
    /// register (an arithmetic or logical one; a target loaded from memory
    /// gets none, the load's own reference being to the slot).
    pub fn computed_xrefs_to(&self, addr: u64) -> Vec<super::axt::RzXref> {
        let lo = self.computed.partition_point(|c| c.0 < addr);
        self.computed[lo..]
            .iter()
            .take_while(|c| c.0 == addr)
            .map(|c| super::axt::RzXref { from: c.1, to: addr, kind: c.2 })
            .collect()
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

    /// The stack argument offsets of row `i` (empty for most functions).
    fn args(&self, i: usize) -> &[u64] {
        let r = &self.rows[i];
        if !r.emulated {
            return &[];
        }
        self.nargs.binary_search_by_key(&r.offset, |p| p.0).map_or(&[], |k| &self.nargs[k].1)
    }

    pub fn get(&self, i: usize) -> RzFunction {
        let r = &self.rows[i];
        let name = self.name(i);
        let args = self.args(i);
        RzFunction {
            offset: r.offset,
            name: name.to_string(),
            size: r.maxbound - r.minbound,
            realsz: r.realsz,
            noreturn: false,
            cc: r.cc,
            loops: r.loops,
            bits: 64,
            type_: if r.sym {
                "sym"
            } else if r.loc {
                "loc"
            } else {
                "fcn"
            },
            nbbs: r.nbbs,
            edges: r.edges,
            ebbs: r.ebbs,
            nargs: args.len() as u32,
            signature: signature(name, args),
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
        // Block shapes only: the patched slots matter to emulation alone.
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
        // Block shapes only: the patched slots matter to emulation alone.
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

    /// Indices of the rows, ascending, whose size (as [`get`](Self::get)
    /// reports it), `cc` and `nbbs` lie within the inclusive bounds of `f`.
    pub fn filtered(&self, f: &FunctionFilter) -> Vec<usize> {
        fn within<T: PartialOrd>(v: T, lo: Option<T>, hi: Option<T>) -> bool {
            lo.is_none_or(|lo| v >= lo) && hi.is_none_or(|hi| v <= hi)
        }
        (0..self.rows.len())
            .filter(|&i| {
                let r = &self.rows[i];
                within(r.maxbound - r.minbound, f.min_size, f.max_size)
                    && within(i64::from(r.cc), f.min_cc, f.max_cc)
                    && within(r.nbbs, f.min_nbbs, f.max_nbbs)
            })
            .collect()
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
            + self.model.stored.memory_bytes()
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

/// The names `name` gives `fns`, in parallel chunks of [`NAME_CHUNK`]:
/// one string each, with the name lengths.
fn name_chunks(fns: &[Func], name: impl Fn(&Func) -> String + Sync) -> Vec<(String, Vec<usize>)> {
    fns.par_chunks(NAME_CHUNK)
        .map(|c| {
            let mut s = String::new();
            let lens = c
                .iter()
                .map(|f| {
                    let n = name(f);
                    s.push_str(&n);
                    n.len()
                })
                .collect();
            (s, lens)
        })
        .collect()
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
    analyse_fns_with(ctx, todo, roots, store, None)
}

/// A switch table one function's walk resolved: where that analysis
/// started, the indirect jump, and the case targets in table order.
struct Switch {
    raw: u64,
    jump: u64,
    targets: Vec<u64>,
}

/// [`analyse_fns`], also handing back the switch tables the walks resolved
/// when `switches` is given (in `todo` order).
fn analyse_fns_with(ctx: &Ctx, todo: &[u64], roots: &[u64], store: &mut Store, switches: Option<&mut Vec<Switch>>) -> Vec<Func> {
    let keep = switches.is_some();
    type Part = (Vec<Func>, Vec<Vec<Packed>>, Vec<Switch>);
    let parts: Vec<Part> = todo
        .par_chunks(ANALYSE_CHUNK)
        .map(|c| {
            let mut local = Store::default();
            let mut sw = Vec::new();
            let fns = c
                .iter()
                .filter_map(|&raw| {
                    let an = fcn_cfg::analyse(ctx, raw)?;
                    if keep {
                        sw.extend(an.switches.into_iter().map(|(jump, targets)| Switch { raw, jump, targets }));
                    }
                    Some(Func {
                        raw,
                        addr: an.addr,
                        span: local.push(&an.cfg.blocks),
                        naming: an.naming,
                        from_aa: roots.binary_search(&raw).is_ok(),
                        stored: false, emulated: false,
                    })
                })
                .collect();
            (fns, local.segs, sw)
        })
        .collect();
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.0.len()).sum());
    let mut all_sw = Vec::new();
    for (fns, segs, sw) in parts {
        let base = store.append(segs);
        out.extend(fns.into_iter().map(|mut f| {
            f.span.seg += base;
            f
        }));
        all_sw.extend(sw);
    }
    if let Some(s) = switches {
        *s = all_sw;
    }
    out
}

/// `aa` analyses what every function it makes calls (recursively, as
/// `afr` does): a BL target in one of its blocks becomes a function too,
/// and so on for the new functions' calls. Worklist over the targets, each
/// analysed with the entries known so far; then every function once more,
/// cut at every entry (the order-independent end state). Returns the
/// functions (as [`dedup_by_offset`] leaves them) and their store.
#[allow(clippy::too_many_arguments)]
fn aa_callees(
    fns: Vec<Func>,
    store: Store,
    mut raw: Vec<u64>,
    entries: &mut Vec<u64>,
    calls: &[(u64, u64)],
    plain: &Ctx,
    base: &Ctx,
    roots: &[u64],
    work: i64,
) -> (Vec<Func>, Store, Vec<Switch>) {
    // The calls by site.
    let mut by_site: Vec<(u64, u64)> = calls.to_vec();
    by_site.par_sort_unstable();
    // A call to an address inside one of the calling function's blocks
    // makes no function; one into a gap between its blocks does
    // (`blocks` is sorted by start).
    let targets_in = |blocks: &[Packed]| -> Vec<u64> {
        let own = |t: u64| {
            let k = blocks.partition_point(|b| b.start <= t);
            k > 0 && t < blocks[k - 1].end()
        };
        let mut out = Vec::new();
        for b in blocks {
            let lo = by_site.partition_point(|c| c.0 < b.start);
            out.extend(by_site[lo..].iter().take_while(|c| c.0 < b.end()).map(|c| c.1).filter(|&t| !own(t)));
        }
        out
    };
    let mut seen: HashSet<u64> = raw.iter().copied().collect();
    // Only a walk that ended normally (on a return or the like, not on an
    // error such as a branch into another function) goes on to its calls.
    let follows = |f: &Func| f.naming == Naming::End;
    let mut todo: Vec<u64> = fns.par_iter().filter(|f| follows(f)).flat_map_iter(|f| targets_in(store.blocks(f.span))).collect();
    drop(fns);
    drop(store);
    while !todo.is_empty() {
        todo.par_sort_unstable();
        todo.dedup();
        todo.retain(|t| seen.insert(*t));
        if todo.is_empty() {
            break;
        }
        raw.extend(todo.iter().copied());
        let mut moved: Vec<u64> = todo.par_iter().map(|&r| fcn_cfg::skip_nops(plain, r)).collect();
        entries.append(&mut moved);
        entries.par_sort_unstable();
        entries.dedup();
        let mut round = Store::default();
        base.budget.store(work, std::sync::atomic::Ordering::Relaxed);
        let ctx = Ctx { entries, ..base.clone() };
        let found = analyse_fns(&ctx, &todo, &[], &mut round);
        todo = found.par_iter().filter(|f| follows(f)).flat_map_iter(|f| targets_in(round.blocks(f.span))).collect();
    }
    raw.par_sort_unstable();
    raw.dedup();
    // Every round analyses with the whole budget.
    base.budget.store(work, std::sync::atomic::Ordering::Relaxed);
    let mut store = Store::default();
    let ctx = Ctx { entries, ..base.clone() };
    let mut switches = Vec::new();
    let fns = dedup_by_offset(analyse_fns_with(&ctx, &raw, roots, &mut store, Some(&mut switches)));
    (fns, store, switches)
}

/// When `aa` makes each function: its root at its flag's time, or right
/// after a function calling it, whichever is first: a function's time is
/// `(root time, call depth)`, the least over its own flag and its callers'.
fn aa_times(fns: &[Func], index: &BlockIndex, order: &[(u64, u32)], calls: &[(u64, u64)]) -> Vec<(u32, u32)> {
    let time = |raw: u64| order.binary_search_by_key(&raw, |p| p.0).map_or(u32::MAX - 1, |i| order[i].1);
    let mut times: Vec<(u32, u32)> = fns.iter().map(|f| (time(f.raw), 0)).collect();
    // Call edges between functions: (caller, callee).
    let mut at: Vec<(u64, usize)> = fns.iter().enumerate().map(|(i, f)| (f.addr, i)).collect();
    at.par_sort_unstable();
    let mut edges: Vec<(usize, usize)> = calls
        .par_iter()
        .filter_map(|&(s, t)| {
            let g = at.binary_search_by_key(&t, |p| p.0).ok().map(|k| at[k].1)?;
            Some(index.functions_containing(s).into_iter().filter(move |&f| f != g).map(move |f| (f, g)))
        })
        .flatten_iter()
        .collect();
    edges.par_sort_unstable();
    edges.dedup();
    drop(at);
    // Relax until stable (depth only grows along a path, so this ends).
    for _ in 0..64 {
        let mut changed = false;
        for &(f, g) in &edges {
            let cand = (times[f].0, times[f].1.saturating_add(1));
            if cand < times[g] {
                times[g] = cand;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    times
}

/// Code two functions reach stays with the one `aa` made first (a walk
/// stops at another function's block): every function sharing a block
/// with one analysed earlier is analysed again with the earlier functions'
/// blocks in the way, and keeps those blocks. `times` are [`aa_times`];
/// `index` is of `fns` as they are; `switches` their walks' tables.
///
/// Two exceptions, where the later function takes the code over as if it
/// had been made first (`(taker, holder)` pairs):
/// - the earlier function's walk reached the later one's entry (an edge
///   or a switch case there): `aa` making the later function at a block
///   of the earlier one moves every block of the earlier one reachable
///   from it over to the new function;
/// - `takes` (sorted): the switch function's undone cases (see
///   [`case_functions`]).
#[allow(clippy::too_many_arguments)]
fn first_owner(
    fns: &mut [Func],
    store: &mut Store,
    base: &Ctx,
    entries: &[u64],
    times: &[(u32, u32)],
    takes: &[(usize, usize)],
    switches: &[Switch],
    index: BlockIndex,
) {
    // (taker, holder) where the holder, made first, reaches the taker's
    // entry.
    let reached: Vec<(usize, usize)> = {
        let mut at: Vec<(u64, usize)> = fns.par_iter().enumerate().map(|(i, f)| (f.addr, i)).collect();
        at.par_sort_unstable();
        let mut by_raw: Vec<(u64, usize)> = fns.par_iter().enumerate().map(|(i, f)| (f.raw, i)).collect();
        by_raw.par_sort_unstable();
        let mut cases: Vec<(usize, u64)> = switches
            .par_iter()
            .flat_map_iter(|sw| {
                let lo = by_raw.partition_point(|p| p.0 < sw.raw);
                by_raw[lo..].iter().take_while(|p| p.0 == sw.raw).flat_map(|p| sw.targets.iter().map(move |&t| (p.1, t)))
            })
            .collect();
        cases.par_sort_unstable();
        cases.dedup();
        let mut v: Vec<(usize, usize)> = (0..fns.len())
            .into_par_iter()
            .flat_map_iter(|g| {
                let lo = cases.partition_point(|c| c.0 < g);
                let sw = cases[lo..].iter().take_while(move |c| c.0 == g).map(|c| c.1);
                let edges = store.blocks(fns[g].span).iter().flat_map(|b| [b.jump, b.fail]).filter(|&t| t != fcn_cfg::NONE);
                let at = &at;
                edges.chain(sw).flat_map(move |t| {
                    let lo = at.partition_point(|p| p.0 < t);
                    at[lo..].iter().take_while(move |p| p.0 == t).map(|p| p.1).filter(move |&i| i != g && times[g] < times[i]).map(move |i| (i, g))
                })
            })
            .collect();
        v.par_sort_unstable();
        v.dedup();
        v
    };
    let took = |a: usize, b: usize| takes.binary_search(&(a, b)).is_ok() || reached.binary_search(&(a, b)).is_ok();
    let before = |g: usize, i: usize| took(g, i) || (!took(i, g) && times[g] < times[i]);
    let earlier = |i: usize, a: u64| index.functions_containing(a).into_iter().any(|g| g != i && before(g, i));
    let redo: Vec<usize> = (0..fns.len())
        .into_par_iter()
        .filter(|&i| store.blocks(fns[i].span).iter().any(|b| earlier(i, b.start)))
        .collect();
    type Again = (usize, Vec<Block>, Vec<(u64, Vec<u64>)>);
    let again: Vec<Again> = redo
        .par_iter()
        .filter_map(|&i| {
            let covered = |a: u64| earlier(i, a);
            let ctx = Ctx { entries, covered: Some(&covered), ..base.clone() };
            let an = fcn_cfg::analyse(&ctx, fns[i].raw)?;
            (an.addr == fns[i].addr).then_some((i, an.cfg.blocks, an.switches))
        })
        .collect();
    // A walk that reaches the inside of an earlier function's block splits
    // that block there: its tail becomes a block of its own, still the
    // earlier function's (one edge and one block more, the same cc).
    let mut cuts: Vec<(usize, u64)> = again
        .par_iter()
        .flat_map_iter(|(i, blocks, switches)| {
            let i = *i;
            let edges = blocks.iter().flat_map(|b| [b.jump, b.fail]).filter(|&t| t != fcn_cfg::NONE);
            let cases = switches.iter().flat_map(|sw| sw.1.iter().copied());
            let mut out = Vec::new();
            for t in edges.chain(cases) {
                out.extend(index.functions_containing(t).into_iter().filter(|&g| g != i && before(g, i)).map(|g| (g, t)));
            }
            out
        })
        .collect();
    cuts.par_sort_unstable();
    cuts.dedup();
    drop(index);
    let mut now: HashMap<usize, Vec<Block>> = HashMap::with_capacity(again.len());
    for (i, blocks, _) in again {
        now.insert(i, blocks);
    }
    for run in cuts.chunk_by(|a, b| a.0 == b.0) {
        let g = run[0].0;
        let blocks = now.entry(g).or_insert_with(|| store.blocks(fns[g].span).iter().map(Packed::block).collect());
        for &(_, t) in run {
            let k = blocks.partition_point(|b| b.start <= t);
            if k == 0 || blocks[k - 1].start == t || t >= blocks[k - 1].end {
                continue;
            }
            let b = blocks[k - 1];
            blocks[k - 1] = Block { start: b.start, end: t, jump: t, fail: fcn_cfg::NONE, cases: 0 };
            blocks.insert(k, Block { start: t, ..b });
        }
    }
    for (i, blocks) in now {
        fns[i].span = store.push(&blocks);
        fns[i].stored = true;
    }
}

/// A function `aa` makes at a switch case (see [`case_functions`]).
struct CaseFn {
    addr: u64,
    name: String,
    /// The earliest time of the functions holding a block there: the new
    /// function takes their code over, so it keeps their place in `aa`'s
    /// order.
    time: (u32, u32),
}

/// `aa` analyses a function's BL callees right after it: a function's
/// time is the least of its own flag's and, one call deeper, its callers'
/// (a call counted for the nearest root at or before it, not one into
/// its own root; ties go to the earlier call site).
struct CallTimes<'a> {
    code: &'a Code<'a>,
    ranges: &'a CodeRanges,
    /// Roots by address, with their `aa` times.
    order: &'a [(u64, u32)],
}

impl CallTimes<'_> {
    /// Times for the functions `need` (indices into `fns`): (root time,
    /// call depth, call site).
    fn refine(&self, fns: &[Func], need: &[usize], times: &(dyn Fn(usize) -> (u32, u32) + Sync)) -> HashMap<usize, (u32, u32, u64)> {
        let time = |a: u64| self.order.binary_search_by_key(&a, |p| p.0).map_or(u32::MAX - 1, |i| self.order[i].1);
        let root_of = |site: u64| {
            let i = self.order.partition_point(|p| p.0 <= site);
            (i > 0).then(|| self.order[i - 1].0)
        };
        // Callee root -> its callers: (caller root, site).
        let mut edges: Vec<(u64, u64, u64)> = Vec::new();
        let mut known: Vec<u64> = need.iter().map(|&i| fns[i].raw).collect();
        known.sort_unstable();
        known.dedup();
        // One level: the callers' own flag times (deeper call chains
        // over-reach: `aa`'s callee recursion is partial).
        let found = bl_calls(self.code, self.ranges, |t| known.binary_search(&t).is_ok());
        let mut callers = Vec::new();
        for (site, t) in found {
            let Some(r) = root_of(site) else { continue };
            if r != t {
                edges.push((t, r, site));
                callers.push(r);
            }
        }
        known.extend(callers);
        known.sort_unstable();
        known.dedup();
        edges.sort_unstable();
        edges.dedup();
        let mut t: HashMap<u64, (u32, u32, u64)> = known.iter().map(|&a| (a, (time(a), 0, 0))).collect();
        for &i in need {
            let (a, b) = times(i);
            let e = t.entry(fns[i].raw).or_insert((a, b, 0));
            *e = (*e).min((a, b, 0));
        }
        for _ in 0..64 {
            let mut changed = false;
            for &(callee, caller, site) in &edges {
                let c = t[&caller];
                let cand = (c.0, c.1.saturating_add(1), site);
                let e = t.get_mut(&callee).expect("every callee is known");
                if cand < *e {
                    *e = cand;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        need.iter().map(|&i| (i, t[&fns[i].raw])).collect()
    }
}

/// `aa` makes a function at a switch case that lands inside a block of a
/// function it made before the switch's own (the block is split there and
/// its tail becomes the new function, which leaves both functions). The
/// name is the first case flag set there: `case.<jump>.<n>` of the
/// earliest switch listing it, `n` the first index of that table with this
/// target; the type is `loc`.
///
/// Only cases the walk reaches before it has taken an unconditional branch
/// into another function (entry or block, or an import) are made so; the
/// walk follows fall-throughs and unconditional branches at once, walks a
/// switch's cases at once in table order, and leaves conditional branch
/// targets for after (last first) ([`case_walk`]).
///
/// Where the walk then undoes its cases (see [`case_walk`]), no function
/// is made there and the switch's function keeps the code it reached
/// through them instead: it takes the code over from the functions made
/// before it whose own walk reached one of those cases (a block starting
/// or an edge landing there), as if it had been made first. A function
/// whose block merely runs over a case keeps its code.
///
/// Returns the new functions by address, the functions that hold a block
/// at one of them (to be cut there) and the `(taker, holder)` pairs of
/// undone cases, sorted. `fns` is sorted by address.
fn case_functions(
    fns: &[Func],
    store: &Store,
    switches: &[Switch],
    entries: &[u64],
    code: &Code,
    calls: &CallTimes,
    times: &(dyn Fn(usize) -> (u32, u32) + Sync),
) -> (Vec<CaseFn>, Vec<usize>, Vec<(usize, usize)>) {
    if switches.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    debug_assert!(fns.windows(2).all(|w| w[0].addr <= w[1].addr));
    // The functions the switches are in, by start (asked of switches only).
    let mut raws: Vec<u64> = switches.iter().map(|sw| sw.raw).collect();
    raws.sort_unstable();
    raws.dedup();
    let mut by_raw: Vec<(u64, usize)> =
        fns.par_iter().enumerate().filter(|(_, f)| raws.binary_search(&f.raw).is_ok()).map(|(i, f)| (f.raw, i)).collect();
    by_raw.sort_unstable();
    let owner = |raw: u64| by_raw.binary_search_by_key(&raw, |p| p.0).ok().map(|k| by_raw[k].1);
    // (target, function holding a block containing it), for the sorted
    // `targets`.
    let held_at = |targets: &[u64]| -> Vec<(u64, usize)> {
        let mut held: Vec<(u64, usize)> = fns
            .par_iter()
            .enumerate()
            .flat_map_iter(|(g, f)| {
                store.blocks(f.span).iter().flat_map(move |b| {
                    let lo = targets.partition_point(|&t| t < b.start);
                    targets[lo..].iter().take_while(move |&&t| t < b.end()).map(move |&t| (t, g))
                })
            })
            .collect();
        held.par_sort_unstable();
        held.dedup();
        held
    };
    let range = |held: &[(u64, usize)], t: u64| {
        let lo = held.partition_point(|h| h.0 < t);
        let hi = held.partition_point(|h| h.0 <= t);
        (lo, hi)
    };
    let mut targets: Vec<u64> = switches
        .iter()
        .flat_map(|s| s.targets.iter().copied())
        .filter(|&t| t % 4 == 0 && entries.binary_search(&t).is_err())
        .collect();
    targets.par_sort_unstable();
    targets.dedup();
    if targets.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let held = held_at(&targets);
    let holders = |t: u64| {
        let (lo, hi) = range(&held, t);
        &held[lo..hi]
    };
    // The functions whose order matters: switch functions with a case
    // another function holds, and those holders.
    let mut need: Vec<usize> = switches
        .iter()
        .filter_map(|sw| {
            let s = owner(sw.raw)?;
            let mut v: Vec<usize> = sw.targets.iter().flat_map(|&t| holders(t).iter().map(|p| p.1)).filter(|&g| g != s).collect();
            if v.is_empty() {
                return None;
            }
            v.push(s);
            Some(v)
        })
        .flatten()
        .collect();
    need.sort_unstable();
    need.dedup();
    if need.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let refined: HashMap<usize, (u32, u32, u64)> = calls.refine(fns, &need, times);
    let times = |i: usize| refined.get(&i).copied().unwrap_or_else(|| {
        let (a, b) = times(i);
        (a, b, 0)
    });
    let earlier_holder = |t: u64, s: usize| holders(t).iter().any(|&(_, g)| g != s && times(g) < times(s));
    // The switch functions with a case some earlier function holds.
    let mut convs: Vec<usize> = switches
        .iter()
        .filter_map(|sw| {
            let s = owner(sw.raw)?;
            sw.targets.iter().any(|&t| earlier_holder(t, s)).then_some(s)
        })
        .collect();
    convs.sort_unstable();
    convs.dedup();
    if convs.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    // Their unconditional branch targets, to tell whether one lands in an
    // earlier function.
    let mut jumps: Vec<u64> = convs
        .iter()
        .flat_map(|&s| store.blocks(fns[s].span).iter().filter(|b| b.fail == fcn_cfg::NONE && b.jump != fcn_cfg::NONE).map(|b| b.jump))
        .collect();
    jumps.sort_unstable();
    jumps.dedup();
    let jheld = held_at(&jumps);
    let at = |a: u64| fns.binary_search_by_key(&a, |f| f.addr).ok();
    let mut by_jump: HashMap<(usize, u64), &[u64]> = HashMap::new();
    for sw in switches {
        if let Some(s) = owner(sw.raw) {
            by_jump.entry((s, sw.jump)).or_insert(&sw.targets);
        }
    }
    let mut made: Vec<u64> = Vec::new();
    let mut takes: Vec<(usize, usize)> = Vec::new();
    for &s in &convs {
        let ts = times(s);
        // An unconditional branch to `a` enters another function made
        // before this one.
        let other = |a: u64| {
            if at(a).is_some_and(|g| g != s && times(g) < ts) {
                return true;
            }
            let (lo, hi) = range(&jheld, a);
            jheld[lo..hi].iter().any(|&(_, g)| g != s && times(g) < ts)
        };
        let cases = |j: u64| by_jump.get(&(s, j)).copied();
        let (ts_made, undone) = case_walk(fns[s].addr, store.blocks(fns[s].span), code, &cases, &other, &|t| earlier_holder(t, s));
        if undone {
            // Only from a holder whose own walk reached the case (a block
            // or an edge there): one that merely runs over it keeps its
            // code.
            let reaches = |g: usize, t: u64| store.blocks(fns[g].span).iter().any(|b| b.start == t || b.jump == t || b.fail == t);
            for t in ts_made {
                takes.extend(holders(t).iter().filter(|&&(_, g)| g != s && times(g) < ts && reaches(g, t)).map(|&(_, g)| (s, g)));
            }
        } else {
            made.extend(ts_made);
        }
    }
    takes.sort_unstable();
    takes.dedup();
    made.sort_unstable();
    made.dedup();
    // Outside the code sections (a table read past its end) only in the
    // header before them, where the earlier function holds it as a case
    // of its own (in data the outcome follows `aa`'s walk of tables of
    // junk, not modelled: those stay plain).
    let lists = |g: usize, t: u64| switches.iter().any(|sw| owner(sw.raw) == Some(g) && sw.targets.contains(&t));
    let first_code = calls.ranges.0.first().map_or(0, |r| r.0);
    made.retain(|&t| {
        calls.ranges.contains(t)
            || (t < first_code
                && switches.iter().any(|sw| {
                    owner(sw.raw).is_some_and(|s| {
                        sw.targets.contains(&t) && holders(t).iter().any(|&(_, g)| g != s && times(g) < times(s) && lists(g, t))
                    })
                }))
    });
    // Their names: the earliest switch listing each.
    type Best = ((u32, u32, u64), u64, usize);
    let mut best: HashMap<u64, Best> = HashMap::with_capacity(made.len());
    for sw in switches {
        let Some(s) = owner(sw.raw) else { continue };
        let ts = times(s);
        for (n, &t) in sw.targets.iter().enumerate() {
            if made.binary_search(&t).is_err() {
                continue;
            }
            // The earliest function's; within one, its last switch's.
            let cand = (ts, sw.jump, n);
            let e = best.entry(t).or_insert(cand);
            if (cand.0, std::cmp::Reverse(cand.1)) < (e.0, std::cmp::Reverse(e.1)) {
                *e = cand;
            }
        }
    }
    let mut affected: Vec<usize> = Vec::new();
    let out = made
        .iter()
        .map(|&t| {
            let h = holders(t);
            affected.extend(h.iter().map(|p| p.1));
            let (_, jump, n) = best[&t];
            let time = h.iter().map(|p| (times(p.1).0, times(p.1).1)).min().unwrap_or((0, 0));
            CaseFn { addr: t, name: format!("case.{jump:#x}.{n}"), time }
        })
        .collect();
    affected.sort_unstable();
    affected.dedup();
    (out, affected, takes)
}

/// The cases `aa`'s walk of one function (entry `entry`, `blocks` sorted
/// by start) makes functions of: those `conv` accepts that the walk
/// reaches before an unconditional branch for which `other` holds. `cases`
/// gives a switch's targets by its jump address. `true` with them when the
/// walk undoes them all (no functions are made there then).
fn case_walk<'t>(
    entry: u64,
    blocks: &[Packed],
    code: &Code,
    cases: &dyn Fn(u64) -> Option<&'t [u64]>,
    other: &dyn Fn(u64) -> bool,
    conv: &dyn Fn(u64) -> bool,
) -> (Vec<u64>, bool) {
    #[derive(Clone, Copy, PartialEq)]
    enum Via {
        Start,
        Fall,
        Cond,
        Jump,
        Case,
    }
    enum Work<'t> {
        At(u64, Via),
        Cases(&'t [u64], usize),
    }
    let find = |a: u64| blocks.binary_search_by_key(&a, |b| b.start).ok();
    let mut seen = vec![false; blocks.len()];
    let mut made = Vec::new();
    let mut stack: Vec<Work<'t>> = vec![Work::At(entry, Via::Start)];
    let mut off = false;
    let mut armed = false;
    let mut cancel = false;
    while let Some(w) = stack.pop() {
        let (mut a, mut via) = match w {
            Work::At(a, via) => (a, via),
            Work::Cases(ts, i) => {
                if i >= ts.len() {
                    continue;
                }
                stack.push(Work::Cases(ts, i + 1));
                let t = ts[i];
                if ts[..i].contains(&t) {
                    continue;
                }
                if conv(t) {
                    if !off {
                        made.push(t);
                        armed = true;
                    }
                    continue;
                }
                (t, Via::Case)
            }
        };
        // One linear walk.
        while let Some(k) = find(a) {
            if std::mem::replace(&mut seen[k], true) {
                // A conditional branch back into the walk after a case
                // was taken over undoes them all (black-box: one such
                // diamond on the path to the switch is enough; one before
                // the switch in a branch walked first is not).
                if armed && via == Via::Cond {
                    cancel = true;
                }
                break;
            }
            let b = blocks[k];
            let last = b.end().wrapping_sub(4);
            if b.cases > 0 {
                if let Some(ts) = cases(last) {
                    stack.push(Work::Cases(ts, 0));
                    break;
                }
            }
            if b.fail != fcn_cfg::NONE {
                if b.jump != fcn_cfg::NONE {
                    stack.push(Work::At(b.jump, Via::Cond));
                }
                (a, via) = (b.fail, Via::Fall);
                continue;
            }
            let w = code.word(last);
            let uncond = w & 0xfc00_0000 == 0x1400_0000;
            if uncond && (b.jump == fcn_cfg::NONE || other(b.jump)) {
                off = true;
                break;
            }
            if b.jump == fcn_cfg::NONE {
                break;
            }
            (a, via) = (b.jump, if uncond { Via::Jump } else { Via::Fall });
        }
    }
    (made, cancel)
}

/// Makes the [`case_functions`]: their addresses become entries, the
/// functions holding a block there are analysed again (they stop there
/// now) and the new functions are appended to `fns`, in address order.
/// Returns the cases made, the functions analysed again and the
/// `(taker, holder)` pairs of [`case_functions`].
fn apply_cases(
    fns: &mut Vec<Func>,
    store: &mut Store,
    switches: &[Switch],
    entries: &mut Vec<u64>,
    base: &Ctx,
    calls: &CallTimes,
    times: &[(u32, u32)],
) -> (Vec<CaseFn>, Vec<usize>, Vec<(usize, usize)>) {
    let (cases, affected, takes) = case_functions(fns, store, switches, entries, base.code, calls, &|i| times[i]);
    if cases.is_empty() {
        return (cases, Vec::new(), takes);
    }
    // A few new entries: merged in (sorted, distinct).
    let mut add: Vec<u64> = cases.iter().map(|c| c.addr).filter(|a| entries.binary_search(a).is_err()).collect();
    add.sort_unstable();
    add.dedup();
    let mut merged = Vec::with_capacity(entries.len() + add.len());
    let mut rest = &entries[..];
    for a in add {
        let k = rest.partition_point(|&e| e < a);
        merged.extend_from_slice(&rest[..k]);
        merged.push(a);
        rest = &rest[k..];
    }
    merged.extend_from_slice(rest);
    *entries = merged;
    let ctx = Ctx { entries: &entries[..], ..base.clone() };
    let redo: Vec<u64> = affected.iter().map(|&i| fns[i].raw).collect();
    let mut redone = analyse_fns(&ctx, &redo, &[], store).into_iter().peekable();
    for &i in &affected {
        if let Some(a) = redone.next_if(|a| a.raw == fns[i].raw) {
            let f = &mut fns[i];
            (f.addr, f.span, f.naming) = (a.addr, a.span, a.naming);
        }
    }
    // The new function starts where the block was split, even on a word
    // NOP skipping would pass over (such blocks are kept: a rebuild would
    // skip).
    let at: Vec<u64> = cases.iter().map(|c| c.addr).collect();
    let no_skip = |_: u64| true;
    let made = analyse_fns(&Ctx { block_at: Some(&no_skip), ..ctx.clone() }, &at, &[], store);
    let mut made = made.into_iter().peekable();
    let mut kept = Vec::with_capacity(cases.len());
    for c in cases {
        let Some(mut f) = made.next_if(|f| f.raw == c.addr) else { continue };
        f.naming = Naming::Case;
        f.stored = fcn_cfg::skip_nops(base, f.raw) != f.raw;
        fns.push(f);
        kept.push(c);
    }
    (kept, affected, takes)
}

/// `fns[..from]` in address order and `fns[from..]` (a few) put among
/// them: all in address order, cheaply (only the functions above the
/// lowest added one move, once; the later full sorts are then of sorted
/// functions).
fn in_order(fns: &mut [Func], from: usize) {
    if from >= fns.len() {
        return;
    }
    let mut add: Vec<Func> = fns[from..].to_vec();
    add.sort_by_key(|f| f.addr);
    // From the back: the next slot takes the larger of the last old and
    // the last added function (old ones first on ties).
    let (mut i, mut w) = (from, fns.len());
    while let Some(&a) = add.last() {
        w -= 1;
        if i > 0 && fns[i - 1].addr > a.addr {
            i -= 1;
            fns[w] = fns[i];
        } else {
            fns[w] = a;
            add.pop();
        }
    }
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

/// Hits `aap` analyses in parallel at a time.
const PRELUDE_BATCH: usize = 2048;

thread_local! {
    /// The addresses an analysis found no other function's block at.
    static SEEN: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The addresses an analysis found no other function's block start at.
    static SEEN_STARTS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `v` (emptied) as sorted runs `[s, e)` of consecutive words, holding
/// every address of `v`.
fn word_runs(v: &mut Vec<u64>) -> Vec<(u64, u64)> {
    v.sort_unstable();
    v.dedup();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for &x in v.iter() {
        let e = x.saturating_add(1);
        match runs.last_mut() {
            Some(last) if x <= last.1.saturating_add(3) => last.1 = last.1.max(e),
            _ => runs.push((x, e)),
        }
    }
    v.clear();
    runs
}

/// The prelude patterns `aap` searches for, in search order, as
/// `(mask, value)`: `pacibsp`; a pre-indexed 64-bit `str`/`ldr` of x16-x30
/// (or xzr) on sp; a 64-bit `sub` (immediate) from x7/x15/x23/sp into
/// x16-x30/sp; a signed-offset or pre-indexed 64-bit `stp`/`ldp` of x16-x30
/// on x7/x15/x23/sp.
const PRELUDES: [(u32, u32); 4] =
    [(0xffff_ffff, 0xd503_237f), (0xff00_0ff0, 0xf800_0ff0), (0xff00_00f0, 0xd100_00f0), (0xff00_00f0, 0xa900_00f0)];

/// `aap`: every word in a code range matching a prelude pattern that no
/// function of `fns` holds yet becomes a function, one pattern after the
/// other. Each new function's blocks are in the way of the later hits.
/// The new functions, in order, with their blocks in a store of their own.
fn prelude_functions(fns: &[Func], store: &Store, entries: &[u64], ranges: &CodeRanges, code: &Code, base: &Ctx) -> (Vec<Func>, Store) {
    // The hits of every pattern, collected before any is analysed: in
    // address order per pattern, from 1 MiB chunks scanned in parallel.
    let hits: Vec<Vec<u64>> = {
        let mut chunks: Vec<(u64, u64)> = Vec::new();
        for &(lo, hi) in &ranges.0 {
            let mut a = lo.saturating_add(3) & !3;
            // Whole words only.
            let end = hi & !3;
            while a < end {
                let e = end.min(a.saturating_add(1 << 20));
                chunks.push((a, e));
                a = e;
            }
        }
        let per_chunk: Vec<[Vec<u64>; 4]> = chunks
            .par_iter()
            .map(|&(lo, hi)| {
                let mut out: [Vec<u64>; 4] = Default::default();
                let mut scan = |a: u64, w: u32| {
                    for (k, &(mask, value)) in PRELUDES.iter().enumerate() {
                        if w & mask == value {
                            out[k].push(a);
                        }
                    }
                };
                match code.plain(lo, hi) {
                    Some(bytes) => {
                        for (i, w) in bytes.chunks_exact(4).enumerate() {
                            scan(lo + 4 * i as u64, u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
                        }
                    }
                    None => {
                        for a in (lo..hi).step_by(4) {
                            scan(a, code.word(a));
                        }
                    }
                }
                out
            })
            .collect();
        (0..4).map(|k| per_chunk.iter().flat_map(|r| r[k].iter().copied()).collect()).collect()
    };
    functions_at(fns, store, entries, ranges, base, &hits.concat())
}

/// Every address of `at` (in this order) that no function of `fns` starts
/// at or holds in its blocks yet, and that is no entry, becomes a
/// function, analysed with the blocks of `fns` and of the functions made
/// before it in the way. The new functions, in order, with their blocks in
/// a store of their own.
fn functions_at(fns: &[Func], store: &Store, entries: &[u64], ranges: &CodeRanges, base: &Ctx, at: &[u64]) -> (Vec<Func>, Store) {
    // What every function's blocks cover: one bit per word of the code
    // ranges, up to 1 GiB of them (beyond, a map of runs).
    let mut covered = {
        let lo = ranges.0.first().map_or(0, |r| r.0) & !3;
        let hi = ranges.0.iter().map(|r| r.1).max().unwrap_or(0);
        let len = if lo < hi && hi - lo <= 1 << 30 { hi - lo } else { 0 };
        let mut c = Cover::with_map(lo, len);
        for f in fns.iter() {
            for b in store.blocks(f.span) {
                c.add(b.start, b.end());
            }
        }
        c
    };
    let mut have: HashSet<u64, AddrHash> = HashSet::with_capacity_and_hasher(fns.len(), AddrHash);
    have.extend(fns.iter().map(|f| f.addr));
    let incoming = entries;
    let held = |a: u64, have: &HashSet<u64, AddrHash>, covered: &Cover| {
        have.contains(&a) || covered.contains(a) || incoming.binary_search(&a).is_ok()
    };
    // Analysis depends on the functions in its way only through its
    // "covered?" checks. So the hits are analysed a batch at a time in
    // parallel against the functions made before the batch, noting the
    // addresses those checks said no to (as runs of words); a result
    // stands wherever none of them is covered when the hit's turn comes,
    // else the hit is analysed again then.
    let analyse = |a: u64, covered: &Cover, note: bool| {
        let cov = |x: u64| {
            let c = covered.contains(x);
            if !c && note {
                SEEN.with_borrow_mut(|v| v.push(x));
            }
            c
        };
        let ctx = Ctx { covered: Some(&cov), entries: incoming, ..base.clone() };
        if note {
            SEEN.with_borrow_mut(Vec::clear);
        }
        let an = fcn_cfg::analyse(&ctx, a);
        let runs = if note { SEEN.with_borrow_mut(word_runs) } else { Vec::new() };
        (an, runs)
    };
    let flat = at;
    let (mut made, mut own) = (Vec::new(), Store::default());
    let mut next = 0;
    let mut batch: Vec<u64> = Vec::with_capacity(PRELUDE_BATCH);
    while next < flat.len() {
        batch.clear();
        while next < flat.len() && batch.len() < PRELUDE_BATCH {
            let a = flat[next];
            next += 1;
            if !held(a, &have, &covered) {
                batch.push(a);
            }
        }
        let early: Vec<_> = batch.par_iter().map(|&a| analyse(a, &covered, true)).collect();
        for (&a, (an, runs)) in batch.iter().zip(early) {
            if held(a, &have, &covered) {
                continue;
            }
            // (Covered now and not then: covered by this batch.)
            let an = if runs.iter().any(|&(s, e)| covered.overlaps(s, e)) { analyse(a, &covered, false).0 } else { an };
            // (NOP skipping can move the start onto a function's.)
            let Some(an) = an.filter(|an| !have.contains(&an.addr)) else { continue };
            for b in &an.cfg.blocks {
                covered.add(b.start, b.end);
            }
            have.insert(an.addr);
            made.push(Func {
                raw: a,
                addr: an.addr,
                span: own.push(&an.cfg.blocks),
                naming: an.naming,
                from_aa: false,
                stored: true,
                emulated: false,
            });
        }
    }
    (made, own)
}

/// The Objective-C methods of `bin`'s own index (in address order) that
/// start in a code range where no function of `fns` starts or has a block
/// yet, made as [`functions_at`] makes them.
fn known_functions(bin: &MachOBinary, fns: &[Func], store: &Store, entries: &[u64], ranges: &CodeRanges, base: &Ctx) -> (Vec<Func>, Store) {
    let mut at: Vec<u64> =
        bin.functions.iter().filter(|f| f.source == NameSource::Objc).map(|f| f.addr).filter(|&a| a != 0 && ranges.contains(a)).collect();
    at.sort_unstable();
    at.dedup();
    functions_at(fns, store, entries, ranges, base, &at)
}

/// Functions found by emulation: every function's blocks are run (see
/// [`super::emu`]) and the computed target of each `br` in a code range
/// that no function holds yet becomes a function, analysed with every
/// earlier function's blocks in the way. The new functions do not cut the
/// ones found before (those were complete when the pass ran), so their
/// entries are not added to `entries`. Targets are taken function by
/// function in offset order, and within a function last `br` first.
/// Targets that depend on what unmapped memory reads as, or on what a
/// call returns, are not taken: Rizin's values for those do not follow a
/// rule the golden outputs show, and a phantom function costs more than a
/// missing one.
/// Rounds of the emulation pass at most (each emulates the functions the
/// one before made).
const EMU_ROUNDS: usize = 64;

/// Items per parallel task in the emulation pass at least (its later rounds
/// are small, and run inline below this).
const EMU_MIN_LEN: usize = 8;

/// Functions per task at least when their blocks go into [`OldBlocks`].
const OLD_MIN_LEN: usize = 4096;

/// Targets of the ordered emulation pass analysed again at a time.
const EMU_AHEAD: usize = 63;

/// What the emulation pass reads.
struct EmuCtx<'a, 'c> {
    entries: &'a [u64],
    code: &'a Code<'c>,
    base: &'a Ctx<'a>,
    /// Import stub address -> the import's name.
    stub_names: &'a HashMap<u64, String>,
}

/// The import a function made only of `b <import stub>` jumps to, named
/// `sub.<import>` by the emulation pass (black-box: a second such function
/// for the same import is not made; `__stack_chk_fail` keeps `fcn.`).
fn sub_import<'n>(cx: &EmuCtx<'_, '_>, an: &fcn_cfg::Analysed, names: &'n HashMap<u64, String>) -> Option<&'n str> {
    let [b] = an.cfg.blocks.as_slice() else { return None };
    if b.start != an.addr || b.end != an.addr.wrapping_add(4) {
        return None;
    }
    let w = cx.code.word(an.addr);
    if w & 0xfc00_0000 != 0x1400_0000 {
        return None;
    }
    let off = (((w & 0x03ff_ffff) << 6) as i32 >> 4) as i64;
    let t = an.addr.wrapping_add_signed(off);
    names.get(&t).map(String::as_str).filter(|n| *n != "__stack_chk_fail")
}

/// Whether `w` is a `br` (the indirect jumps the emulation reports).
fn is_br(w: u32) -> bool {
    w & 0xfe00_0000 == 0xd600_0000 && matches!((w >> 21) & 0xf, 0 | 8)
}

/// The words of code [`super::emu::needed_words`] takes at a time.
const NEEDED_PIECE: u64 = 1 << 15;

/// [`super::emu::needed_words`] of each span `[lo, hi]` (sorted, apart),
/// in pieces at once (a piece taken as if everything counted after it
/// keeps more words, never fewer); with `all_after`, as if everything
/// counted after each span too.
fn needed_words(code: &Code, spans: &[(u64, u64)], all_after: bool) -> Vec<(u64, u32)> {
    let mut pieces: Vec<(u64, u64, bool)> = Vec::new();
    for &(lo, hi) in spans {
        let mut a = lo & !3;
        while a <= hi {
            match a.checked_add(4 * NEEDED_PIECE).filter(|&e| e <= hi) {
                Some(e) => {
                    pieces.push((a, e - 4, true));
                    a = e;
                }
                None => {
                    pieces.push((a, hi, all_after));
                    break;
                }
            }
        }
    }
    pieces.par_iter().flat_map_iter(|&(lo, hi, more)| super::emu::needed_words(code, lo, hi, more)).collect()
}

/// The `br` targets the walks of `src` reach: `(function, br, target)`.
fn emulated_jumps_of(src: &[Func], store: &Store, code: &Code, ranges: &CodeRanges) -> Vec<(u64, u64, u64)> {
    let st: &Store = store;
    let any_br = |f: &Func| st.blocks(f.span).iter().map(Packed::block).any(|b| b.end > b.start && is_br(code.word(b.end.wrapping_sub(4))));
    // Each function whose walk first runs straight up to its entry from a
    // lower block (see `run_flow`): `(entry, that block, whether it has a
    // `br` of its own)`, by entry.
    let mut below: Vec<(u64, u64, bool)> = src
        .par_iter()
        .with_min_len(EMU_MIN_LEN)
        .filter_map(|f| {
            let lo = st.blocks(f.span).iter().map(|b| b.start).min()?;
            (lo < f.addr && f.addr - lo < super::emu::SWEEP_MAX).then(|| (f.addr, lo, any_br(f)))
        })
        .collect();
    below.par_sort_unstable();
    below.dedup_by_key(|b| b.0);
    // Bounded as the walks are (every code word many times over, which
    // real binaries do not come near): past that, by entry, a function's
    // walk starts at its entry.
    let code_words: u64 = ranges.0.iter().map(|&(lo, hi)| (hi - lo) / 4).sum();
    let mut left = code_words.saturating_mul(16).saturating_add(1 << 22);
    below.retain(|b| {
        let n = (b.0 - b.1) / 4;
        left.checked_sub(n).map(|l| left = l).is_some()
    });
    // A function without a `br` of its own reports only what its run
    // reaches. Runs go over the same code again and again, so only the
    // words that can change a target are stepped (`needed_words`, over all
    // of it at once), and runs from the same block go the same way: one
    // run per start, as far as the farthest of them needs.
    let mut spans: Vec<(u64, u64)> = below.iter().filter(|b| !b.2).map(|b| (b.1 & !3, b.0.saturating_sub(4))).collect();
    spans.par_sort_unstable();
    spans.dedup_by(|b, a| {
        if b.0 <= a.1.saturating_add(4) {
            a.1 = a.1.max(b.1);
            true
        } else {
            false
        }
    });
    let words = if spans.is_empty() { Vec::new() } else { needed_words(code, &spans, false) };
    let brs: Vec<u64> = words.iter().filter(|w| is_br(w.1)).map(|w| w.0).collect();
    let mut runs: Vec<(u64, u64)> = below
        .iter()
        .filter(|b| !b.2)
        .filter_map(|&(addr, lo, _)| {
            let i = brs.partition_point(|&p| p < addr);
            let p = *brs[..i].last()?;
            (p >= lo).then_some((lo, p))
        })
        .collect();
    runs.par_sort_unstable();
    runs.dedup_by(|b, a| {
        if a.0 == b.0 {
            a.1 = a.1.max(b.1);
            true
        } else {
            false
        }
    });
    let swept: Vec<Vec<(u64, u64)>> = runs
        .par_iter()
        .map_init(
            || super::emu::Emu::new(code),
            |e, &(lo, last)| {
                let i = words.partition_point(|x| x.0 < lo);
                let j = words.partition_point(|x| x.0 <= last);
                let mut out = Vec::new();
                e.reset();
                e.steps(&words[i..j], &mut out);
                out
            },
        )
        .collect();
    // A function with a `br` of its own walks on from its run's state:
    // the words its run must step for that state to be stepping every
    // word's.
    let own: Vec<(u64, Vec<(u64, u32)>)> =
        below.par_iter().filter(|b| b.2).map(|&(addr, lo, _)| (addr, needed_words(code, &[(lo, addr.saturating_sub(4))], true))).collect();
    let keep = |pc: u64, t: u64| -> bool {
        // The unoptimised switch shape: Rizin's target there is a filler
        // slide into the table's data words (kept out by decision), so the
        // `br` makes nothing.
        table_end(code, pc).is_none() && t & 3 == 0 && ranges.contains(t) && code.exec(t)
    };
    src.par_iter()
        .with_min_len(EMU_MIN_LEN)
        .map_init(
            || (super::emu::Emu::new(code), Vec::new(), Vec::new()),
            |(e, blocks, out), f| {
                if !any_br(f) {
                    let Ok(k) = below.binary_search_by_key(&f.addr, |b| b.0) else { return Vec::new() };
                    let Ok(r) = runs.binary_search_by_key(&below[k].1, |r| r.0) else { return Vec::new() };
                    return swept[r].iter().take_while(|j| j.0 < f.addr).filter(|j| keep(j.0, j.1)).map(|&(pc, t)| (f.addr, pc, t)).collect();
                }
                blocks.clear();
                blocks.extend(st.blocks(f.span).iter().map(Packed::block));
                out.clear();
                e.reset();
                e.entry = f.addr;
                // The run up to the entry is `own`'s (none past the bound).
                if let Ok(k) = own.binary_search_by_key(&f.addr, |o| o.0) {
                    e.steps(&own[k].1, out);
                }
                e.sweep = false;
                e.run(blocks, out);
                e.sweep = true;
                out.iter().filter(|j| keep(j.0, j.1)).map(|&(pc, t)| (f.addr, pc, t)).collect::<Vec<_>>()
            },
        )
        .flat_map_iter(|v| v)
        .collect()
}

fn emulated_functions(
    mut jumps: Vec<(u64, u64, u64)>,
    late: &mut Vec<Func>,
    store: &mut Store,
    old: &mut OldBlocks,
    cx: &EmuCtx<'_, '_>,
    subs: &mut HashMap<u64, String>,
) {
    let (entries, base) = (cx.entries, cx.base);
    let n = late.len();
    if jumps.is_empty() {
        return;
    }
    // Function by function in offset order, each in the order its walk
    // reached the `br`s (black-box: the first target reached becomes a
    // function first).
    jumps.par_sort_by_key(|j| j.0);
    let in_old = |a: u64| old.inside(a);
    let old_start = |a: u64| old.starts(a);
    // Each target analysed in parallel against the earlier functions
    // alone; a result is kept below only where no function of this pass
    // came in its way, else it is analysed again.
    let mut seen: HashSet<u64> = HashSet::with_capacity(jumps.len());
    // (target, the function whose walk reached it first).
    let targets: Vec<(u64, u64)> = jumps
        .iter()
        .map(|j| (j.2, j.0))
        // Black-box: no function is made at a target whose word does not
        // decode.
        .filter(|&(t, _)| seen.insert(t) && !old.entry(t) && !in_old(t) && fcn_cfg::valid(cx.code.word(t), &base.decoder))
        .collect();
    drop(seen);
    let mut alone: Vec<Option<fcn_cfg::Analysed>> = targets
        .par_iter()
        .with_min_len(EMU_MIN_LEN)
        .map(|&(t, _)| {
            let bat = |x: u64| old_start(x);
            let ctx = Ctx { covered: Some(&in_old), block_at: Some(&bat), entries, ..base.clone() };
            fcn_cfg::analyse(&ctx, t)
        })
        .collect();
    // No block meets what `p` holds. Touching blocks are checked as one run.
    let clear = |an: &fcn_cfg::Analysed, p: &Made| {
        let free = |s: u64, e: u64| !p.covered.overlaps(s, e.max(s + 1)) && !p.bare.iter().any(|&x| s <= x && x <= e);
        let mut run: Option<(u64, u64)> = None;
        for b in &an.cfg.blocks {
            if b.end > b.start {
                match run {
                    Some((s, e)) if e == b.start => run = Some((s, b.end)),
                    Some((s, e)) => {
                        if !free(s, e) {
                            return false;
                        }
                        run = Some((b.start, b.end));
                    }
                    None => run = Some((b.start, b.end)),
                }
            } else if !free(b.start, b.end) {
                return false;
            }
        }
        run.is_none_or(|(s, e)| free(s, e))
    };
    let again = |t: u64, p: &Made| {
        let cov = |x: u64| in_old(x) || p.covered.contains(x);
        let bat = |x: u64| old_start(x) || p.starts.contains(&x);
        let ctx = Ctx { covered: Some(&cov), block_at: Some(&bat), entries, ..base.clone() };
        fcn_cfg::analyse(&ctx, t)
    };
    // `again` noting the addresses its checks said no to: the result is
    // `again`'s for any later `p` none of them is in (`p` only grows).
    let again_noted = |t: u64, p: &Made| -> Noted {
        let cov = |x: u64| {
            let c = in_old(x) || p.covered.contains(x);
            if !c {
                SEEN.with_borrow_mut(|v| v.push(x));
            }
            c
        };
        let bat = |x: u64| {
            let c = old_start(x) || p.starts.contains(&x);
            if !c {
                SEEN_STARTS.with_borrow_mut(|v| v.push(x));
            }
            c
        };
        let ctx = Ctx { covered: Some(&cov), block_at: Some(&bat), entries, ..base.clone() };
        SEEN.with_borrow_mut(Vec::clear);
        SEEN_STARTS.with_borrow_mut(Vec::clear);
        let an = fcn_cfg::analyse(&ctx, t);
        Noted { an, runs: SEEN.with_borrow_mut(word_runs), starts: SEEN_STARTS.with_borrow_mut(std::mem::take) }
    };
    let still = |n: &Noted, p: &Made| {
        !n.runs.iter().any(|&(s, e)| p.covered.overlaps(s, e)) && !n.starts.iter().any(|x| p.starts.contains(x))
    };
    // Whether `an` becomes a function after those of `p`: it starts no
    // function yet and, as a lone `b` to an import stub, is the first for
    // its import.
    let keeps = |an: &fcn_cfg::Analysed, p: &Made, subs: &HashMap<u64, String>| -> Option<Option<String>> {
        if old.entry(an.addr) || p.have.contains(&an.addr) {
            return None;
        }
        match sub_import(cx, an, cx.stub_names) {
            Some(imp) if subs.values().any(|v| v == imp) || p.subs.iter().any(|v| v.1 == imp) => None,
            Some(imp) => Some(Some(imp.to_string())),
            None => Some(None),
        }
    };
    // The targets one walk reached, in order, made into functions against
    // each other alone (in parallel across walks). Kept below wherever
    // that is what making them in order against everything gives: the
    // same function from the same earlier functions, or one whose blocks
    // meet none of the functions made since (its analysis never saw them).
    let groups: Vec<(usize, usize)> = {
        let mut g = Vec::new();
        let mut i = 0;
        while i < targets.len() {
            let mut j = i + 1;
            while j < targets.len() && targets[j].1 == targets[i].1 {
                j += 1;
            }
            g.push((i, j));
            i = j;
        }
        g
    };
    let local: Vec<Vec<Local>> = groups
        .par_iter()
        .with_min_len(EMU_MIN_LEN)
        .map(|&(i, j)| {
            let mut p = Made::default();
            let mut out = Vec::with_capacity(j - i);
            for k in i..j {
                let t = targets[k].0;
                if old.entry(t) || p.have.contains(&t) || p.covered.contains(t) {
                    out.push(Local { an: Src::Skip, made: false });
                    continue;
                }
                let an = match &alone[k] {
                    Some(an) if clear(an, &p) => Src::Alone,
                    None if p.covered.is_empty() && p.bare.is_empty() => {
                        out.push(Local { an: Src::Skip, made: false });
                        continue;
                    }
                    _ => Src::Again(again(t, &p)),
                };
                let x = match &an {
                    Src::Alone => alone[k].as_ref(),
                    Src::Again(x) => x.as_ref(),
                    Src::Skip => None,
                };
                let made = match x.and_then(|x| keeps(x, &p, subs).map(|imp| (x, imp))) {
                    Some((x, imp)) => {
                        p.add(x, imp);
                        true
                    }
                    None => false,
                };
                out.push(Local { an, made });
            }
            out
        })
        .collect();
    let mut p = Made { covered: Cover::with_map(old.lo, old.len), ..Made::default() };
    let mut noted: Vec<Option<Noted>> = (0..targets.len()).map(|_| None).collect();
    for (&(i, j), local) in groups.iter().zip(local) {
        let mut same = true;
        for (k, l) in (i..j).zip(local) {
            let t = targets[k].0;
            if old.entry(t) || p.have.contains(&t) || p.covered.contains(t) {
                same &= !l.made;
                continue;
            }
            let analysed = match alone[k].take() {
                Some(an) if clear(&an, &p) => Some(an),
                None if p.covered.is_empty() && p.bare.is_empty() => None,
                _ => match l.an {
                    Src::Again(Some(an)) if same && clear(&an, &p) => Some(an),
                    _ => {
                        same = false;
                        match noted[k].take() {
                            Some(n) if still(&n, &p) => n.an,
                            _ => {
                                // This and the next targets that will need
                                // analysing again, in parallel against `p`.
                                let mut ahead: Vec<usize> = vec![k];
                                ahead.extend(
                                    (k + 1..targets.len().min(k + 1 + 4 * EMU_AHEAD))
                                        .filter(|&j| {
                                            let t = targets[j].0;
                                            !(old.entry(t) || p.have.contains(&t) || p.covered.contains(t))
                                                && alone[j].as_ref().is_none_or(|an| !clear(an, &p))
                                        })
                                        .take(EMU_AHEAD),
                                );
                                let got: Vec<Noted> =
                                    ahead.par_iter().map(|&j| again_noted(targets[j].0, &p)).collect();
                                let mut got = got.into_iter();
                                let mine = got.next().and_then(|n| n.an);
                                for (&j, n) in ahead[1..].iter().zip(got) {
                                    noted[j] = Some(n);
                                }
                                mine
                            }
                        }
                    }
                },
            };
            let made = analysed.as_ref().and_then(|an| keeps(an, &p, subs).map(|imp| (an, imp)));
            same &= made.is_some() == l.made;
            let Some((an, imp)) = made else { continue };
            p.add(an, imp);
            late.push(Func { raw: t, addr: an.addr, span: store.push(&an.cfg.blocks), naming: an.naming, from_aa: false, stored: true, emulated: true });
        }
    }
    for (a, imp) in p.subs {
        subs.insert(a, imp);
    }
    old.add(&late[n..], store);
}

/// Covered addresses: a [`Coverage`], or for many blocks one bit per
/// 4-byte word of `[lo, lo + len)` with the other blocks in a
/// [`Coverage`].
#[derive(Default)]
struct Cover {
    lo: u64,
    len: u64,
    bits: Vec<u64>,
    odd: Coverage,
    any: bool,
}

impl Cover {
    fn with_map(lo: u64, len: u64) -> Cover {
        let n = usize::try_from((len >> 2).div_ceil(64)).unwrap_or(0);
        Cover { lo, len: if n == 0 { 0 } else { len }, bits: vec![0; n], odd: Coverage::default(), any: false }
    }

    fn mapped(&self, s: u64, e: u64) -> bool {
        (s | e) & 3 == 0 && s >= self.lo && e <= self.lo + self.len && !self.bits.is_empty()
    }

    fn is_empty(&self) -> bool {
        !self.any
    }

    fn add(&mut self, s: u64, e: u64) {
        self.any = true;
        if !self.mapped(s, e) {
            self.odd.add(s, e);
            return;
        }
        let (mut k, j) = ((s - self.lo) >> 2, (e - self.lo) >> 2);
        while k < j {
            let w = k >> 6;
            let from = k & 63;
            let to = (j - (w << 6)).min(64);
            self.bits[w as usize] |= if to - from == 64 { u64::MAX } else { ((1u64 << (to - from)) - 1) << from };
            k = (w + 1) << 6;
        }
    }

    fn contains(&self, a: u64) -> bool {
        if self.odd.contains(a) {
            return true;
        }
        let Some(d) = a.checked_sub(self.lo).filter(|&d| d < self.len) else { return false };
        let i = d >> 2;
        self.bits[(i >> 6) as usize] >> (i & 63) & 1 == 1
    }

    /// Some address of `[s, e)` is covered (`e > s`).
    fn overlaps(&self, s: u64, e: u64) -> bool {
        if self.odd.overlaps(s, e) {
            return true;
        }
        if self.bits.is_empty() {
            return false;
        }
        // The words of the map that meet [s, e).
        let top = self.lo + self.len;
        let (s, e) = (s.max(self.lo), e.min(top));
        if s >= e {
            return false;
        }
        let (mut k, j) = ((s - self.lo) >> 2, ((e - 1 - self.lo) >> 2) + 1);
        while k < j {
            let w = k >> 6;
            let from = k & 63;
            let to = (j - (w << 6)).min(64);
            let m = if to - from == 64 { u64::MAX } else { ((1u64 << (to - from)) - 1) << from };
            if self.bits[w as usize] & m != 0 {
                return true;
            }
            k = (w + 1) << 6;
        }
        false
    }
}

/// The functions an emulation pass has made so far: what their blocks
/// cover, where they start, their entries and their `sub.` imports.
#[derive(Default)]
struct Made {
    covered: Cover,
    starts: HashSet<u64, AddrHash>,
    /// Starts of empty blocks (not in `covered`).
    bare: Vec<u64>,
    have: HashSet<u64, AddrHash>,
    subs: Vec<(u64, String)>,
}

impl Made {
    fn add(&mut self, an: &fcn_cfg::Analysed, imp: Option<String>) {
        // Blocks are sorted and disjoint: touching ones go in as one run.
        let mut run: Option<(u64, u64)> = None;
        for b in &an.cfg.blocks {
            if b.end > b.start {
                run = match run {
                    Some((s, e)) if e == b.start => Some((s, b.end)),
                    Some((s, e)) => {
                        self.covered.add(s, e);
                        Some((b.start, b.end))
                    }
                    None => Some((b.start, b.end)),
                };
            } else {
                self.bare.push(b.start);
            }
            self.starts.insert(b.start);
        }
        if let Some((s, e)) = run {
            self.covered.add(s, e);
        }
        self.have.insert(an.addr);
        if let Some(imp) = imp {
            self.subs.push((an.addr, imp));
        }
    }
}

/// An analysis with the addresses its checks found nothing at: as runs of
/// words for "covered", one by one for "a block starts here".
struct Noted {
    an: Option<fcn_cfg::Analysed>,
    runs: Vec<(u64, u64)>,
    starts: Vec<u64>,
}

/// One target made against its own walk's targets alone: which analysis
/// it took and whether it became a function.
struct Local {
    an: Src,
    made: bool,
}

enum Src {
    /// Not analysed: already held, or nothing to analyse it against.
    Skip,
    /// The parallel analysis against the earlier functions alone.
    Alone,
    /// Analysed again against the functions made before it.
    Again(Option<fcn_cfg::Analysed>),
}

/// `a` and `b`, both sorted by distinct offsets, as one list in offset order.
fn merge_sorted<'f>(a: &'f [Func], b: &'f [Func]) -> Vec<&'f Func> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if j == b.len() || (i < a.len() && a[i].addr < b[j].addr) {
            out.push(&a[i]);
            i += 1;
        } else {
            out.push(&b[j]);
            j += 1;
        }
    }
    out
}

/// The blocks of every function found before the emulation pass: which
/// addresses they hold and where they start.
struct OldBlocks {
    /// One bit per 4-byte word of the code ranges `[lo, lo + len)`, for
    /// the aligned blocks inside them.
    lo: u64,
    len: u64,
    inside: Vec<AtomicU64>,
    start: Vec<AtomicU64>,
    /// Function entries, the same way.
    entry: Vec<AtomicU64>,
    /// The other blocks and entries, sorted.
    odd: Spans,
    odd_entries: Vec<u64>,
}

/// Blocks as `(start, end)` sorted, with the running maximum of the ends.
struct Spans {
    spans: Vec<(u64, u64)>,
    reach: Vec<u64>,
}

impl Spans {
    fn new(mut spans: Vec<(u64, u64)>) -> Spans {
        spans.par_sort_unstable();
        let mut top = 0u64;
        let reach = spans
            .iter()
            .map(|p| {
                top = top.max(p.1);
                top
            })
            .collect();
        Spans { spans, reach }
    }

    fn inside(&self, a: u64) -> bool {
        let k = self.spans.partition_point(|p| p.0 <= a);
        k > 0 && a < self.reach[k - 1]
    }

    fn starts(&self, a: u64) -> bool {
        self.spans.binary_search_by_key(&a, |p| p.0).is_ok()
    }
}

impl OldBlocks {
    fn new(ranges: &CodeRanges) -> OldBlocks {
        let lo = ranges.0.first().map_or(0, |r| r.0) & !3;
        let hi = ranges.0.iter().map(|r| r.1).max().unwrap_or(0);
        // The bit maps cover at most 1 GiB of code; past that every block
        // goes to the sorted list.
        let len = if lo < hi && hi - lo <= 1 << 30 { hi - lo } else { 0 };
        let n = usize::try_from((len >> 2).div_ceil(64)).unwrap_or(0);
        let words = || (0..n).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
        let (inside, start, entry) = (words(), words(), words());
        OldBlocks { lo, len, inside, start, entry, odd: Spans::new(Vec::new()), odd_entries: Vec::new() }
    }

    /// Adds the entries and blocks of `fns`.
    fn add(&mut self, fns: &[Func], store: &Store) {
        let (lo, len) = (self.lo, self.len);
        let (inside, start, entry) = (&self.inside, &self.start, &self.entry);
        let fits = |s: u64, e: u64| (s | e) & 3 == 0 && s >= lo && e <= lo + len;
        let odd_entries: Vec<u64> = fns
            .par_iter()
            .with_min_len(OLD_MIN_LEN)
            .map(|f| f.addr)
            .filter(|&a| {
                if !fits(a, a) || a == lo + len {
                    return true;
                }
                let i = (a - lo) >> 2;
                entry[(i >> 6) as usize].fetch_or(1 << (i & 63), Ordering::Relaxed);
                false
            })
            .collect();
        // Store order: the blocks are read front to back.
        let odd: Vec<(u64, u64)> = fns
            .par_iter()
            .with_min_len(OLD_MIN_LEN)
            .flat_map_iter(|f| store.blocks(f.span).iter().map(|b| (b.start, b.end())))
            .filter(|&(s, e)| {
                if !fits(s, e) || s == e {
                    return true;
                }
                let (i, j) = ((s - lo) >> 2, (e - lo) >> 2);
                start[(i >> 6) as usize].fetch_or(1 << (i & 63), Ordering::Relaxed);
                let mut k = i;
                while k < j {
                    let w = k >> 6;
                    let from = k & 63;
                    let to = (j - (w << 6)).min(64);
                    let bits = if to - from == 64 { u64::MAX } else { ((1u64 << (to - from)) - 1) << from };
                    inside[w as usize].fetch_or(bits, Ordering::Relaxed);
                    k = (w + 1) << 6;
                }
                false
            })
            .collect();
        if !odd_entries.is_empty() {
            self.odd_entries.extend(odd_entries);
            self.odd_entries.par_sort_unstable();
        }
        if !odd.is_empty() {
            let mut all = std::mem::take(&mut self.odd.spans);
            all.extend(odd);
            self.odd = Spans::new(all);
        }
    }

    fn bit(&self, m: &[AtomicU64], a: u64) -> bool {
        let Some(i) = a.checked_sub(self.lo).map(|d| d >> 2) else { return false };
        usize::try_from(i >> 6).ok().and_then(|w| m.get(w)).is_some_and(|x| x.load(Ordering::Relaxed) >> (i & 63) & 1 == 1)
    }

    /// `a` lies in a block.
    fn inside(&self, a: u64) -> bool {
        self.bit(&self.inside, a) || self.odd.inside(a)
    }

    /// A function starts at `a`.
    fn entry(&self, a: u64) -> bool {
        (a & 3 == 0 && self.bit(&self.entry, a)) || self.odd_entries.binary_search(&a).is_ok()
    }

    /// A block starts at `a`.
    fn starts(&self, a: u64) -> bool {
        (a & 3 == 0 && self.bit(&self.start, a)) || self.odd.starts(a)
    }
}

/// For the unoptimised switch shape ending at the `br` at `pc`
/// (`adrp xP; add xP, xP, #lo; adr xB; ldrsw xJ, [xP, xI, lsl #2];
/// add xT, xB, xJ; br xT`, bounded by an earlier `subs x, x, #N`): the
/// address of the table's last entry, `P + 4N`.
fn table_end(code: &Code, pc: u64) -> Option<(u64, u64)> {
    let w = |k: u64| code.word(pc.wrapping_sub(4 * k));
    let (add, ld, adr, lo, hi) = (w(1), w(2), w(3), w(4), w(5));
    let br = w(0);
    if br & 0xffff_fc1f != 0xd61f_0000 || add & 0xffe0_fc00 != 0x8b00_0000 || ld & 0xffe0_fc00 != 0xb8a0_7800 {
        return None;
    }
    let (t, b, j) = (add & 31, (add >> 5) & 31, (add >> 16) & 31);
    let (lj, lp) = (ld & 31, (ld >> 5) & 31);
    if (br >> 5) & 31 != t || lj != j || adr & 0x9f00_0000 != 0x1000_0000 || adr & 31 != b {
        return None;
    }
    if lo & 0xff80_0000 != 0x9100_0000 || lo & 31 != lp || (lo >> 5) & 31 != lp || hi & 0x9f00_0000 != 0x9000_0000 || hi & 31 != lp {
        return None;
    }
    let at = pc.wrapping_sub(20);
    let imm = ((i64::from((hi >> 5) & 0x7ffff) << 2 | i64::from((hi >> 29) & 3)) << 43) >> 43;
    let table = (at & !0xfff).wrapping_add((imm << 12) as u64).wrapping_add(u64::from((lo >> 10) & 0xfff));
    for k in 6..16 {
        let c = w(k);
        if c & 0xffc0_0000 == 0xf100_0000 {
            return Some((table, table.wrapping_add(4 * u64::from((c >> 10) & 0xfff))));
        }
    }
    None
}

/// Rizin's argument count for a function found by emulation: the distinct
/// positive offsets from the entry stack pointer that its walk reads through
/// `sp` (or takes the address of), with the stack pointer moved only by
/// `add`/`sub sp, sp, #imm`. Blocks are visited in analysis order (depth
/// first, jump before fall-through); a block cut short by another
/// function's code continues to the next control transfer, as the walk did.
fn stack_args(code: &Code, decoder: &InstDecoder, entry: u64, blocks: &[Packed]) -> Box<[u64]> {
    let mut bl: Vec<Block> = blocks.iter().map(Packed::block).collect();
    bl.sort_unstable_by_key(|b| b.start);
    let find = |a: u64| bl.binary_search_by_key(&a, |b| b.start).ok();
    let mut done = vec![false; bl.len()];
    let mut seen: Vec<i64> = Vec::new();
    // (block, stack pointer delta on entry); the delta follows each path.
    let mut stack: Vec<(usize, i64)> = find(entry).map(|i| (i, 0)).into_iter().collect();
    let mut case_delta = 0i64;
    let mut rest = 0usize;
    loop {
        let (i, mut delta) = match stack.pop() {
            Some(p) => p,
            None => {
                // Blocks only reached through switch cases.
                while rest < bl.len() && done[rest] {
                    rest += 1;
                }
                if rest == bl.len() {
                    break;
                }
                (rest, case_delta)
            }
        };
        if std::mem::replace(&mut done[i], true) {
            continue;
        }
        let b = &bl[i];
        let cut = b.end > b.start
            && !fcn_cfg::ends_walk(code.word(b.end - 4), b.end - 4, decoder)
            && find(b.end).is_none();
        let mut a = b.start;
        let mut extra = 0u32;
        loop {
            let w = code.word(a);
            if a >= b.end {
                extra += 1;
                if !cut || extra > 4096 || fcn_cfg::ends_walk(w, a, decoder) {
                    break;
                }
            }
            a += 4;
            if (w >> 5) & 31 != 31 {
                continue;
            }
            let at = if w & 0xff00_0000 & !(1 << 30) == 0x9100_0000 {
                // add/sub (immediate), 64-bit, from sp
                let imm = i64::from((w >> 10) & 0xfff) << if w & (1 << 22) != 0 { 12 } else { 0 };
                let sub = w & (1 << 30) != 0;
                if w & 31 == 31 {
                    delta += if sub { -imm } else { imm };
                    continue;
                }
                if sub {
                    continue;
                }
                imm
            } else if w & 0x3b00_0000 == 0x3900_0000 {
                // load register (unsigned immediate)
                let opc = (w >> 22) & 3;
                if opc == 0 {
                    continue;
                }
                let scale = if w & (1 << 26) != 0 && opc & 2 != 0 { 4 } else { w >> 30 };
                i64::from((w >> 10) & 0xfff) << scale
            } else if w & 0x3b20_0000 == 0x3800_0000 {
                // load register (unscaled, pre- or post-indexed): the immediate
                if (w >> 22) & 3 == 0 {
                    continue;
                }
                i64::from(((w >> 12) & 0x1ff) as i32) << 55 >> 55
            } else if w & 0x3a00_0000 == 0x2800_0000 {
                // load pair: the scaled immediate
                if w & (1 << 22) == 0 {
                    continue;
                }
                let opc = w >> 30;
                let scale = if w & (1 << 26) != 0 { 2 + opc } else { 2 + (opc >> 1) };
                (i64::from(((w >> 15) & 0x7f) as i32) << 57 >> 57) << scale
            } else {
                continue;
            };
            let at = delta + at;
            if at > 0 && !seen.contains(&at) {
                seen.push(at);
            }
        }
        if b.cases > 0 {
            case_delta = delta;
        }
        for t in [b.fail, b.jump] {
            if let Some(k) = find(t).filter(|&k| !done[k]) {
                stack.push((k, delta));
            }
        }
    }
    let mut seen: Vec<u64> = seen.into_iter().map(|a| a as u64).collect();
    seen.sort_unstable();
    seen.into_boxed_slice()
}

/// Rizin's `signature` for a function of no known type: its name and its
/// stack arguments, `name(unknown_t arg_10h, unknown_t arg_20h);`.
fn signature(name: &str, args: &[u64]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(name.len() + 3 + args.len() * 20);
    s.push_str(name);
    s.push('(');
    for (k, a) in args.iter().enumerate() {
        if k > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "unknown_t arg_{a:x}h");
    }
    s.push_str(");");
    s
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
        Naming::First | Naming::Case => first(),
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
    /// Functions whose blocks here are stale (by function; empty when
    /// none are), and the index of their blocks now and of functions added
    /// since, with the end of its last-ending block: see [`Self::replace`].
    gone: Vec<bool>,
    extra: Option<(Box<BlockIndex>, u64)>,
}

impl BlockIndex {
    fn new(fns: &[Func], store: &Store) -> BlockIndex {
        Self::of(fns, store, 0..fns.len())
    }

    /// The index of the blocks of `fns[i]` for `i` in `which`.
    fn of(fns: &[Func], store: &Store, which: impl Iterator<Item = usize>) -> BlockIndex {
        let mut blocks: Vec<(u64, u32, u32)> =
            which.flat_map(|i| store.blocks(fns[i].span).iter().map(move |b| (b.start, b.size, i as u32))).collect();
        blocks.par_sort_unstable();
        let mut prefix_max = Vec::with_capacity(blocks.len());
        let mut hi = 0u64;
        for b in &blocks {
            hi = hi.max(b.0.saturating_add(u64::from(b.1)));
            prefix_max.push(u32::try_from(hi - b.0).unwrap_or(u32::MAX));
        }
        BlockIndex { blocks, prefix_max, gone: Vec::new(), extra: None }
    }

    /// Answers for `fns` after the functions `changed` got new blocks and
    /// `fns[from..]` were added, as an index built again would: their
    /// blocks go in a small index of their own, and their old ones are
    /// passed over. (Once only, on an index built by [`Self::new`].)
    fn replace(&mut self, fns: &[Func], store: &Store, changed: &[usize], from: usize) {
        debug_assert!(self.extra.is_none());
        self.gone = vec![false; from];
        for &i in changed {
            self.gone[i] = true;
        }
        let extra = Self::of(fns, store, changed.iter().copied().chain(from..fns.len()));
        let hi = extra.blocks.iter().map(|b| b.0.saturating_add(u64::from(b.1))).max().unwrap_or(0);
        self.extra = Some((Box::new(extra), hi));
    }

    fn functions_containing(&self, a: u64) -> Vec<usize> {
        let mut out = Vec::new();
        self.scan(a, &mut out);
        if let Some((x, hi)) = &self.extra {
            if a < *hi {
                x.scan(a, &mut out);
            }
        }
        out
    }

    #[inline]
    fn scan(&self, a: u64, out: &mut Vec<usize>) {
        let k = self.blocks.partition_point(|b| b.0 <= a);
        for j in (0..k).rev() {
            let (s, size, f) = self.blocks[j];
            if s.saturating_add(u64::from(self.prefix_max[j])) <= a {
                break;
            }
            if a < s.saturating_add(u64::from(size)) && !self.gone.get(f as usize).is_some_and(|&g| g) {
                out.push(f as usize);
            }
        }
    }
}

/// Diagnostic: `(function, br pc, target)` for every `br` the emulation
/// pass reaches in the final functions.
#[doc(hidden)]
pub fn emulated_jumps(bin: &MachOBinary) -> Vec<(u64, u64, u64)> {
    let t = bin.rz_functions();
    let mut code = Code::new(bin.data(), &bin.lc);
    code.load_slots(&bin.lc);
    (0..t.rows.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let off = t.rows[i].offset;
            let blocks = t.model.blocks(&code, off);
            let mut e = super::emu::Emu::new(&code);
            e.entry = off;
            let mut out = Vec::new();
            e.run(&blocks, &mut out);
            out.into_iter().map(move |(p, x)| (off, p, x))
        })
        .collect()
}

/// Diagnostic: per `br`, `(function, pc, target, mask)` with zeroed
/// registers, where bit `r < 31` of `mask` is set when the entry value of
/// `xr` moves the target, bit 30 when what unmapped memory reads as does,
/// and bit 31 when what calls return does.
#[doc(hidden)]
pub fn emulated_deps(bin: &MachOBinary) -> Vec<(u64, u64, u64, u32)> {
    let t = bin.rz_functions();
    let mut code = Code::new(bin.data(), &bin.lc);
    code.load_slots(&bin.lc);
    (0..t.rows.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let off = t.rows[i].offset;
            let blocks = t.model.blocks(&code, off);
            let mut e = super::emu::Emu::new(&code);
            let mut run = |r: Option<usize>, fill: u8, clobber: Option<u64>| {
                e.reset();
                if let Some(r) = r {
                    e.set_reg(r, 0x5555_5550);
                }
                (e.fill, e.clobber) = (fill, clobber);
                let mut out = Vec::new();
                e.run(&blocks, &mut out);
                out
            };
            let z = run(None, 0xff, None);
            let mut masks = vec![0u32; z.len()];
            if !z.is_empty() {
                let mut mark = |o: Vec<(u64, u64)>, bit: u32| {
                    for (k, (a, b)) in z.iter().zip(&o).enumerate() {
                        if a != b {
                            masks[k] |= 1 << bit;
                        }
                    }
                };
                for r in 0..30u32 {
                    mark(run(Some(r as usize), 0xff, None), r);
                }
                mark(run(None, 0, None), 30);
                mark(run(None, 0xff, Some(0x5555_5550)), 31);
            }
            z.into_iter().zip(masks).map(move |((pc, x), m)| (off, pc, x, m)).collect::<Vec<_>>()
        })
        .collect()
}

/// Diagnostic: the memory accesses `(pc, address)` the emulation pass makes
/// in the function at `addr`.
#[doc(hidden)]
pub fn emulated_accesses(bin: &MachOBinary, addr: u64) -> Vec<(u64, u64)> {
    let t = bin.rz_functions();
    let mut code = Code::new(bin.data(), &bin.lc);
    code.load_slots(&bin.lc);
    let blocks = t.model.blocks(&code, addr);
    let mut e = super::emu::Emu::new(&code);
    e.trace = Some(Vec::new());
    let mut out = Vec::new();
    e.run(&blocks, &mut out);
    e.trace.take().unwrap_or_default()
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

/// One `afbj` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RzBlock {
    pub addr: u64,
    pub size: u64,
    pub jump: Option<u64>,
    pub fail: Option<u64>,
    /// Edges from the function's blocks into this one.
    pub inputs: u32,
    /// Edges out: `jump`, `fail` and the switch cases (Rizin's
    /// `switch_op` object itself is not reproduced).
    pub outputs: u32,
    pub ninstr: u32,
}

/// `afbj @ addr` after `profile`'s commands: the blocks of the function at
/// exactly `addr`, in address order (empty when none starts there).
pub fn afbj_profile(bin: &MachOBinary, profile: Profile, addr: u64) -> Vec<RzBlock> {
    let t = bin.rz_functions_profile(profile);
    let Some(i) = t.at(addr) else { return Vec::new() };
    let code = Code::new(bin.data(), &bin.lc);
    let blocks = t.model.blocks(&code, t.rows[i].offset);
    let edge = |e: u64| (e != fcn_cfg::NONE).then_some(e);
    let mut inputs: HashMap<u64, u32> = HashMap::new();
    for b in &blocks {
        for e in [b.jump, b.fail].into_iter().filter(|&e| e != fcn_cfg::NONE) {
            *inputs.entry(e).or_default() += 1;
        }
    }
    blocks
        .iter()
        .map(|b| RzBlock {
            addr: b.start,
            size: b.end - b.start,
            jump: edge(b.jump),
            fail: edge(b.fail),
            inputs: inputs.get(&b.start).copied().unwrap_or(0),
            outputs: u32::from(b.jump != fcn_cfg::NONE) + u32::from(b.fail != fcn_cfg::NONE) + b.cases,
            ninstr: u32::try_from((b.end - b.start) / 4).unwrap_or(u32::MAX),
        })
        .collect()
}

/// `aflj` after `profile`'s commands: every function, sorted by offset.
pub fn aflj_profile(bin: &MachOBinary, profile: Profile) -> Vec<RzFunction> {
    let t = bin.rz_functions_profile(profile);
    (0..t.len()).map(|i| t.get(i)).collect()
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
                    loc: false,
                    emulated: false,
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
            nargs: vec![],
            computed: vec![],
            model: Model { entries: vec![], imports: vec![], order: vec![], stored: Stored::default(), raws: vec![] },
        }
    }

    #[test]
    fn filtered_bounds_each_field_inclusively() {
        let mut t = table(&[(0x1000, 4, "a"), (0x2000, 40, "b"), (0x3000, 400, "c"), (0x4000, 0, "d")]);
        for (i, (cc, nbbs)) in [(-1, 1), (5, 3), (12, 30), (0, 0)].into_iter().enumerate() {
            t.rows[i].cc = cc;
            t.rows[i].nbbs = nbbs;
        }
        let f = |f: FunctionFilter| t.filtered(&f);
        assert_eq!(f(FunctionFilter::default()), vec![0, 1, 2, 3]);
        assert_eq!(f(FunctionFilter { min_size: Some(40), ..Default::default() }), vec![1, 2]);
        assert_eq!(f(FunctionFilter { max_size: Some(40), ..Default::default() }), vec![0, 1, 3]);
        assert_eq!(f(FunctionFilter { min_cc: Some(5), ..Default::default() }), vec![1, 2]);
        assert_eq!(f(FunctionFilter { max_cc: Some(-1), ..Default::default() }), vec![0]);
        assert_eq!(f(FunctionFilter { min_cc: Some(i64::MAX), ..Default::default() }), Vec::<usize>::new());
        assert_eq!(f(FunctionFilter { min_nbbs: Some(1), max_nbbs: Some(3), ..Default::default() }), vec![0, 1]);
        assert_eq!(
            f(FunctionFilter { min_size: Some(1), min_cc: Some(0), max_nbbs: Some(29), ..Default::default() }),
            vec![1]
        );
        // `size` is the bounds' span, as `get` reports it.
        for i in 0..t.len() {
            let size = t.get(i).size;
            assert!(f(FunctionFilter { min_size: Some(size), max_size: Some(size), ..Default::default() }).contains(&i));
        }
    }

    #[test]
    fn signatures() {
        assert_eq!(signature("fcn.00000020", &[]), "fcn.00000020();");
        assert_eq!(signature("fcn.1", &[0x10, 0x2220]), "fcn.1(unknown_t arg_10h, unknown_t arg_2220h);");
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
            stored: false, emulated: false,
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
