//! `icj`: the Objective-C class list as Rizin 0.9.0 prints it.
//!
//! Four stages:
//! 1. a relocation view of the slice: chained-fixup slots patched with the
//!    addresses Rizin resolves them to, and a table of bound import names by
//!    address (from the fixup chains, or the dyld bind opcodes);
//! 2. a walk of `__objc_catlist` and `__objc_classlist` through that view,
//!    with the 64-bit runtime layouts;
//! 3. per-class ordering of methods and fields;
//! 4. for C++ and Objective-C binaries, classes, methods and fields derived
//!    from symbol, import and relocation names, and a final class sort.
//!
//! Rizin's output has many quirks that come from how it reads (an address
//! that maps to file offset 0 counts as unmapped, a protocol list read with a
//! 4-byte stride, comparators that truncate 64-bit differences to 32 bits,
//! ...). They are reproduced here because the output must match byte for
//! byte; each is described where it happens. Hostile input is bounded by
//! step, work and keep budgets that real binaries never come near.

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use super::demangle::Language;
use super::imports::{chained_import_names, iij, import_name, language};
use super::symbols::symbols;
use crate::binary::MachOBinary;
use crate::macho::LoadCommands;

/// One `icj` class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RzClass {
    pub classname: String,
    pub addr: u64,
    pub superclass: Option<String>,
    pub methods: Vec<RzMethod>,
    pub fields: Vec<RzField>,
}

/// One `icj` method.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RzMethod {
    /// `None` prints no `name` key.
    pub name: Option<String>,
    /// Prints `"flags": ["class"]`.
    pub class_method: bool,
    pub addr: u64,
}

/// One `icj` field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RzField {
    pub name: Option<String>,
    /// JSON `type`.
    pub ty: Option<String>,
    pub addr: u64,
}

const NONE: u64 = u64::MAX;
const MH_EXECUTE: u32 = 2;
const MH_DYLINKER: u32 = 7;
const MH_FILESET: u32 = 12;
const S_ZEROFILL_ONLY: u32 = 1;
const MAX_SECTIONS: usize = 128;
const NAME_MAX: usize = 255;
const NAME_WINDOW: u64 = 256;
const CLASS_DATA_MASK: u64 = 0x0000_7fff_ffff_fff8;
const RO_META: u32 = 1;
const ENCRYPTED: &[u8] = b"some_encrypted_data";
const OBJC_CLASS_PREFIX: &[u8] = b"_OBJC_CLASS_$_";
/// Lists of at most this many elements are exchange-sorted.
const EXCHANGE_SORT_MAX: usize = 43;
/// Total elements sorted insertion may scan (protection only).
const INSERT_SCAN_BUDGET: u64 = 1 << 30;

/// The full class list for the selected slice, in Rizin's order.
pub fn icj(bin: &MachOBinary) -> Vec<RzClass> {
    let data = bin.data();
    let lc = &bin.lc;
    let size = data.len() as u64;
    let baddr = base_address(lc);
    let mut steps = size / 2 + 4_194_304;
    let fixups = match chained_starts(data, lc) {
        Some(starts_at) => chained(data, lc, starts_at, baddr, &mut steps),
        None => Fixups { overlays: Vec::new(), relocs: bind_opcodes(data, lc, &mut steps) },
    };
    let view = View::new(data, &fixups.overlays);
    let mut w = Walker {
        view,
        size,
        map: AddrMap::new(lc, bin.slice_offset()),
        relocs: &fixups.relocs,
        encrypted: lc.encryption.last().is_some_and(|e| e.cryptid != 0),
        work: size / 4 + 4_194_304,
        keep: size / 64 + 262_144,
        methods: Vec::new(),
        fields: Vec::new(),
        empty: Rc::from(&b""[..]),
    };
    let mut records = w.walk(lc);
    for r in records.iter_mut() {
        sort_entries(&mut r.methods, &w.methods, entry_cmp_method);
        sort_entries(&mut r.fields, &w.fields, entry_cmp_field);
    }
    let lang = language(bin);
    if matches!(lang, Language::Cxx | Language::ObjC) {
        let mut post = Post::new(&mut records, &mut w.methods, &mut w.fields);
        if lang == Language::Cxx {
            post.cxx(bin, &fixups.relocs);
        } else {
            post.objc(bin);
        }
        if post.added {
            merge_sort(&mut records, &mut |a: &Record, b: &Record| class_cmp(a, b));
        }
    }
    records.into_iter().map(|r| r.output(&w.methods, &w.fields)).collect()
}

// ---------------------------------------------------------------------------
// Little-endian helpers

fn le_u16(b: &[u8]) -> u64 {
    u64::from(u16::from_le_bytes([b[0], b[1]]))
}

fn le_u32(b: &[u8]) -> u64 {
    u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn le_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// `k` raw bytes at `o`, only when all of them lie inside `data`.
fn raw(data: &[u8], o: u64, k: u64) -> Option<&[u8]> {
    let end = o.checked_add(k)?;
    if end > data.len() as u64 {
        return None;
    }
    Some(&data[o as usize..end as usize])
}

fn raw_u32(data: &[u8], o: u64) -> Option<u64> {
    raw(data, o, 4).map(le_u32)
}

// ---------------------------------------------------------------------------
// Stage 1: the relocation view

/// `vmaddr` of the first file-backed segment at offset 0, for executables only.
fn base_address(lc: &LoadCommands) -> u64 {
    if !matches!(lc.header.filetype, MH_EXECUTE | MH_DYLINKER | MH_FILESET) {
        return 0;
    }
    lc.segments.iter().find(|s| s.fileoff == 0 && s.filesize != 0).map_or(0, |s| s.vmaddr)
}

/// The chained-fixup slots as Rizin patches them, `(file offset, value,
/// length)` sorted by offset: a rebase holds its target, a bind the address
/// of its import's slot past the image. Empty without chained fixups.
pub(super) fn chained_slots(data: &[u8], lc: &LoadCommands) -> Vec<(u64, u64, u8)> {
    let Some(starts_at) = chained_starts(data, lc) else { return Vec::new() };
    let mut steps = data.len() as u64 / 2 + 4_194_304;
    let f = chained(data, lc, starts_at, base_address(lc), &mut steps);
    f.overlays.iter().map(|o| (o.off, o.val, o.len)).collect()
}

/// The chained-fixup slots as [`chained_slots`] has them, held compactly
/// for the emulation: one bit per byte where a rebase starts (its value is
/// decoded from the file when read), the binds as a sorted list. When the
/// chained regions overlap it keeps [`chained_slots`]'s list instead.
#[derive(Default)]
pub(super) struct Slots {
    baddr: u64,
    /// Sorted by start, disjoint.
    regions: Vec<SlotRegion>,
    /// `(file offset, value, length)` of the binds no rebase overrides.
    binds: Vec<(u64, u64, u8)>,
    /// The distinct slot values at or above the `top` given to [`Slots::new`].
    past: Vec<u64>,
    list: Option<Vec<(u64, u64, u8)>>,
}

struct SlotRegion {
    start: u64,
    end: u64,
    format: u16,
    max_valid_pointer: u64,
    /// Bit `o - start`: a rebase starts at file offset `o`.
    starts: Vec<u64>,
}

impl SlotRegion {
    fn rebase_at(&self, o: u64) -> bool {
        let d = o.wrapping_sub(self.start);
        o >= self.start && o < self.end && self.starts.get((d >> 6) as usize).is_some_and(|w| w >> (d & 63) & 1 == 1)
    }
}

impl Slots {
    /// The slots of `data`, with the values at or above `top` collected.
    pub(super) fn new(data: &[u8], lc: &LoadCommands, top: u64) -> Slots {
        let Some(starts_at) = chained_starts(data, lc) else { return Slots::default() };
        let baddr = base_address(lc);
        let size = data.len() as u64;
        let table = segment_starts(data, lc, starts_at);
        let mut regions: Vec<SlotRegion> = Vec::new();
        let mut binds: Vec<(u64, u64, u8)> = Vec::new();
        let mut past: Vec<u64> = Vec::new();
        let mut steps = size / 2 + 4_194_304;
        // The same walk as `chained`, keeping only where rebases start.
        'segments: for (i, rec) in table.iter().enumerate() {
            let (Some(st), Some(seg)) = (rec, lc.segments.get(i)) else { continue };
            let start = seg.fileoff;
            let end = start.wrapping_add(seg.filesize);
            if start > size || st.page_size == 0 {
                continue;
            }
            let span = size.min(end).saturating_sub(start);
            let words = usize::try_from(span.div_ceil(64)).unwrap_or(0);
            regions.push(SlotRegion {
                start,
                end,
                format: st.format,
                max_valid_pointer: st.max_valid_pointer,
                starts: vec![0; words],
            });
            let region = regions.len() - 1;
            let last_page = size.min(end).wrapping_sub(start) / st.page_size;
            let psize = pointer_size(st.format);
            let mut page = 0u64;
            while page <= last_page {
                let Some(&ps) = st.pages.get(page as usize) else { break };
                let this = page;
                page += 1;
                if ps == 0xffff {
                    continue;
                }
                let mut cur = start.wrapping_add(this.wrapping_mul(st.page_size)).wrapping_add(u64::from(ps));
                while cur < size && cur < end {
                    if steps == 0 {
                        break 'segments;
                    }
                    steps -= 1;
                    let Some(b) = raw(data, cur, psize) else { break };
                    let v = if psize == 4 { le_u32(b) } else { le_u64(b) };
                    let Some((d, next, stride)) = decode(st.format, v, baddr, st.max_valid_pointer) else { break };
                    if cur + psize <= size {
                        match d {
                            Decoded::Bind { ordinal } => binds.push((cur, ordinal, psize as u8)),
                            Decoded::Rebase { value } => {
                                let d = cur - start;
                                regions[region].starts[(d >> 6) as usize] |= 1 << (d & 63);
                                if value >= top {
                                    past.push(value);
                                }
                            }
                        }
                    }
                    if next == 0 {
                        break;
                    }
                    cur = cur.wrapping_add(next * stride);
                }
            }
        }
        let mut spans: Vec<(u64, u64)> = regions.iter().map(|r| (r.start, r.end)).collect();
        spans.sort_unstable();
        let disjoint = spans.iter().all(|&(s, e)| s <= e) && spans.windows(2).all(|w| w[0].1 <= w[1].0);
        if !disjoint {
            let list = chained_slots(data, lc);
            let mut past: Vec<u64> = list.iter().map(|s| s.1).filter(|&v| v >= top).collect();
            past.sort_unstable();
            past.dedup();
            return Slots { list: Some(list), past, ..Slots::default() };
        }
        regions.sort_by_key(|r| r.start);
        // Binds: first per offset, numbered by import in offset order.
        binds.sort_by_key(|b| b.0);
        binds.dedup_by_key(|b| b.0);
        let seg_top = lc.segments.iter().filter(|s| s.initprot != 0).map(|s| s.vmaddr.wrapping_add(s.vmsize)).max().unwrap_or(0);
        let first = seg_top.wrapping_add(8).wrapping_add(7) & !7;
        let mut slot_of: HashMap<u64, u64> = HashMap::new();
        for b in binds.iter_mut() {
            let n = slot_of.len() as u64;
            b.1 = *slot_of.entry(b.1).or_insert_with(|| first.wrapping_add(n.wrapping_mul(8)));
        }
        let mut slots = Slots { baddr, regions, binds: Vec::new(), past: Vec::new(), list: None };
        // A rebase overrides a bind at the same offset.
        binds.retain(|b| !slots.rebase_at(b.0));
        past.extend(binds.iter().map(|b| b.1).filter(|&v| v >= top));
        past.sort_unstable();
        past.dedup();
        slots.binds = binds;
        slots.past = past;
        slots
    }

    pub(super) fn is_empty(&self) -> bool {
        self.list.as_ref().map_or(self.regions.is_empty() && self.binds.is_empty(), Vec::is_empty)
    }

    /// The distinct slot values at or above `top`, sorted.
    pub(super) fn past(&self) -> &[u64] {
        &self.past
    }

    fn region(&self, o: u64) -> Option<&SlotRegion> {
        let i = self.regions.partition_point(|r| r.start <= o);
        self.regions.get(i.checked_sub(1)?).filter(|r| o < r.end)
    }

    fn rebase_at(&self, o: u64) -> bool {
        self.region(o).is_some_and(|r| r.rebase_at(o))
    }

    /// Some slot starts in `[lo, hi)`.
    pub(super) fn any_start(&self, lo: u64, hi: u64) -> bool {
        if let Some(list) = &self.list {
            let i = list.partition_point(|s| s.0 < lo);
            return list.get(i).is_some_and(|s| s.0 < hi);
        }
        let i = self.binds.partition_point(|b| b.0 < lo);
        if self.binds.get(i).is_some_and(|b| b.0 < hi) {
            return true;
        }
        (lo..hi).any(|o| self.rebase_at(o))
    }

    /// The slot covering file offset `o`, as `(offset, value, length)`: the
    /// one starting last at or before `o`, if it reaches `o`.
    pub(super) fn get(&self, data: &[u8], o: u64) -> Option<(u64, u64, u8)> {
        if let Some(list) = &self.list {
            let i = list.partition_point(|s| s.0 <= o);
            let s = *list.get(i.checked_sub(1)?)?;
            return (o - s.0 < u64::from(s.2)).then_some(s);
        }
        let rebase = (0..=o.min(7)).map(|k| o - k).find(|&s| self.rebase_at(s));
        let i = self.binds.partition_point(|b| b.0 <= o);
        let bind = i.checked_sub(1).map(|i| self.binds[i]).filter(|b| o - b.0 < 8);
        let s = match (rebase, bind) {
            (Some(r), Some(b)) if b.0 > r => b,
            (Some(r), _) => {
                let region = self.region(r)?;
                let psize = pointer_size(region.format);
                let b = raw(data, r, psize)?;
                let v = if psize == 4 { le_u32(b) } else { le_u64(b) };
                let Some((Decoded::Rebase { value }, _, _)) = decode(region.format, v, self.baddr, region.max_valid_pointer)
                else {
                    return None;
                };
                (r, value, psize as u8)
            }
            (None, Some(b)) => b,
            (None, None) => return None,
        };
        (o - s.0 < u64::from(s.2)).then_some(s)
    }
}

/// A patched slot: `len` little-endian bytes of `val` at file offset `off`.
#[derive(Clone, Copy)]
struct Overlay {
    off: u64,
    val: u64,
    len: u8,
}

struct Fixups {
    /// Sorted by offset, at most one per offset.
    overlays: Vec<Overlay>,
    relocs: Relocs,
}

/// Address → bound symbol name (at most 255 bytes), first name per address.
#[derive(Default)]
struct Relocs {
    /// (address, index into `names`), sorted by address, addresses unique.
    entries: Vec<(u64, u32)>,
    names: Vec<Vec<u8>>,
}

impl Relocs {
    /// From (address, name index) pairs in production order: the first
    /// entry per address is kept.
    fn new(mut entries: Vec<(u64, u32)>, names: Vec<Vec<u8>>) -> Relocs {
        entries.sort_by_key(|e| e.0);
        entries.dedup_by_key(|e| e.0);
        Relocs { entries, names }
    }

    fn get(&self, addr: u64) -> Option<&[u8]> {
        let i = self.entries.binary_search_by_key(&addr, |e| e.0).ok()?;
        Some(&self.names[self.entries[i].1 as usize])
    }

    /// Names in address order.
    fn names_in_order(&self) -> impl Iterator<Item = &[u8]> {
        self.entries.iter().map(|e| self.names[e.1 as usize].as_slice())
    }
}

/// `dataoff + starts_offset` when the binary counts as having chained fixups.
fn chained_starts(data: &[u8], lc: &LoadCommands) -> Option<u64> {
    let cf = lc.chained_fixups?;
    if cf.size < 28 {
        return None;
    }
    let base = u64::from(cf.off);
    let mut hdr = [0u64; 7];
    for (k, h) in hdr.iter_mut().enumerate() {
        *h = raw_u32(data, base + 4 * k as u64)?;
    }
    let (version, starts_offset) = (hdr[0], hdr[1]);
    if version != 0 || starts_offset > u64::from(cf.size) {
        return None;
    }
    let starts_at = base + starts_offset;
    raw_u32(data, starts_at)?;
    Some(starts_at)
}

/// One `dyld_chained_starts_in_segment` record.
struct SegStarts {
    page_size: u64,
    format: u16,
    max_valid_pointer: u64,
    pages: Vec<u16>,
}

/// A segment's chain: file range and pointer format.
struct Region {
    start: u64,
    end: u64,
    format: u16,
    max_valid_pointer: u64,
}

/// What a raw chained pointer encodes.
enum Decoded {
    Bind { ordinal: u64 },
    Rebase { value: u64 },
}

fn pointer_size(format: u16) -> u64 {
    if matches!(format, 3..=5) { 4 } else { 8 }
}

fn bits(v: u64, lo: u32, n: u32) -> u64 {
    (v >> lo) & ((1u64 << n) - 1)
}

/// `high8` (bits 43..=50 moved to 56..=63) OR bits 0..=42.
fn arm64e_plain(v: u64) -> u64 {
    (bits(v, 43, 8) << 56) | bits(v, 0, 43)
}

/// Decode one chained pointer: (meaning, next, stride), or `None` for an
/// unsupported format (Apple's `<mach-o/fixup-chains.h>` bit layouts).
fn decode(format: u16, v: u64, baddr: u64, max_valid_pointer: u64) -> Option<(Decoded, u64, u64)> {
    let auth = v >> 63 & 1 == 1;
    Some(match format {
        1 => {
            let d = if v >> 62 & 1 == 1 {
                Decoded::Bind { ordinal: bits(v, 0, 16) }
            } else if auth {
                Decoded::Rebase { value: bits(v, 0, 32).wrapping_add(baddr) }
            } else {
                Decoded::Rebase { value: arm64e_plain(v) }
            };
            (d, bits(v, 51, 11), 8)
        }
        2 | 6 => {
            let d = if auth {
                Decoded::Bind { ordinal: bits(v, 0, 24) }
            } else {
                let value = (bits(v, 36, 8) << 56) | bits(v, 0, 36);
                Decoded::Rebase { value: if format == 6 { value.wrapping_add(baddr) } else { value } }
            };
            (d, bits(v, 51, 12), 4)
        }
        3 => {
            let d = if v >> 31 & 1 == 1 {
                Decoded::Bind { ordinal: bits(v, 0, 20) }
            } else {
                let t = bits(v, 0, 26);
                let value = if t > max_valid_pointer {
                    t.wrapping_sub(0x0400_0000u64.wrapping_add(max_valid_pointer) / 2)
                } else {
                    t
                };
                Decoded::Rebase { value }
            };
            (d, bits(v, 26, 5), 4)
        }
        7 | 8 => {
            let value = if auth { bits(v, 0, 32) } else { arm64e_plain(v) };
            (Decoded::Rebase { value: value.wrapping_add(baddr) }, bits(v, 51, 12), 4)
        }
        12 => {
            let d = if v >> 62 & 1 == 1 {
                Decoded::Bind { ordinal: bits(v, 0, 24) }
            } else if auth {
                Decoded::Rebase { value: bits(v, 0, 32).wrapping_add(baddr) }
            } else {
                Decoded::Rebase { value: baddr.wrapping_add(arm64e_plain(v)) }
            };
            (d, bits(v, 51, 11), 8)
        }
        _ => return None,
    })
}

/// The per-segment start records (index = segment index).
fn segment_starts(data: &[u8], lc: &LoadCommands, starts_at: u64) -> Vec<Option<SegStarts>> {
    let Some(seg_count) = raw_u32(data, starts_at) else { return Vec::new() };
    let nseg = lc.segments.len() as u64;
    let slots = seg_count.min(nseg.max(256)) as usize;
    let mut table: Vec<Option<SegStarts>> = (0..slots).map(|_| None).collect();
    for i in 0..nseg.max(seg_count) {
        let Some(info) = raw_u32(data, starts_at + 4 + 4 * i) else { break };
        if info == 0 {
            continue;
        }
        let rec = starts_at + info;
        let Some(fixed) = raw(data, rec, 22) else { break };
        let page_count = le_u16(&fixed[20..22]);
        let mut s = SegStarts {
            page_size: le_u16(&fixed[4..6]),
            format: le_u16(&fixed[6..8]) as u16,
            max_valid_pointer: le_u32(&fixed[16..20]),
            pages: Vec::new(),
        };
        match raw(data, rec + 22, page_count * 2) {
            Some(p) => s.pages = p.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(),
            None => {
                if (i as usize) < slots {
                    table[i as usize] = Some(s);
                }
                break;
            }
        }
        if (i as usize) < slots {
            table[i as usize] = Some(s);
        }
    }
    table
}

/// Walk every chain; patch the slots and name the binds.
fn chained(data: &[u8], lc: &LoadCommands, starts_at: u64, baddr: u64, steps: &mut u64) -> Fixups {
    let size = data.len() as u64;
    let table = segment_starts(data, lc, starts_at);
    let mut regions: Vec<Region> = Vec::new();
    // (offset, ordinal, pointer size) in walk order.
    let mut binds: Vec<(u64, u64, u8)> = Vec::new();
    // (offset, value decoded by the walking region, pointer size, region index).
    let mut rebases: Vec<(u64, u64, u8, u32)> = Vec::new();
    'segments: for (i, rec) in table.iter().enumerate() {
        let (Some(st), Some(seg)) = (rec, lc.segments.get(i)) else { continue };
        let start = seg.fileoff;
        let end = start.wrapping_add(seg.filesize);
        if start > size || st.page_size == 0 {
            continue;
        }
        regions.push(Region { start, end, format: st.format, max_valid_pointer: st.max_valid_pointer });
        let last_page = size.min(end).wrapping_sub(start) / st.page_size;
        let psize = pointer_size(st.format);
        let mut page = 0u64;
        while page <= last_page {
            let Some(&ps) = st.pages.get(page as usize) else { break };
            let this = page;
            page += 1;
            if ps == 0xffff {
                continue;
            }
            let mut cur = start.wrapping_add(this.wrapping_mul(st.page_size)).wrapping_add(u64::from(ps));
            while cur < size && cur < end {
                if *steps == 0 {
                    break 'segments;
                }
                *steps -= 1;
                let Some(b) = raw(data, cur, psize) else { break };
                let v = if psize == 4 { le_u32(b) } else { le_u64(b) };
                let Some((d, next, stride)) = decode(st.format, v, baddr, st.max_valid_pointer) else { break };
                if cur + psize <= size {
                    match d {
                        Decoded::Bind { ordinal } => binds.push((cur, ordinal, psize as u8)),
                        Decoded::Rebase { value } => {
                            rebases.push((cur, value, psize as u8, (regions.len() - 1) as u32))
                        }
                    }
                }
                if next == 0 {
                    break;
                }
                cur = cur.wrapping_add(next * stride);
            }
        }
    }

    // Name per ordinal, truncated; empty when the ordinal has none.
    let names: Vec<Vec<u8>> = chained_import_names(data, lc)
        .unwrap_or_default()
        .into_iter()
        .map(|n| n.map_or_else(Vec::new, |n| n.as_bytes()[..n.len().min(NAME_MAX)].to_vec()))
        .collect();

    // Binds: first per offset, in offset order (walk order within an offset).
    binds.sort_by_key(|b| b.0);
    binds.dedup_by_key(|b| b.0);

    let top = lc.segments.iter().filter(|s| s.initprot != 0).map(|s| s.vmaddr.wrapping_add(s.vmsize)).max().unwrap_or(0);
    let first = top.wrapping_add(8).wrapping_add(7) & !7;
    let mut slot_of: HashMap<u64, u64> = HashMap::new();
    let mut entries: Vec<(u64, u32)> = Vec::new();
    let mut bind_slots: Vec<Overlay> = Vec::with_capacity(binds.len());
    for &(off, ordinal, psize) in &binds {
        let n = slot_of.len() as u64;
        let target = *slot_of.entry(ordinal).or_insert_with(|| first.wrapping_add(n.wrapping_mul(8)));
        bind_slots.push(Overlay { off, val: target, len: psize });
        if let Some(i) = usize::try_from(ordinal).ok().filter(|&i| names.get(i).is_some_and(|n| !n.is_empty())) {
            entries.push((baddr.wrapping_add(off), i as u32));
        }
    }
    drop(binds);

    // Rebases, decoded with the last region that holds the offset (when the
    // regions do not overlap, that is the region that walked it); a rebase
    // overrides a bind at the same offset.
    let disjoint = {
        let mut r: Vec<(u64, u64)> = regions.iter().map(|r| (r.start, r.end)).collect();
        r.sort_unstable();
        r.iter().all(|&(s, e)| s <= e) && r.windows(2).all(|w| w[0].1 <= w[1].0)
    };
    let mut rebase_slots: Vec<Overlay> = rebases
        .iter()
        .filter_map(|&(off, value, psize, ri)| {
            let walker = &regions[ri as usize];
            if disjoint && walker.start <= off && off < walker.end {
                return Some(Overlay { off, val: value, len: psize });
            }
            let region = regions.iter().rev().find(|r| r.start <= off && off < r.end)?;
            let psize = pointer_size(region.format);
            let b = raw(data, off, psize)?;
            let v = if psize == 4 { le_u32(b) } else { le_u64(b) };
            match decode(region.format, v, baddr, region.max_valid_pointer) {
                Some((Decoded::Rebase { value }, _, _)) => Some(Overlay { off, val: value, len: psize as u8 }),
                _ => None,
            }
        })
        .collect();
    drop(rebases);
    rebase_slots.sort_unstable_by_key(|o| o.off);
    rebase_slots.dedup_by_key(|o| o.off);

    // Merge, one overlay per offset.
    let mut overlays = Vec::with_capacity(bind_slots.len() + rebase_slots.len());
    let (mut i, mut j) = (0, 0);
    while i < bind_slots.len() || j < rebase_slots.len() {
        match (bind_slots.get(i), rebase_slots.get(j)) {
            (Some(b), Some(r)) if b.off < r.off => {
                overlays.push(*b);
                i += 1;
            }
            (Some(b), Some(r)) if b.off == r.off => {
                overlays.push(*r);
                i += 1;
                j += 1;
            }
            (_, Some(r)) => {
                overlays.push(*r);
                j += 1;
            }
            (Some(b), None) => {
                overlays.push(*b);
                i += 1;
            }
            (None, None) => break,
        }
    }
    Fixups { overlays, relocs: Relocs::new(entries, names) }
}

/// One opcode stream of the bind-opcode interpreter.
struct Part<'a> {
    b: &'a [u8],
    at: usize,
}

impl Part<'_> {
    fn left(&self) -> bool {
        self.at < self.b.len()
    }

    fn byte(&mut self) -> u8 {
        let v = self.b.get(self.at).copied().unwrap_or(0);
        if self.left() {
            self.at += 1;
        }
        v
    }

    /// ULEB128; 0 at the end of the part, `u64::MAX` on overflow or when the
    /// part ends inside the number.
    fn uleb(&mut self) -> u64 {
        if !self.left() {
            return 0;
        }
        let mut v = 0u64;
        let mut shift = 0u32;
        let mut overflow = false;
        loop {
            if !self.left() {
                return u64::MAX;
            }
            let b = self.byte();
            let low = u64::from(b & 0x7f);
            if shift >= 64 || (shift == 63 && low > 1) {
                overflow |= low != 0 || shift >= 64;
            } else {
                v |= low << shift;
            }
            shift = shift.saturating_add(7);
            if b & 0x80 == 0 {
                break;
            }
        }
        if overflow { u64::MAX } else { v }
    }

    /// Skip a SLEB128: at most 10 bytes, never past the part.
    fn skip_sleb(&mut self) {
        for _ in 0..10 {
            if !self.left() {
                return;
            }
            let b = self.byte();
            if b & 0x80 == 0 || !self.left() {
                return;
            }
        }
    }

    /// A NUL-terminated name; none unless its NUL comes before the last byte.
    fn cstr(&mut self) -> Option<&[u8]> {
        let tail = &self.b[self.at.min(self.b.len())..];
        match tail.iter().position(|&c| c == 0) {
            Some(nul) => {
                let start = self.at;
                self.at += nul + 1;
                (self.at < self.b.len()).then(|| &self.b[start..start + nul])
            }
            None => {
                self.at = self.b.len();
                None
            }
        }
    }
}

/// Bound names by address from the dyld bind, lazy-bind and weak-bind opcodes.
fn bind_opcodes(data: &[u8], lc: &LoadCommands, steps: &mut u64) -> Relocs {
    let mut relocs: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let Some(info) = lc.dyld_info else { return Relocs::default() };
    let s = data.len() as u64;
    let (b, l, w) = (info.bind, info.lazy_bind, info.weak_bind);
    let (bo, bs) = (u64::from(b.off), u64::from(b.size));
    let (lo, ls) = (u64::from(l.off), u64::from(l.size));
    let (wo, ws) = (u64::from(w.off), u64::from(w.size));
    let total = bs + ls + ws;
    if (bs == 0 && ls == 0)
        || bo > s
        || bo + bs > s
        || lo > s
        || lo + ls > s
        || bo + bs + ls > s
        || wo + ws > s
        || total == 0
        || total > u64::from(u32::MAX)
        || lc.segments.is_empty()
    {
        return Relocs::default();
    }
    let segs = &lc.segments;
    let part = |o: u64, n: u64| data.get(o as usize..(o + n) as usize).unwrap_or(&[]);
    let streams = [part(bo, bs), part(lo, ls), part(wo, ws)];
    let mut threaded = false;
    'all: for (k, stream) in streams.iter().enumerate() {
        let lazy = k == 1;
        let mut p = Part { b: stream, at: 0 };
        let mut seg: Option<usize> = None;
        let mut sym: Option<Vec<u8>> = None;
        let mut off = 0u64;
        let mut seg_size = segs[0].vmsize;
        let mut bind = |seg: Option<usize>, off: u64, sym: &Option<Vec<u8>>, threaded: bool| {
            let Some(name) = sym else { return };
            let addr = match seg {
                Some(i) => segs[i].vmaddr.wrapping_add(off),
                None if threaded => 0,
                None => return,
            };
            relocs.entry(addr).or_insert_with(|| name[..name.len().min(NAME_MAX)].to_vec());
        };
        while p.left() {
            if *steps == 0 {
                break 'all;
            }
            *steps -= 1;
            let op = p.byte();
            let imm = u64::from(op & 0x0f);
            match op & 0xf0 {
                0x00 => {
                    if !lazy {
                        break;
                    }
                }
                0x10 | 0x30 | 0x50 => {}
                0x20 => {
                    p.uleb();
                }
                0x40 => sym = p.cstr().map(<[u8]>::to_vec),
                0x60 => p.skip_sleb(),
                0x70 => {
                    if imm as usize >= segs.len() {
                        break 'all;
                    }
                    seg = Some(imm as usize);
                    off = p.uleb();
                    seg_size = segs[imm as usize].vmsize;
                }
                0x80 => off = off.wrapping_add(p.uleb()),
                0x90 => {
                    if !threaded && off >= seg_size {
                        break 'all;
                    }
                    bind(seg, off, &sym, threaded);
                    if !threaded {
                        off = off.wrapping_add(8);
                    }
                }
                0xa0 => {
                    if off >= seg_size {
                        break 'all;
                    }
                    bind(seg, off, &sym, threaded);
                    off = off.wrapping_add(p.uleb()).wrapping_add(8);
                }
                0xb0 => {
                    if off >= seg_size {
                        break 'all;
                    }
                    bind(seg, off, &sym, threaded);
                    off = off.wrapping_add(imm * 8 + 8);
                }
                0xc0 => {
                    let count = p.uleb();
                    let skip = p.uleb();
                    for _ in 0..count {
                        if off >= seg_size || *steps == 0 {
                            break 'all;
                        }
                        *steps -= 1;
                        bind(seg, off, &sym, threaded);
                        off = off.wrapping_add(skip).wrapping_add(8);
                    }
                }
                0xd0 => {
                    if imm == 0 {
                        threaded = true;
                        p.uleb();
                    }
                }
                _ => break 'all,
            }
        }
    }
    let (entries, names) = relocs.into_iter().enumerate().map(|(i, (a, n))| ((a, i as u32), n)).unzip();
    Relocs::new(entries, names)
}

/// The slice bytes with the chained-fixup slots patched.
struct View<'a> {
    data: &'a [u8],
    overlays: &'a [Overlay],
    /// `pages[p]`: the first overlay with `off >= p << PAGE_SHIFT`.
    pages: Vec<u32>,
}

const PAGE_SHIFT: u32 = 12;

impl<'a> View<'a> {
    fn new(data: &'a [u8], overlays: &'a [Overlay]) -> View<'a> {
        let npages = (data.len() >> PAGE_SHIFT) + 2;
        let mut pages = Vec::new();
        if !overlays.is_empty() && overlays.len() < u32::MAX as usize {
            pages.reserve_exact(npages);
            let mut i = 0usize;
            for p in 0..npages as u64 {
                while i < overlays.len() && overlays[i].off < p << PAGE_SHIFT {
                    i += 1;
                }
                pages.push(i as u32);
            }
        }
        View { data, overlays, pages }
    }

    /// Index of the first overlay that may reach into `[o, ..)`.
    fn first_overlay(&self, o: u64) -> usize {
        let lo = o.saturating_sub(8);
        let p = (lo >> PAGE_SHIFT) as usize;
        let (from, to) = match (self.pages.get(p), self.pages.get(p + 1)) {
            (Some(&a), Some(&b)) => (a as usize, b as usize),
            _ => (0, self.overlays.len()),
        };
        from + self.overlays[from..to].partition_point(|v| v.off.saturating_add(8) <= o)
    }

    /// Fill `buf` from file offset `o`; false (and `buf` untouched) unless
    /// every byte lies inside the slice.
    fn read(&self, o: u64, buf: &mut [u8]) -> bool {
        let Some(src) = raw(self.data, o, buf.len() as u64) else { return false };
        buf.copy_from_slice(src);
        let end = o + buf.len() as u64;
        let from = self.first_overlay(o);
        for v in &self.overlays[from..] {
            if v.off >= end {
                break;
            }
            let bytes = v.val.to_le_bytes();
            for (i, &byte) in bytes.iter().enumerate().take(usize::from(v.len)) {
                let at = v.off + i as u64;
                if at >= o && at < end {
                    buf[(at - o) as usize] = byte;
                }
            }
        }
        true
    }

    fn u64_at(&self, o: u64) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read(o, &mut b).then(|| le_u64(&b))
    }
}

/// `(name, got)` read: up to `min(256, left)` bytes at `r`, zero-padded.
struct NameRead {
    buf: [u8; NAME_WINDOW as usize],
    n: u64,
    got: u64,
}

impl NameRead {
    /// The `n`-byte window (zeros past what was read).
    fn window(&self) -> &[u8] {
        &self.buf[..self.n as usize]
    }

    fn cstr(&self) -> &[u8] {
        let w = self.window();
        &w[..w.iter().position(|&c| c == 0).unwrap_or(w.len())]
    }
}

// ---------------------------------------------------------------------------
// Address translation

/// A piece of the address map, with the entry it comes from (the first entry
/// covering an address wins).
#[derive(Clone, Copy)]
struct Frag {
    lo: u128,
    hi: u128,
    vaddr: u64,
    vsize: u64,
    paddr: u64,
}

struct AddrMap {
    frags: Vec<Frag>,
}

impl AddrMap {
    /// Mapped segments, then the first 128 sections (with the slice offset
    /// subtracted from theirs, as Rizin does even in fat files).
    fn new(lc: &LoadCommands, slice_offset: u64) -> AddrMap {
        let entries = lc
            .segments
            .iter()
            .filter(|s| s.initprot != 0)
            .map(|s| (s.vmaddr, s.vmsize, s.fileoff))
            .chain(lc.sections.iter().take(MAX_SECTIONS).map(|s| (s.addr, s.size, u64::from(s.offset).wrapping_sub(slice_offset))));
        // Keep only the parts of each entry no earlier entry covers.
        let mut frags: Vec<Frag> = Vec::new();
        for (vaddr, vsize, paddr) in entries {
            if vsize == 0 {
                continue;
            }
            let mut pieces = vec![(u128::from(vaddr), u128::from(vaddr) + u128::from(vsize))];
            for f in &frags {
                let mut next = Vec::new();
                for (lo, hi) in pieces {
                    if f.hi <= lo || f.lo >= hi {
                        next.push((lo, hi));
                        continue;
                    }
                    if lo < f.lo {
                        next.push((lo, f.lo));
                    }
                    if f.hi < hi {
                        next.push((f.hi, hi));
                    }
                }
                pieces = next;
            }
            frags.extend(pieces.into_iter().map(|(lo, hi)| Frag { lo, hi, vaddr, vsize, paddr }));
            frags.sort_by_key(|f| f.lo);
        }
        AddrMap { frags }
    }

    /// (paddr, left); paddr 0 means unmapped.
    fn va2pa(&self, v: u64) -> (u64, u64) {
        let x = u128::from(v);
        let i = self.frags.partition_point(|f| f.hi <= x);
        match self.frags.get(i) {
            Some(f) if f.lo <= x => {
                let delta = v - f.vaddr;
                (f.paddr.wrapping_add(delta), u64::from((f.vsize - delta) as u32))
            }
            _ => (0, 0),
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2: the metadata walk

struct Method {
    name: Option<Vec<u8>>,
    owner: Option<Rc<[u8]>>,
    vaddr: u64,
    paddr: u64,
    class_method: bool,
}

struct Field {
    name: Option<Vec<u8>>,
    owner: Option<Rc<[u8]>>,
    ty: Option<Vec<u8>>,
    vaddr: u64,
    paddr: u64,
}

/// Entries (indices into the walker's arenas) and whether a sort may skip them.
#[derive(Default)]
struct List {
    items: Vec<usize>,
    sorted: bool,
}

impl List {
    fn append(&mut self, i: usize) {
        self.items.push(i);
        self.sorted = false;
    }

    fn prepend(&mut self, i: usize) {
        self.items.insert(0, i);
        self.sorted = true;
    }
}

struct Record {
    name: Option<Vec<u8>>,
    superclass: Option<Vec<u8>>,
    addr: u64,
    methods: List,
    fields: List,
}

impl Record {
    fn new() -> Record {
        Record { name: None, superclass: None, addr: 0, methods: List::default(), fields: List::default() }
    }

    fn output(&self, methods: &[Method], fields: &[Field]) -> RzClass {
        RzClass {
            classname: self.name.as_deref().map_or_else(|| "unknown_class".to_string(), text),
            addr: self.addr,
            superclass: self.superclass.as_deref().map(text),
            methods: self
                .methods
                .items
                .iter()
                .map(|&i| {
                    let m = &methods[i];
                    RzMethod { name: m.name.as_deref().map(text), class_method: m.class_method, addr: m.vaddr }
                })
                .collect(),
            fields: self
                .fields
                .items
                .iter()
                .map(|&i| {
                    let f = &fields[i];
                    RzField { name: f.name.as_deref().map(text), ty: f.ty.as_deref().map(text), addr: f.vaddr }
                })
                .collect(),
        }
    }
}

/// Text from bytes, dropping every invalid UTF-8 sequence.
fn text(b: &[u8]) -> String {
    b.utf8_chunks().map(|c| c.valid()).collect()
}

fn owner_prefixed(owner: Option<&[u8]>, tag: &[u8], name: &[u8]) -> Vec<u8> {
    let mut v = owner.unwrap_or(b"(null)").to_vec();
    v.extend_from_slice(b"::");
    v.extend_from_slice(tag);
    v.extend_from_slice(name);
    v
}

/// "Abort": stop the current list routine.
struct Abort;

struct Walker<'a> {
    view: View<'a>,
    size: u64,
    map: AddrMap,
    relocs: &'a Relocs,
    encrypted: bool,
    work: u64,
    keep: u64,
    methods: Vec<Method>,
    fields: Vec<Field>,
    /// The owner of methods listed under a nameless record.
    empty: Rc<[u8]>,
}

impl Walker<'_> {
    fn walk(&mut self, lc: &LoadCommands) -> Vec<Record> {
        let sections: Vec<(String, u64, u64)> = lc
            .sections
            .iter()
            .take(MAX_SECTIONS)
            .enumerate()
            .map(|(i, s)| {
                let size = if s.flags == S_ZEROFILL_ONLY { 0 } else { s.size };
                (format!("{i}.{}.{}", s.segname, s.sectname), u64::from(s.offset), size)
            })
            .collect();
        let find = |needle: &str| sections.iter().find(|s| s.0.contains(needle)).map(|s| (s.1, s.2));

        let mut out = Vec::new();
        if let Some((off, size)) = find("__objc_catlist") {
            let mut ptrs = Vec::new();
            let mut ok = true;
            for k in 0..size / 8 {
                match self.view.u64_at(off + 8 * k) {
                    Some(p) => ptrs.push(p),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                for p in ptrs {
                    if let Some(r) = self.category(p) {
                        out.push(r);
                    }
                }
            }
        }

        let Some((off, size)) = find("__objc_classlist") else { return Vec::new() };
        let mut unnamed = 0usize;
        for k in 0..size / 8 {
            let at = off + 8 * k;
            if at > self.size || at + 8 > self.size {
                return Vec::new();
            }
            let Some(p) = self.view.u64_at(at) else { return Vec::new() };
            let mut r = Record::new();
            self.class(p, true, &mut r);
            if r.name.is_none() {
                r.name = Some(format!("UnnamedClass{unnamed}").into_bytes());
                unnamed += 1;
            }
            out.push(r);
        }
        out
    }

    fn read_exact(&self, r: u64, buf: &mut [u8]) -> bool {
        self.view.read(r, buf)
    }

    /// Fits inside the slice: `r + k <= size`.
    fn fits(&self, r: u64, k: u64) -> bool {
        r.checked_add(k).is_some_and(|e| e <= self.size)
    }

    fn name_read(&self, r: u64, left: u64) -> NameRead {
        let n = left.min(NAME_WINDOW);
        let mut buf = [0u8; NAME_WINDOW as usize];
        let got = if r >= self.size { 0 } else { n.min(self.size - r) };
        if got > 0 {
            self.view.read(r, &mut buf[..got as usize]);
        }
        NameRead { buf, n, got }
    }

    fn read_str(&self, v: u64) -> Option<NameRead> {
        let (r, left) = self.map.va2pa(v);
        if r == 0 || left <= 1 {
            return None;
        }
        let nr = self.name_read(r, left);
        (nr.got >= nr.n).then_some(nr)
    }

    fn read_ptr(&self, v: u64) -> Option<u64> {
        let (r, left) = self.map.va2pa(v);
        if r == 0 || left < 8 {
            return None;
        }
        self.view.u64_at(r)
    }

    /// The name of the class bound at `addr`, without `_OBJC_CLASS_$_`.
    fn class_ref(&self, addr: u64) -> Option<Vec<u8>> {
        self.relocs.get(addr)?.strip_prefix(OBJC_CLASS_PREFIX).map(<[u8]>::to_vec)
    }

    fn spend_work(&mut self) -> Result<(), Abort> {
        if self.work == 0 {
            return Err(Abort);
        }
        self.work -= 1;
        Ok(())
    }

    fn spend_keep(&mut self) -> Result<(), Abort> {
        if self.keep == 0 {
            return Err(Abort);
        }
        self.keep -= 1;
        Ok(())
    }

    /// §6.4: a class (or, in the metaclass pass, its metaclass).
    fn class(&mut self, p: u64, main: bool, rec: &mut Record) {
        let (r, left) = self.map.va2pa(p);
        if r == 0 || !self.fits(r, 40) || left < 40 {
            return;
        }
        let mut b = [0u8; 40];
        if !self.read_exact(r, &mut b) {
            return;
        }
        let isa = le_u64(&b[0..8]);
        rec.addr = isa;
        if let Some(s) = self.class_ref(p.wrapping_add(8)) {
            rec.superclass = Some(s);
        }
        let meta = self.class_ro(le_u64(&b[32..40]) & CLASS_DATA_MASK, rec);
        if !meta && main {
            self.class(isa, false, rec);
            rec.addr = isa;
        }
    }

    /// §6.4.1: class_ro_t; whether RO_META is set.
    fn class_ro(&mut self, p: u64, rec: &mut Record) -> bool {
        let (r, left) = self.map.va2pa(p);
        if r == 0 || r.checked_add(72).is_none_or(|e| e >= self.size) || left < 72 {
            return false;
        }
        let mut b = [0u8; 72];
        if !self.read_exact(r, &mut b) {
            return false;
        }
        let meta = le_u32(&b[0..4]) as u32 & RO_META != 0;
        let (nr, nleft) = self.map.va2pa(le_u64(&b[24..32]));
        if nr != 0 {
            if nleft < 1 || !self.fits(nr, nleft) {
                return false;
            }
            rec.name = Some(if self.encrypted {
                ENCRYPTED.to_vec()
            } else {
                let w = self.name_read(nr, nleft);
                if w.got < w.n { Vec::new() } else { swift_class_name(w.window()) }
            });
        }
        let owner = rec.name.as_deref().map(Rc::from);
        let methods = le_u64(&b[32..40]);
        if methods != 0 {
            self.method_list(methods, owner, meta, rec);
        }
        let protocols = le_u64(&b[40..48]);
        if protocols != 0 {
            self.protocol_list(protocols, rec);
        }
        let ivars = le_u64(&b[48..56]);
        if ivars != 0 {
            self.ivar_list(ivars, rec);
        }
        let props = le_u64(&b[64..72]);
        if props != 0 {
            self.property_list(props, rec);
        }
        meta
    }

    /// §6.5: a category; `None` when it gets no name.
    fn category(&mut self, p: u64) -> Option<Record> {
        let (r, left) = self.map.va2pa(p);
        if r == 0 || !self.fits(r, left) || !self.fits(r, 48) || left < 48 {
            return None;
        }
        let mut b = [0u8; 48];
        if !self.read_exact(r, &mut b) {
            return None;
        }
        let cat = self.read_str(le_u64(&b[0..8]))?;
        let cls = le_u64(&b[8..16]);
        let mut name = if cls == 0 {
            self.class_ref(p.wrapping_add(8))?
        } else {
            let ro = self.read_ptr(cls.wrapping_add(32))?;
            let nameptr = self.read_ptr(((ro & CLASS_DATA_MASK).wrapping_add(24)) & !1)?;
            match self.read_str(nameptr) {
                Some(w) => swift_class_name(w.window()),
                None => b"(null)".to_vec(),
            }
        };
        name.push(b'(');
        name.extend_from_slice(cat.cstr());
        name.push(b')');
        let mut rec = Record::new();
        rec.addr = p;
        rec.name = Some(name);
        let owner: Option<Rc<[u8]>> = rec.name.as_deref().map(Rc::from);
        let inst = le_u64(&b[16..24]);
        if inst != 0 {
            self.method_list(inst, owner.clone(), false, &mut rec);
        }
        let cm = le_u64(&b[24..32]);
        if cm != 0 {
            self.method_list(cm, owner, true, &mut rec);
        }
        let protocols = le_u64(&b[32..40]);
        if protocols != 0 {
            self.protocol_list(protocols, &mut rec);
        }
        let props = le_u64(&b[40..48]);
        if props != 0 {
            self.property_list(props, &mut rec);
        }
        Some(rec)
    }

    /// §6.1.
    fn method_list(&mut self, p: u64, owner: Option<Rc<[u8]>>, class_method: bool, rec: &mut Record) {
        let _ = self.method_list_inner(p, owner, class_method, rec);
    }

    fn method_list_inner(&mut self, p: u64, owner: Option<Rc<[u8]>>, class_method: bool, rec: &mut Record) -> Result<(), Abort> {
        let (r, left) = self.map.va2pa(p);
        if r == 0 || !self.fits(r, 8) {
            return Ok(());
        }
        let mut hdr = [0u8; 8];
        if !self.read_exact(r, &mut hdr[..left.min(8) as usize]) {
            return Ok(());
        }
        let entsize = le_u32(&hdr[0..4]);
        let count = le_u32(&hdr[4..8]);
        if count == 0 || count > 0x7fff_ffff {
            return Ok(());
        }
        if !self.fits(r, (count * (entsize & 0xfffc)) & 0xffff_ffff) {
            return Ok(());
        }
        let small = entsize & 0x8000_0000 != 0;
        let preopt = entsize & 3 == 3;
        let esize: u64 = if small { 12 } else { 24 };
        let mut buf = [0u8; 24];
        for k in 0..count {
            self.spend_work()?;
            let entry = p.wrapping_add(8).wrapping_add(k * esize);
            let (er, eleft) = self.map.va2pa(entry);
            if er == 0 || er == NONE || !self.fits(er, esize) {
                return Err(Abort);
            }
            if !self.read_exact(er, &mut buf[..eleft.min(esize) as usize]) {
                return Err(Abort);
            }
            let (sel, types, imp) = if small {
                let off = |i: usize| i64::from(i32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]])) as u64;
                let name_addr = entry.wrapping_add(off(0));
                let sel = if preopt {
                    name_addr
                } else {
                    let (sr, _) = self.map.va2pa(name_addr);
                    if sr == 0 {
                        return Err(Abort);
                    }
                    self.view.u64_at(sr).ok_or(Abort)?
                };
                (sel, entry.wrapping_add(off(4)).wrapping_add(4), entry.wrapping_add(off(8)).wrapping_add(8))
            } else {
                (le_u64(&buf[0..8]), le_u64(&buf[8..16]), le_u64(&buf[16..24]))
            };
            let (sr, sleft) = self.map.va2pa(sel);
            let (name, mowner) = if sr != 0 {
                if !self.fits(sr, NAME_WINDOW) {
                    return Err(Abort);
                }
                let name = if self.encrypted {
                    ENCRYPTED.to_vec()
                } else {
                    let w = self.name_read(sr, sleft);
                    if w.got < 1 {
                        return Err(Abort);
                    }
                    w.cstr().to_vec()
                };
                (Some(name), Some(owner.clone().unwrap_or_else(|| Rc::clone(&self.empty))))
            } else {
                (None, None)
            };
            let (tr, tleft) = self.map.va2pa(types);
            if tr != 0 {
                let mut l = tleft;
                if tr.checked_add(l).is_none_or(|e| e > self.size) {
                    l = u64::from(self.size.wrapping_sub(tr) as u32);
                }
                if tr > self.size || !self.fits(tr, l) {
                    return Err(Abort);
                }
                if !self.encrypted && !self.read_exact(tr, &mut [0u8; 1]) {
                    return Err(Abort);
                }
            }
            if imp == 0 {
                continue;
            }
            self.spend_keep()?;
            self.methods.push(Method { name, owner: mowner, vaddr: imp, paddr: 0, class_method });
            rec.methods.append(self.methods.len() - 1);
        }
        Ok(())
    }

    /// §6.2.
    fn ivar_list(&mut self, p: u64, rec: &mut Record) {
        let _ = self.ivar_list_inner(p, rec);
    }

    fn ivar_list_inner(&mut self, p: u64, rec: &mut Record) -> Result<(), Abort> {
        let (r, left) = self.map.va2pa(p);
        if r == 0 || !self.fits(r, left) || !self.fits(r, 8) {
            return Ok(());
        }
        let mut hdr = [0u8; 8];
        if !self.read_exact(r, &mut hdr) {
            return Ok(());
        }
        let count = le_u32(&hdr[4..8]);
        let own: Option<Rc<[u8]>> = rec.name.as_deref().map(Rc::from);
        for k in 0..count {
            self.spend_work()?;
            let entry = p.wrapping_add(8).wrapping_add(32 * k);
            let (er, eleft) = self.map.va2pa(entry);
            if er == 0 || !self.fits(er, eleft) || !self.fits(er, 32) {
                return Err(Abort);
            }
            let mut b = [0u8; 32];
            if !self.read_exact(er, &mut b) {
                return Err(Abort);
            }
            let offset_ptr = le_u64(&b[0..8]);
            let mut f = Field { name: None, owner: own.clone(), ty: None, vaddr: offset_ptr, paddr: NONE };
            let (o, l) = self.map.va2pa(offset_ptr);
            if !self.fits(o, 8) {
                return Err(Abort);
            }
            if o != 0 && l >= 8 {
                f.paddr = self.view.u64_at(o).ok_or(Abort)?;
            }
            let (nr, nleft) = self.map.va2pa(le_u64(&b[8..16]));
            if nr != 0 {
                if !self.fits(nr, nleft) {
                    return Err(Abort);
                }
                let s = if self.encrypted {
                    ENCRYPTED.to_vec()
                } else {
                    let w = self.name_read(nr, nleft);
                    if w.got < 1 {
                        return Err(Abort);
                    }
                    w.cstr().to_vec()
                };
                f.name = Some(owner_prefixed(rec.name.as_deref(), b"(ivar)", &s));
            }
            let (tr, tleft) = self.map.va2pa(le_u64(&b[16..24]));
            if tr == 0 || !self.fits(tr, tleft) {
                return Err(Abort);
            }
            f.ty = Some(if self.encrypted { ENCRYPTED.to_vec() } else { self.name_read(tr, tleft).cstr().to_vec() });
            self.spend_keep()?;
            self.fields.push(f);
            rec.fields.append(self.fields.len() - 1);
        }
        if !rec.fields.items.is_empty() {
            let fields = &self.fields;
            sort_list(&mut rec.fields, &mut |&a: &usize, &b: &usize| {
                fields[a].paddr.wrapping_sub(fields[b].paddr) as u32 as i32
            });
        }
        self.fields.push(Field {
            name: Some(b"isa".to_vec()),
            owner: own,
            ty: Some(b"struct objc_class *".to_vec()),
            vaddr: NONE,
            paddr: NONE,
        });
        rec.fields.prepend(self.fields.len() - 1);
        Ok(())
    }

    /// §6.3.
    fn property_list(&mut self, p: u64, rec: &mut Record) {
        let _ = self.property_list_inner(p, rec);
    }

    fn property_list_inner(&mut self, p: u64, rec: &mut Record) -> Result<(), Abort> {
        let (r, left) = self.map.va2pa(p);
        if r == 0 || !self.fits(r, left) || !self.fits(r, 8) {
            return Ok(());
        }
        let mut hdr = [0u8; 8];
        if !self.read_exact(r, &mut hdr[..left.min(8) as usize]) {
            return Ok(());
        }
        let count = le_u32(&hdr[4..8]);
        let own: Option<Rc<[u8]>> = rec.name.as_deref().map(Rc::from);
        let mut b = [0u8; 16];
        for k in 0..count {
            self.spend_work()?;
            let entry = p.wrapping_add(8).wrapping_add(16 * k);
            let (er, eleft) = self.map.va2pa(entry);
            if er == 0 || !self.fits(er, eleft) || !self.fits(er, 16) {
                return Err(Abort);
            }
            if !self.read_exact(er, &mut b[..eleft.min(16) as usize]) {
                return Err(Abort);
            }
            let (nr, nleft) = self.map.va2pa(le_u64(&b[0..8]));
            let mut name = None;
            if nr != 0 {
                if !self.fits(nr, nleft) {
                    return Err(Abort);
                }
                let s = if self.encrypted {
                    ENCRYPTED.to_vec()
                } else {
                    let w = self.name_read(nr, nleft);
                    if w.got != w.n {
                        return Err(Abort);
                    }
                    w.cstr().to_vec()
                };
                name = Some(owner_prefixed(rec.name.as_deref(), b"(property)", &s));
            }
            self.spend_keep()?;
            self.fields.push(Field { name, owner: own.clone(), ty: None, vaddr: NONE, paddr: NONE });
            rec.fields.append(self.fields.len() - 1);
        }
        Ok(())
    }

    /// §6.5.1: the protocols' methods become the record's.
    fn protocol_list(&mut self, p: u64, rec: &mut Record) {
        let _ = self.protocol_list_inner(p, rec);
    }

    fn protocol_list_inner(&mut self, p: u64, rec: &mut Record) -> Result<(), Abort> {
        let (r, left) = self.map.va2pa(p);
        if r == 0 || !self.fits(r, left) || !self.fits(r, 8) {
            return Ok(());
        }
        let mut hdr = [0u8; 8];
        if !self.read_exact(r, &mut hdr[..left.min(8) as usize]) {
            return Ok(());
        }
        let count = le_u64(&hdr);
        let mut ptr = [0u8; 8];
        let mut proto = [0u8; 64];
        let mut cursor = p.wrapping_add(8);
        let mut k: u32 = 0;
        while u64::from(k) < count {
            self.spend_work()?;
            let (cr, cleft) = self.map.va2pa(cursor);
            if cr == 0 || !self.fits(cr, cleft) || !self.fits(cr, 8) {
                return Err(Abort);
            }
            let n = if cleft < 4 { cleft } else { 8 };
            if !self.read_exact(cr, &mut ptr[..n as usize]) {
                return Err(Abort);
            }
            let (pr, pleft) = self.map.va2pa(le_u64(&ptr));
            if pr == 0 || !self.fits(pr, pleft) || !self.fits(pr, 64) {
                return Err(Abort);
            }
            if !self.read_exact(pr, &mut proto[..pleft.min(64) as usize]) {
                return Err(Abort);
            }
            let (nr, nleft) = self.map.va2pa(le_u64(&proto[8..16]));
            let mut owner = None;
            if nr != 0 {
                if !self.fits(nr, nleft) {
                    return Err(Abort);
                }
                let s = if self.encrypted {
                    ENCRYPTED.to_vec()
                } else {
                    let w = self.name_read(nr, nleft);
                    if w.got != w.n {
                        return Err(Abort);
                    }
                    w.cstr().to_vec()
                };
                owner = Some(Rc::from(owner_prefixed(rec.name.as_deref(), b"(protocol)", &s)));
            }
            let inst = le_u64(&proto[24..32]);
            let cls = le_u64(&proto[32..40]);
            if inst != 0 {
                self.method_list(inst, owner.clone(), false, rec);
            }
            if cls != 0 {
                self.method_list(cls, owner, true, rec);
            }
            cursor = cursor.wrapping_add(4);
            k = k.wrapping_add(1);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// §6.6 Swift class names

/// C `atoi` from `at` in `w` (bytes outside read as 0): whitespace, sign,
/// digits, saturating at 64 bits, then truncated to 32 bits. Also returns
/// where the run of digits starting at `at` ends.
fn atoi(w: &[u8], at: i64) -> (i64, i64) {
    let byte = |i: i64| if i < 0 { 0 } else { w.get(i as usize).copied().unwrap_or(0) };
    let mut i = at;
    while matches!(byte(i), b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let neg = byte(i) == b'-';
    if matches!(byte(i), b'+' | b'-') {
        i += 1;
    }
    let mut v: i64 = 0;
    while byte(i).is_ascii_digit() {
        let d = i64::from(byte(i) - b'0');
        v = if neg { v.saturating_mul(10).saturating_sub(d) } else { v.saturating_mul(10).saturating_add(d) };
        i += 1;
    }
    let mut end = at;
    while byte(end).is_ascii_digit() {
        end += 1;
    }
    (i64::from(v as i32), end)
}

/// `_TtC<len><module>[P<len><discriminator>]<len><class>` → `module.class`;
/// anything else (or a malformed name) is the C string unchanged.
fn swift_class_name(w: &[u8]) -> Vec<u8> {
    let byte = |i: i64| if i < 0 { 0 } else { w.get(i as usize).copied().unwrap_or(0) };
    let cstr = &w[..w.iter().position(|&c| c == 0).unwrap_or(w.len())];
    if !cstr.starts_with(b"_TtC") {
        return cstr.to_vec();
    }
    let strlen = |from: i64| {
        let mut i = from;
        while byte(i) != 0 {
            i += 1;
        }
        i - from
    };
    let take = |from: i64, len: i64| -> Option<Vec<u8>> {
        if len < 0 {
            return None;
        }
        let mut v = Vec::new();
        let mut i = from;
        while i - from < len && byte(i) != 0 {
            v.push(byte(i));
            i += 1;
        }
        Some(v)
    };
    let mut pos: i64 = 4;
    while byte(pos) != 0 && !byte(pos).is_ascii_digit() {
        pos += 1;
    }
    let (l1, end1) = atoi(w, pos);
    if l1 == 0 || l1 >= strlen(pos) {
        return cstr.to_vec();
    }
    let module = take(end1, l1);
    pos = end1 + l1;
    if byte(pos) == b'P' {
        let (l2, end2) = atoi(w, pos + 1);
        pos = end2 + l2;
    }
    let (l3, end3) = atoi(w, pos);
    if l3 == 0 || l3 >= strlen(pos) {
        return cstr.to_vec();
    }
    let class = take(end3, l3);
    let mut out = module.unwrap_or_else(|| b"(null)".to_vec());
    out.push(b'.');
    out.extend(class.unwrap_or_else(|| b"(null)".to_vec()));
    out
}

// ---------------------------------------------------------------------------
// Stage 3: ordering

/// Rizin's list sort: exchange sort up to 43 elements, else top-down merge
/// sort. The comparators are not total orders, so the algorithm matters.
fn sort_list(list: &mut List, cmp: &mut dyn FnMut(&usize, &usize) -> i32) {
    if list.sorted {
        return;
    }
    if list.items.len() <= EXCHANGE_SORT_MAX {
        let v = &mut list.items;
        for i in 0..v.len() {
            for j in i + 1..v.len() {
                if cmp(&v[i], &v[j]) > 0 {
                    v.swap(i, j);
                }
            }
        }
    } else {
        merge_sort(&mut list.items, cmp);
    }
    list.sorted = true;
}

/// Top-down merge sort; the first half holds `ceil(n/2)`, and ties take from it.
fn merge_sort<T>(v: &mut Vec<T>, cmp: &mut dyn FnMut(&T, &T) -> i32) {
    if v.len() <= 1 {
        return;
    }
    let mut right = v.split_off(v.len().div_ceil(2));
    let mut left = std::mem::take(v);
    merge_sort(&mut left, cmp);
    merge_sort(&mut right, cmp);
    v.reserve(left.len() + right.len());
    let mut l = left.into_iter().peekable();
    let mut r = right.into_iter().peekable();
    loop {
        let take_left = match (l.peek(), r.peek()) {
            (Some(a), Some(b)) => cmp(a, b) <= 0,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        let next = if take_left { l.next() } else { r.next() };
        v.extend(next);
    }
}

fn diff32(a: u64, b: u64) -> i32 {
    a.wrapping_sub(b) as u32 as i32
}

fn bytes_cmp(a: &[u8], b: &[u8]) -> i32 {
    match a.cmp(b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

fn entry_cmp(
    (av, ap, ao, an): (u64, u64, Option<&[u8]>, Option<&[u8]>),
    (bv, bp, bo, bn): (u64, u64, Option<&[u8]>, Option<&[u8]>),
) -> i32 {
    if av != bv {
        return diff32(av, bv);
    }
    if ap != bp {
        return diff32(ap, bp);
    }
    if let (Some(a), Some(b)) = (ao, bo) {
        let c = bytes_cmp(a, b);
        if c != 0 {
            return c;
        }
    }
    if let (Some(a), Some(b)) = (an, bn) {
        return bytes_cmp(a, b);
    }
    0
}

fn entry_cmp_method(a: &Method, b: &Method) -> i32 {
    entry_cmp(
        (a.vaddr, a.paddr, a.owner.as_deref(), a.name.as_deref()),
        (b.vaddr, b.paddr, b.owner.as_deref(), b.name.as_deref()),
    )
}

fn entry_cmp_field(a: &Field, b: &Field) -> i32 {
    entry_cmp(
        (a.vaddr, a.paddr, a.owner.as_deref(), a.name.as_deref()),
        (b.vaddr, b.paddr, b.owner.as_deref(), b.name.as_deref()),
    )
}

fn sort_entries<T>(list: &mut List, arena: &[T], cmp: fn(&T, &T) -> i32) {
    sort_list(list, &mut |&a, &b| cmp(&arena[a], &arena[b]));
}

fn class_cmp(a: &Record, b: &Record) -> i32 {
    if let (Some(x), Some(y)) = (&a.name, &b.name) {
        let c = bytes_cmp(x, y);
        if c != 0 {
            return c;
        }
    }
    diff32(a.addr, b.addr)
}

// ---------------------------------------------------------------------------
// Stage 4: language post-processing

fn key(owner: Option<&[u8]>, name: Option<&[u8]>) -> Vec<u8> {
    let mut k = owner.unwrap_or(b"(null)").to_vec();
    k.push(b'#');
    k.extend_from_slice(name.unwrap_or(b"(null)"));
    k
}

struct Post<'a> {
    records: &'a mut Vec<Record>,
    methods: &'a mut Vec<Method>,
    fields: &'a mut Vec<Field>,
    by_name: HashMap<Vec<u8>, usize>,
    method_keys: HashMap<Vec<u8>, usize>,
    field_keys: HashMap<Vec<u8>, usize>,
    added: bool,
    scan_budget: u64,
}

impl<'a> Post<'a> {
    fn new(records: &'a mut Vec<Record>, methods: &'a mut Vec<Method>, fields: &'a mut Vec<Field>) -> Post<'a> {
        let mut by_name = HashMap::new();
        let mut method_keys = HashMap::new();
        let mut field_keys = HashMap::new();
        for (i, r) in records.iter().enumerate() {
            if let Some(n) = &r.name {
                by_name.entry(n.clone()).or_insert(i);
            }
            for &m in &r.methods.items {
                method_keys.entry(key(methods[m].owner.as_deref(), methods[m].name.as_deref())).or_insert(m);
            }
            for &f in &r.fields.items {
                field_keys.entry(key(fields[f].owner.as_deref(), fields[f].name.as_deref())).or_insert(f);
            }
        }
        Post { records, methods, fields, by_name, method_keys, field_keys, added: false, scan_budget: INSERT_SCAN_BUDGET }
    }

    /// §8.2.
    fn add_class(&mut self, name: &[u8]) -> Option<usize> {
        if name.is_empty() {
            return None;
        }
        if let Some(&i) = self.by_name.get(name) {
            return Some(i);
        }
        let mut r = Record::new();
        r.name = Some(name.to_vec());
        r.addr = NONE;
        self.records.push(r);
        let i = self.records.len() - 1;
        self.by_name.insert(name.to_vec(), i);
        self.added = true;
        Some(i)
    }

    /// Insert before the first element `x` does not compare above.
    fn sorted_insert(&mut self, list_of: fn(&mut Record) -> &mut List, rec: usize, x: usize, cmp: &dyn Fn(usize, usize) -> i32) {
        let list = list_of(&mut self.records[rec]);
        let mut at = list.items.len();
        for (i, &e) in list.items.iter().enumerate() {
            if self.scan_budget == 0 {
                break;
            }
            self.scan_budget -= 1;
            if cmp(x, e) <= 0 {
                at = i;
                break;
            }
        }
        list.items.insert(at, x);
        list.sorted = true;
    }

    /// §8.3, methods.
    fn add_method(&mut self, class: &[u8], member: &[u8], paddr: u64, vaddr: u64) {
        if class.is_empty() || member.is_empty() {
            return;
        }
        let k = key(Some(class), Some(member));
        if let Some(&m) = self.method_keys.get(&k) {
            let e = &mut self.methods[m];
            if e.paddr == NONE && paddr != NONE {
                e.paddr = paddr;
            }
            if e.vaddr == NONE && vaddr != NONE {
                e.vaddr = vaddr;
            }
            return;
        }
        let Some(rec) = self.add_class(class) else { return };
        self.methods.push(Method { name: Some(member.to_vec()), owner: Some(Rc::from(class)), vaddr, paddr, class_method: false });
        let x = self.methods.len() - 1;
        let methods = &*self.methods;
        sort_entries(&mut self.records[rec].methods, methods, entry_cmp_method);
        let methods = std::mem::take(self.methods);
        self.sorted_insert(|r| &mut r.methods, rec, x, &|a, b| entry_cmp_method(&methods[a], &methods[b]));
        *self.methods = methods;
        self.method_keys.insert(k, x);
    }

    /// §8.3, fields.
    fn add_field(&mut self, class: &[u8], member: &[u8], paddr: u64, vaddr: u64) {
        if class.is_empty() || member.is_empty() {
            return;
        }
        let k = key(Some(class), Some(member));
        if let Some(&f) = self.field_keys.get(&k) {
            let e = &mut self.fields[f];
            if e.paddr == NONE {
                e.paddr = paddr;
            }
            if e.vaddr == NONE {
                e.vaddr = vaddr;
            }
            return;
        }
        let Some(rec) = self.add_class(class) else { return };
        self.fields.push(Field { name: Some(member.to_vec()), owner: Some(Rc::from(class)), ty: None, vaddr, paddr });
        let x = self.fields.len() - 1;
        let fields = &*self.fields;
        sort_entries(&mut self.records[rec].fields, fields, entry_cmp_field);
        let fields = std::mem::take(self.fields);
        self.sorted_insert(|r| &mut r.fields, rec, x, &|a, b| entry_cmp_field(&fields[a], &fields[b]));
        *self.fields = fields;
        self.field_keys.insert(k, x);
    }

    /// §8.4: split a demangled C++ name into class and member.
    fn cxx_name(&mut self, d: &str, paddr: u64, vaddr: u64) {
        if d.contains(" for ") || d.contains(" to ") {
            return;
        }
        const ANON: &str = "(anonymous namespace)::";
        let paren = match d.strip_prefix(ANON) {
            Some(rest) => rest.find('(').map(|i| i + ANON.len()),
            None => d.find('('),
        };
        let (is_method, limit) = match paren {
            Some(i) => (true, i),
            None => (false, d.len().saturating_sub(1)),
        };
        let b = d.as_bytes();
        let mut depth = 0usize;
        let mut split = None;
        for i in 0..limit {
            match b[i] {
                b'<' => depth += 1,
                b'>' => depth = depth.saturating_sub(1),
                b':' if depth == 0 && b.get(i + 1) == Some(&b':') => split = Some(i),
                _ => {}
            }
        }
        let Some(at) = split else { return };
        let (class, member) = (&b[..at], &b[at + 2..]);
        if member.is_empty() {
            return;
        }
        if is_method {
            self.add_method(class, member, paddr, vaddr);
        } else {
            self.add_field(class, member, paddr, vaddr);
        }
    }

    fn cxx(&mut self, bin: &MachOBinary, relocs: &Relocs) {
        for s in symbols(bin) {
            if let Some(d) = Language::Cxx.demangle(&String::from_utf8_lossy(&s.name)) {
                self.cxx_name(&d, s.paddr, s.vaddr);
            }
        }
        for imp in iij(bin) {
            if let Some(d) = imp.dname {
                self.cxx_name(&d, NONE, NONE);
            }
        }
        for name in relocs.names_in_order().filter(|n| !n.is_empty()) {
            let raw = String::from_utf8_lossy(name);
            if let Some(d) = Language::Cxx.demangle(import_name(&raw).1) {
                self.cxx_name(&d, NONE, NONE);
            }
        }
    }

    /// §8.5: class names guessed from dotted symbol names.
    fn objc(&mut self, bin: &MachOBinary) {
        for s in symbols(bin) {
            let raw = String::from_utf8_lossy(&s.name);
            if let Some(class) = objc_dotted_class(&raw) {
                self.add_class(class.as_bytes());
            }
        }
    }
}

/// The class §8.5 derives from a symbol, if any.
fn objc_dotted_class(raw: &str) -> Option<String> {
    let d = Language::ObjC.demangle(raw)?;
    let dot = d.find('.')?;
    if raw.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
        let cut = dot.min(raw.len());
        return Some(String::from_utf8_lossy(&raw.as_bytes()[..cut]).into_owned());
    }
    let after = &d[dot + 1..];
    if !after.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
        return None;
    }
    after.find('.').map(|e| after[..e].to_string())
}

#[cfg(test)]
mod tests;
