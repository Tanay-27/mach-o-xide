//! Symbol table, imports (chained fixups or dyld_info binds), and the address maps
//! that name stubs and GOT slots.

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::macho::{
    LoadCommands, S_LAZY_SYMBOL_POINTERS, S_NON_LAZY_SYMBOL_POINTERS, S_SYMBOL_STUBS,
};
use crate::reader::{cstr, sleb, slice, u16le, u32le, u64le, uleb};

const N_STAB: u8 = 0xe0;
const N_TYPE: u8 = 0x0e;
const N_EXT: u8 = 0x01;
const N_UNDF: u8 = 0x0;
const N_SECT: u8 = 0xe;
const INDIRECT_SYMBOL_LOCAL: u32 = 0x8000_0000;
const INDIRECT_SYMBOL_ABS: u32 = 0x4000_0000;

pub const MAX_SYMBOLS: u32 = 1 << 24;
pub const MAX_IMPORTS: u32 = 1 << 22;

#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: Box<str>,
    pub addr: u64,
    pub n_type: u8,
    pub n_sect: u8,
    pub n_desc: u16,
}

impl Symbol {
    pub fn is_undefined(&self) -> bool {
        self.n_type & N_TYPE == N_UNDF
    }
    pub fn is_defined_in_section(&self) -> bool {
        self.n_type & N_TYPE == N_SECT
    }
    pub fn is_external(&self) -> bool {
        self.n_type & N_EXT != 0
    }
    pub fn library_ordinal(&self) -> i64 {
        let o = (self.n_desc >> 8) as u8;
        match o {
            0xfe => -2, // DYNAMIC_LOOKUP
            0xff => -1, // EXECUTABLE
            n => i64::from(n),
        }
    }
}

/// Parse the nlist_64 table. Debug (stab) entries are skipped.
pub fn parse_symtab(b: &[u8], lc: &LoadCommands) -> Result<Vec<Symbol>> {
    let Some(st) = lc.symtab else { return Ok(Vec::new()) };
    if st.nsyms > MAX_SYMBOLS {
        return Err(Error::Limit(format!("{} symbols", st.nsyms)));
    }
    let table = slice(b, st.symoff.into(), u64::from(st.nsyms) * 16)
        .ok_or_else(|| Error::Malformed("symbol table outside the file".into()))?;
    let strtab = slice(b, st.stroff.into(), st.strsize.into())
        .ok_or_else(|| Error::Malformed("string table outside the file".into()))?;
    let mut out = Vec::with_capacity(st.nsyms as usize);
    for i in 0..st.nsyms as usize {
        let o = i * 16;
        let n_type = table[o + 4];
        if n_type & N_STAB != 0 {
            continue;
        }
        let strx = u32le(table, o).unwrap_or(0) as usize;
        let name = cstr(strtab, strx, 1 << 16).unwrap_or(b"");
        out.push(Symbol {
            name: String::from_utf8_lossy(name).into(),
            addr: u64le(table, o + 8).unwrap_or(0),
            n_type,
            n_sect: table[o + 5],
            n_desc: u16le(table, o + 6).unwrap_or(0),
        });
    }
    Ok(out)
}

/// Raw nlist index → our filtered symbol vector index (stabs are dropped).
fn nlist_index_map(b: &[u8], lc: &LoadCommands) -> Vec<u32> {
    let Some(st) = lc.symtab else { return Vec::new() };
    let Some(table) = slice(b, st.symoff.into(), u64::from(st.nsyms.min(MAX_SYMBOLS)) * 16) else {
        return Vec::new();
    };
    let mut map = Vec::with_capacity(st.nsyms as usize);
    let mut kept = 0u32;
    for i in 0..st.nsyms.min(MAX_SYMBOLS) as usize {
        if table[i * 16 + 4] & N_STAB != 0 {
            map.push(u32::MAX);
        } else {
            map.push(kept);
            kept += 1;
        }
    }
    map
}

#[derive(Debug, Clone)]
pub struct Import {
    pub name: Box<str>,
    pub library_ordinal: i64,
    pub weak: bool,
}

/// Chained-fixup state needed to decode a pointer slot in place.
#[derive(Debug, Clone, Default)]
pub struct ChainedFixups {
    pub imports: Vec<Import>,
    /// pointer_format per segment index (0 = segment has no fixups).
    pub segment_formats: Vec<u16>,
}

pub fn parse_chained_fixups(b: &[u8], lc: &LoadCommands) -> Result<Option<ChainedFixups>> {
    let Some(cf) = lc.chained_fixups else { return Ok(None) };
    let bad = |m: &str| Error::Malformed(format!("chained fixups: {m}"));
    let d = slice(b, cf.off.into(), cf.size.into()).ok_or_else(|| bad("outside the file"))?;
    let starts_offset = u32le(d, 4).ok_or_else(|| bad("header"))? as usize;
    let imports_offset = u32le(d, 8).ok_or_else(|| bad("header"))? as usize;
    let symbols_offset = u32le(d, 12).ok_or_else(|| bad("header"))? as usize;
    let imports_count = u32le(d, 16).ok_or_else(|| bad("header"))?;
    let imports_format = u32le(d, 20).ok_or_else(|| bad("header"))?;
    let symbols_format = u32le(d, 24).ok_or_else(|| bad("header"))?;
    if imports_count > MAX_IMPORTS {
        return Err(Error::Limit(format!("{imports_count} chained imports")));
    }
    if symbols_format != 0 {
        return Err(Error::Unsupported("compressed chained-fixup symbol names".into()));
    }
    let symbols = d.get(symbols_offset..).ok_or_else(|| bad("symbols offset"))?;
    let mut imports = Vec::with_capacity(imports_count as usize);
    for i in 0..imports_count as usize {
        let (ordinal, weak, name_off) = match imports_format {
            1 | 2 => {
                let stride = if imports_format == 1 { 4 } else { 8 };
                let raw = u32le(d, imports_offset + i * stride).ok_or_else(|| bad("import table"))?;
                let ord = (raw & 0xff) as u8;
                let ord = if ord >= 0xf0 { i64::from(ord as i8) } else { i64::from(ord) };
                (ord, raw & 0x100 != 0, (raw >> 9) as usize)
            }
            3 => {
                let raw = u64le(d, imports_offset + i * 16).ok_or_else(|| bad("import table"))?;
                let ord = (raw & 0xffff) as u16;
                let ord = if ord >= 0xfff0 { i64::from(ord as i16) } else { i64::from(ord) };
                (ord, raw & 0x1_0000 != 0, (raw >> 32) as usize)
            }
            f => return Err(Error::Unsupported(format!("chained imports format {f}"))),
        };
        let name = cstr(symbols, name_off, 1 << 16).unwrap_or(b"");
        imports.push(Import { name: String::from_utf8_lossy(name).into(), library_ordinal: ordinal, weak });
    }
    // starts_in_image: seg_count, then seg_info_offset[seg_count].
    let mut segment_formats = vec![0u16; lc.segments.len()];
    if let Some(seg_count) = u32le(d, starts_offset) {
        // segment_formats has one slot per segment, so take() also caps at lc.segments.len().
        for (s, slot) in segment_formats.iter_mut().enumerate().take(seg_count as usize) {
            let info = u32le(d, starts_offset + 4 + s * 4).unwrap_or(0) as usize;
            if info == 0 {
                continue;
            }
            // dyld_chained_starts_in_segment: size u32, page_size u16, pointer_format u16
            if let Some(fmt) = u16le(d, starts_offset + info + 6) {
                *slot = fmt;
            }
        }
    }
    Ok(Some(ChainedFixups { imports, segment_formats }))
}

/// What a pointer-sized slot in the image refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtrTarget {
    Addr(u64),
    /// Index into the import list (chained) or a bind (dyld_info) at that address.
    Import(u32),
    Null,
}

/// Decode a pointer slot in place, given its raw value and the chained pointer
/// format of its segment. `format == 0` means "no chained fixups": the raw value is
/// already a virtual address (dyld_info images store unslid vmaddrs).
pub fn decode_ptr(raw: u64, format: u16, image_base: u64) -> PtrTarget {
    if raw == 0 {
        return PtrTarget::Null;
    }
    match format {
        // DYLD_CHAINED_PTR_64 (2) / PTR_64_OFFSET (6)
        2 | 6 => {
            if raw >> 63 == 1 {
                PtrTarget::Import((raw & 0xff_ffff) as u32)
            } else {
                let target = raw & 0xf_ffff_ffff;
                let high8 = (raw >> 36) & 0xff;
                let t = if format == 6 { image_base + target } else { target };
                PtrTarget::Addr(t | (high8 << 56))
            }
        }
        // ARM64E (1), ARM64E_USERLAND (9), ARM64E_USERLAND24 (12)
        1 | 9 | 12 => {
            let auth = raw >> 63 == 1;
            let bind = (raw >> 62) & 1 == 1;
            let ord_mask = if format == 12 { 0xff_ffff } else { 0xffff };
            match (auth, bind) {
                (_, true) => PtrTarget::Import((raw & ord_mask) as u32),
                (true, false) => PtrTarget::Addr(image_base + (raw & 0xffff_ffff)),
                (false, false) => {
                    let target = raw & 0x7ff_ffff_ffff;
                    let high8 = (raw >> 43) & 0xff;
                    let t = if format == 1 { target } else { image_base + target };
                    PtrTarget::Addr(t | (high8 << 56))
                }
            }
        }
        0 => PtrTarget::Addr(raw),
        // Formats we don't expect in iOS app images: report the low 36 bits as an
        // offset, which is right for the common layouts and harmless otherwise.
        _ => PtrTarget::Addr(image_base + (raw & 0xf_ffff_ffff)),
    }
}

/// One bind from the dyld_info opcode streams.
#[derive(Debug, Clone)]
pub struct Bind {
    pub addr: u64,
    pub import: u32,
}

/// Parse dyld_info bind, weak-bind and lazy-bind streams. Returns the distinct
/// imports and every bound address. Threaded (arm64e pre-chained) binds stop the
/// stream: they are not used by current iOS toolchains.
pub fn parse_dyld_binds(b: &[u8], lc: &LoadCommands) -> (Vec<Import>, Vec<Bind>) {
    let mut imports: Vec<Import> = Vec::new();
    let mut by_key: HashMap<(Box<str>, i64), u32> = HashMap::new();
    let mut binds = Vec::new();
    let Some(info) = lc.dyld_info else { return (imports, binds) };
    for (stream, lazy) in [(info.bind, false), (info.weak_bind, false), (info.lazy_bind, true)] {
        let Some(ops) = slice(b, stream.off.into(), stream.size.into()) else { continue };
        let mut pos = 0usize;
        let (mut ordinal, mut name, mut weak) = (0i64, Box::<str>::from(""), false);
        let mut seg = 0usize;
        let mut addr = 0u64;
        let mut seg_ok = false;
        let mut emit = |addr: u64, name: &str, ordinal: i64, weak: bool,
                        imports: &mut Vec<Import>, binds: &mut Vec<Bind>| {
            let key = (Box::<str>::from(name), ordinal);
            let idx = *by_key.entry(key).or_insert_with(|| {
                imports.push(Import { name: name.into(), library_ordinal: ordinal, weak });
                (imports.len() - 1) as u32
            });
            binds.push(Bind { addr, import: idx });
        };
        // A bind fills a pointer slot: there cannot be more than the file holds.
        let max_binds = (b.len() / 8 + 1).min(1 << 24);
        while pos < ops.len() && binds.len() < max_binds {
            let byte = ops[pos];
            pos += 1;
            let imm = byte & 0x0f;
            match byte & 0xf0 {
                0x00 => {
                    if !lazy {
                        break;
                    }
                }
                0x10 => ordinal = i64::from(imm),
                0x20 => ordinal = uleb(ops, &mut pos).unwrap_or(0) as i64,
                0x30 => ordinal = if imm == 0 { 0 } else { i64::from((0xf0 | imm) as i8) },
                0x40 => {
                    weak = imm & 0x1 != 0;
                    let n = cstr(ops, pos, 1 << 16).unwrap_or(b"");
                    pos += n.len() + 1;
                    name = String::from_utf8_lossy(n).into();
                }
                0x50 => {}
                0x60 => {
                    let _ = sleb(ops, &mut pos);
                }
                0x70 => {
                    seg = usize::from(imm);
                    let o = uleb(ops, &mut pos).unwrap_or(0);
                    seg_ok = seg < lc.segments.len();
                    addr = lc.segments.get(seg).map(|s| s.vmaddr.wrapping_add(o)).unwrap_or(0);
                }
                0x80 => addr = addr.wrapping_add(uleb(ops, &mut pos).unwrap_or(0)),
                0x90 => {
                    if seg_ok {
                        emit(addr, &name, ordinal, weak, &mut imports, &mut binds);
                    }
                    addr = addr.wrapping_add(8);
                }
                0xa0 => {
                    if seg_ok {
                        emit(addr, &name, ordinal, weak, &mut imports, &mut binds);
                    }
                    addr = addr.wrapping_add(8).wrapping_add(uleb(ops, &mut pos).unwrap_or(0));
                }
                0xb0 => {
                    if seg_ok {
                        emit(addr, &name, ordinal, weak, &mut imports, &mut binds);
                    }
                    addr = addr.wrapping_add(8 + u64::from(imm) * 8);
                }
                0xc0 => {
                    let count = uleb(ops, &mut pos).unwrap_or(0).min((max_binds - binds.len()) as u64);
                    let skip = uleb(ops, &mut pos).unwrap_or(0);
                    for _ in 0..count {
                        if seg_ok {
                            emit(addr, &name, ordinal, weak, &mut imports, &mut binds);
                        }
                        addr = addr.wrapping_add(8).wrapping_add(skip);
                    }
                }
                _ => break, // 0xd0 threaded binds, or garbage: stop this stream
            }
        }
        let _ = seg;
    }
    (imports, binds)
}

#[derive(Debug, Clone)]
pub struct Export {
    pub name: Box<str>,
    /// Absolute address (image base + trie offset); None for re-exports.
    pub addr: Option<u64>,
    pub flags: u64,
}

pub const MAX_EXPORTS: usize = 1 << 22;

/// Walk the export trie (LC_DYLD_EXPORTS_TRIE or dyld_info export). Iterative,
/// with a visited set and size caps, so cyclic or deep hostile tries terminate.
pub fn parse_exports(b: &[u8], lc: &LoadCommands) -> Vec<Export> {
    let loc = lc.exports_trie.or_else(|| lc.dyld_info.map(|d| d.export));
    let Some(loc) = loc.filter(|l| l.size > 0) else { return Vec::new() };
    let Some(trie) = slice(b, loc.off.into(), loc.size.into()) else { return Vec::new() };
    let base = lc.image_base();
    let mut out = Vec::new();
    let mut visited = std::collections::HashSet::new();
    let mut stack: Vec<(usize, Vec<u8>)> = vec![(0, Vec::new())];
    while let Some((node, prefix)) = stack.pop() {
        if out.len() >= MAX_EXPORTS || !visited.insert(node) || prefix.len() > 4096 {
            continue;
        }
        let mut p = node;
        let Some(term) = uleb(trie, &mut p) else { continue };
        let children_at = p.saturating_add(term as usize);
        if term > 0 {
            let mut q = p;
            if let Some(flags) = uleb(trie, &mut q) {
                let addr = if flags & 0x08 != 0 { None } else { uleb(trie, &mut q).map(|o| base.wrapping_add(o)) };
                out.push(Export { name: String::from_utf8_lossy(&prefix).into(), addr, flags });
            }
        }
        let mut c = children_at;
        let Some(&count) = trie.get(c) else { continue };
        c += 1;
        for _ in 0..count {
            let Some(edge) = cstr(trie, c, 4096) else { break };
            c += edge.len() + 1;
            let Some(child) = uleb(trie, &mut c) else { break };
            let mut name = prefix.clone();
            name.extend_from_slice(edge);
            if (child as usize) < trie.len() {
                stack.push((child as usize, name));
            }
        }
    }
    out
}

/// Address → symbol name for stubs and non-lazy/lazy pointer slots, from the
/// indirect symbol table. Works for both chained-fixup and dyld_info images.
#[derive(Debug, Default, Clone)]
pub struct IndirectMap {
    /// (stub address, stub size, symbol index), sorted by address.
    pub stubs: Vec<(u64, u32, u32)>,
    /// (pointer slot address, symbol index), sorted by address.
    pub pointers: Vec<(u64, u32)>,
}

pub fn parse_indirect(b: &[u8], lc: &LoadCommands) -> IndirectMap {
    let mut map = IndirectMap::default();
    let Some(dy) = lc.dysymtab else { return map };
    let Some(table) = slice(b, dy.indirectsymoff.into(), u64::from(dy.nindirectsyms.min(MAX_SYMBOLS)) * 4) else {
        return map;
    };
    let idx_map = nlist_index_map(b, lc);
    let entry = |i: usize| -> Option<u32> {
        let raw = u32le(table, i * 4)?;
        if raw & (INDIRECT_SYMBOL_LOCAL | INDIRECT_SYMBOL_ABS) != 0 {
            return None;
        }
        idx_map.get(raw as usize).copied().filter(|&k| k != u32::MAX)
    };
    let table_len = table.len() / 4;
    for s in &lc.sections {
        let ty = s.section_type();
        let first = s.reserved1 as usize;
        // Bounded by both the bytes present and the indirect entries left.
        let left = table_len.saturating_sub(first);
        let backed = s.backed_len(b.len());
        match ty {
            S_SYMBOL_STUBS if s.reserved2 > 0 => {
                let n = ((backed / u64::from(s.reserved2)) as usize).min(left);
                for k in 0..n {
                    if let Some(sym) = entry(first + k) {
                        map.stubs.push((s.addr + (k as u64) * u64::from(s.reserved2), s.reserved2, sym));
                    }
                }
            }
            S_NON_LAZY_SYMBOL_POINTERS | S_LAZY_SYMBOL_POINTERS => {
                let n = ((s.size / 8) as usize).min(left);
                for k in 0..n {
                    if let Some(sym) = entry(first + k) {
                        map.pointers.push((s.addr + (k as u64) * 8, sym));
                    }
                }
            }
            _ => {}
        }
    }
    map.stubs.sort_unstable_by_key(|e| e.0);
    map.pointers.sort_unstable_by_key(|e| e.0);
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_ptr_formats() {
        // PTR_64_OFFSET rebase: target offset 0x1234 from base 0x1_0000_0000.
        assert_eq!(decode_ptr(0x1234, 6, 0x1_0000_0000), PtrTarget::Addr(0x1_0000_1234));
        // PTR_64 rebase: target is a vmaddr.
        assert_eq!(decode_ptr(0x1_0000_1234, 2, 0x1_0000_0000), PtrTarget::Addr(0x1_0000_1234));
        // bind, ordinal 7
        assert_eq!(decode_ptr((1 << 63) | 7, 6, 0), PtrTarget::Import(7));
        // arm64e auth rebase
        assert_eq!(decode_ptr((1 << 63) | 0x40, 9, 0x1000), PtrTarget::Addr(0x1040));
        // arm64e bind
        assert_eq!(decode_ptr((1 << 62) | 3, 9, 0), PtrTarget::Import(3));
        assert_eq!(decode_ptr(0, 6, 0), PtrTarget::Null);
    }
}
