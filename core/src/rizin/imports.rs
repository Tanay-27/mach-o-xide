//! `iij`: the import list Rizin 0.9.0 reports for a Mach-O, plus the language
//! guess its demanglers are chosen by.
//!
//! Written from the clean-room specifications `imports.md` and `demangle.md`
//! §2-§3. Mach-O layouts (nlist_64, LC_DYSYMTAB, the indirect symbol table,
//! `S_SYMBOL_STUBS`, the chained-fixups header and import formats) come from
//! Apple's public headers; everything else reproduces observed output.
//!
//! The symbol-table readers here are shared with [`super::symbols`].

use std::borrow::Cow;
use std::collections::HashMap;

use super::demangle::Language;
use crate::binary::MachOBinary;
use crate::macho::{DylibKind, LoadCommands};

/// `S_SYMBOL_STUBS`, the section type of import stubs.
pub(super) const S_SYMBOL_STUBS: u32 = 8;

/// Chained-import names longer than this are dropped.
const MAX_CHAINED_NAME: usize = 256;

/// One `iij` record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RzImport {
    pub ordinal: u32,
    /// `FUNC`, `OBJC_CLASS` or `OBJC_METACLASS`.
    pub kind: &'static str,
    /// The demangled name when there is one, else the stripped name.
    pub name: String,
    pub dname: Option<String>,
    pub plt: Option<u64>,
}

fn u32_at(b: &[u8], off: u64) -> Option<u32> {
    let o = usize::try_from(off).ok()?;
    let s = b.get(o..o.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn u64_at(b: &[u8], off: u64) -> Option<u64> {
    let o = usize::try_from(off).ok()?;
    let s = b.get(o..o.checked_add(8)?)?;
    let mut a = [0u8; 8];
    a.copy_from_slice(s);
    Some(u64::from_le_bytes(a))
}

/// `[off, off + len)` as a slice of `b`, when it lies entirely inside.
fn range(b: &[u8], off: u64, len: u64) -> Option<&[u8]> {
    let end = off.checked_add(len)?;
    let (o, e) = (usize::try_from(off).ok()?, usize::try_from(end).ok()?);
    b.get(o..e)
}

/// One nlist_64 entry.
#[derive(Debug, Clone, Copy)]
pub(super) struct Nlist {
    pub strx: u32,
    pub ty: u8,
    pub sect: u8,
    pub value: u64,
}

/// A valid LC_SYMTAB: the nlist array and the string table.
pub(super) struct SymTable<'a> {
    syms: &'a [u8],
    strs: &'a [u8],
    pub nsyms: u32,
}

impl<'a> SymTable<'a> {
    /// The table, when LC_SYMTAB is present and both parts lie in the slice.
    pub(super) fn new(data: &'a [u8], lc: &LoadCommands) -> Option<SymTable<'a>> {
        let st = lc.symtab.as_ref()?;
        if st.nsyms == 0 || st.strsize == 0 || st.strsize as usize >= data.len() {
            return None;
        }
        let syms = range(data, u64::from(st.symoff), u64::from(st.nsyms) * 16)?;
        let strs = range(data, u64::from(st.stroff), u64::from(st.strsize))?;
        Some(SymTable { syms, strs, nsyms: st.nsyms })
    }

    pub(super) fn get(&self, i: u32) -> Option<Nlist> {
        let o = (i as usize).checked_mul(16)?;
        let e = self.syms.get(o..o.checked_add(16)?)?;
        let mut v = [0u8; 8];
        v.copy_from_slice(&e[8..16]);
        Some(Nlist {
            strx: u32::from_le_bytes([e[0], e[1], e[2], e[3]]),
            ty: e[4],
            sect: e[5],
            value: u64::from_le_bytes(v),
        })
    }

    /// The symbol name: up to the first 0x00 or 0xFF byte; `None` when the
    /// index is outside the string table or the name is empty.
    pub(super) fn name_of(&self, n: &Nlist) -> Option<&'a [u8]> {
        let rest = self.strs.get(n.strx as usize..)?;
        let len = rest.iter().position(|&c| c == 0 || c == 0xff).unwrap_or(rest.len());
        (len > 0).then(|| &rest[..len])
    }

    pub(super) fn name(&self, i: u32) -> Option<&'a [u8]> {
        self.name_of(&self.get(i)?)
    }

    /// The name as stubs see it: up to the first 0x00 only; `???` when the
    /// index is outside the string table. May be empty.
    pub(super) fn stub_name(&self, i: u32) -> &'a [u8] {
        let Some(n) = self.get(i) else { return b"???" };
        let Some(rest) = self.strs.get(n.strx as usize..).filter(|r| !r.is_empty()) else {
            return b"???";
        };
        let len = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        &rest[..len]
    }
}

/// Bytes as text, invalid UTF-8 replaced.
pub(super) fn lossy(b: &[u8]) -> Cow<'_, str> {
    String::from_utf8_lossy(b)
}

/// The indirect symbol table (symbol indices), when LC_DYSYMTAB declares a
/// non-empty one inside the slice.
pub(super) fn indirect_table<'a>(data: &'a [u8], lc: &LoadCommands) -> Option<&'a [u8]> {
    let dy = lc.dysymtab.as_ref()?;
    if dy.nindirectsyms == 0 {
        return None;
    }
    range(data, u64::from(dy.indirectsymoff), u64::from(dy.nindirectsyms) * 4)
}

/// For each symbol index bound to an import stub, the first such stub (in
/// section, then entry order): `(slice file offset, address)`.
pub(super) fn first_stubs(data: &[u8], lc: &LoadCommands) -> HashMap<u32, (u64, u64)> {
    let mut map = HashMap::new();
    let Some(ind) = indirect_table(data, lc) else { return map };
    let entries = (ind.len() / 4) as u64;
    let len = data.len() as u64;
    for s in &lc.sections {
        if s.flags & 0xff != S_SYMBOL_STUBS || s.reserved2 == 0 || u64::from(s.offset) > len {
            continue;
        }
        let size = if s.size > len { len - u64::from(s.offset) } else { s.size };
        let stride = u64::from(s.reserved2);
        let n = size / stride;
        // Entries past the indirect table are skipped anyway.
        let n = n.min(entries.saturating_sub(u64::from(s.reserved1)));
        for j in 0..n {
            let k = u64::from(s.reserved1) + j;
            let delta = j * stride;
            if delta > 0x7fff_ffff {
                break;
            }
            let k = k as usize * 4;
            let sym = u32::from_le_bytes([ind[k], ind[k + 1], ind[k + 2], ind[k + 3]]);
            map.entry(sym)
                .or_insert((u64::from(s.offset).wrapping_add(delta), s.addr.wrapping_add(delta)));
        }
    }
    map
}

/// `(type, name)` of a raw import name: the ObjC class prefixes give the
/// type and are removed, then one leading `_`.
pub(super) fn import_name(raw: &str) -> (&'static str, &str) {
    let (kind, rest) = if let Some(r) = raw.strip_prefix("_OBJC_CLASS_$") {
        ("OBJC_CLASS", r)
    } else if let Some(r) = raw.strip_prefix("_OBJC_METACLASS_$") {
        ("OBJC_METACLASS", r)
    } else {
        ("FUNC", raw)
    };
    (kind, rest.strip_prefix('_').unwrap_or(rest))
}

/// Chained-fixup import names by ordinal (`None` for an entry without a
/// usable name), or `None` when the binary is not treated as chained.
pub(super) fn chained_import_names(data: &[u8], lc: &LoadCommands) -> Option<Vec<Option<String>>> {
    let cf = lc.chained_fixups.as_ref()?;
    if cf.size < 28 {
        return None;
    }
    let base = u64::from(cf.off);
    let mut h = [0u32; 7];
    for (i, v) in h.iter_mut().enumerate() {
        *v = u32_at(data, base + 4 * i as u64)?;
    }
    let [version, starts, imports, symbols, count, format, sym_format] = h;
    if version != 0 || starts > cf.size {
        return None;
    }
    u32_at(data, base + u64::from(starts))?;
    let width: u64 = match format {
        1 => 4,
        2 => 8,
        3 => 16,
        _ => return Some(Vec::new()),
    };
    let count = count.min(crate::symbols::MAX_IMPORTS);
    let mut out = Vec::new();
    for i in 0..u64::from(count) {
        let at = base + u64::from(imports) + i * width;
        let Some(entry) = range(data, at, width) else { break };
        if sym_format != 0 {
            out.push(None);
            continue;
        }
        let first = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let name_off = match format {
            3 => u64_at(entry, 0).map_or(0, |v| v >> 32),
            _ => u64::from(first >> 9),
        };
        let start = base + u64::from(symbols) + name_off;
        out.push(chained_name(data, start));
    }
    Some(out)
}

fn chained_name(data: &[u8], start: u64) -> Option<String> {
    let s = usize::try_from(start).ok()?;
    let rest = data.get(s..)?;
    // Only the first MAX + 1 bytes matter: a longer name is dropped.
    let window = &rest[..rest.len().min(MAX_CHAINED_NAME + 1)];
    let len = window.iter().position(|&c| c == 0)?;
    Some(lossy(&window[..len]).into_owned())
}

/// The raw import names in output order, with their ordinals.
fn raw_imports(bin: &MachOBinary) -> Vec<(u32, String)> {
    let data = bin.data();
    let lc = &bin.lc;
    if let Some(names) = chained_import_names(data, lc) {
        return names.into_iter().enumerate().filter_map(|(i, n)| Some((i as u32, n?))).collect();
    }
    let (Some(dy), Some(t)) = (lc.dysymtab.as_ref(), SymTable::new(data, lc)) else { return Vec::new() };
    if lc.sections.is_empty() || indirect_table(data, lc).is_none() || dy.nundefsym > 0xfffff {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..dy.nundefsym {
        let idx = u64::from(dy.iundefsym) + u64::from(i);
        if idx >= u64::from(t.nsyms) {
            break;
        }
        if let Some(n) = t.name(idx as u32) {
            out.push((i, lossy(n).into_owned()));
        }
    }
    out
}

/// Stub address per import name (one leading `_` removed), first one wins.
fn stub_addresses(bin: &MachOBinary) -> HashMap<String, u64> {
    let data = bin.data();
    let lc = &bin.lc;
    let mut out = HashMap::new();
    let (Some(dy), Some(t)) = (lc.dysymtab.as_ref(), SymTable::new(data, lc)) else { return out };
    if indirect_table(data, lc).is_none() {
        return out;
    }
    let stubs = first_stubs(data, lc);
    let end = u64::from(t.nsyms).min(u64::from(dy.iundefsym) + u64::from(dy.nundefsym));
    for idx in u64::from(dy.iundefsym)..end {
        let idx = idx as u32;
        let Some(&(_, addr)) = stubs.get(&idx) else { continue };
        let raw = t.stub_name(idx);
        let key = raw.strip_prefix(b"_").unwrap_or(raw);
        if key.is_empty() || addr < 100 {
            continue;
        }
        out.entry(lossy(key).into_owned()).or_insert(addr);
    }
    out
}

/// `iij`: Rizin's import list.
pub fn iij(bin: &MachOBinary) -> Vec<RzImport> {
    let raw = raw_imports(bin);
    if raw.is_empty() {
        return Vec::new();
    }
    let lang = language(bin);
    let plt = stub_addresses(bin);
    raw.iter()
        .map(|(ordinal, raw)| {
            let (kind, name) = import_name(raw);
            let dname = lang.demangle(name);
            RzImport {
                ordinal: *ordinal,
                kind,
                name: dname.clone().unwrap_or_else(|| name.to_string()),
                dname,
                plt: plt.get(name).copied(),
            }
        })
        .collect()
}

/// The language Rizin detects for the binary (demangle.md §2).
pub fn language(bin: &MachOBinary) -> Language {
    let data = bin.data();
    let lc = &bin.lc;
    let objc_import = raw_imports(bin).iter().any(|(_, r)| import_name(r).1.starts_with("objc_"));
    let mut cpp = false;
    let linked = |k: DylibKind| matches!(k, DylibKind::Load | DylibKind::Weak | DylibKind::Reexport | DylibKind::Lazy | DylibKind::Upward);
    for d in lc.dylibs.iter().filter(|d| linked(d.kind)) {
        let p = d.path.as_str();
        if p.contains("swift") {
            return Language::Swift;
        } else if p.contains("stdc++") || p.contains("c++") {
            cpp = true;
        } else if p.contains("msvcp") {
            return Language::Other;
        } else if p.contains("phobos") {
            return Language::DLang;
        }
    }
    if objc_import {
        return Language::ObjC;
    }
    if let Some(t) = SymTable::new(data, lc) {
        for i in 0..t.nsyms {
            let Some(n) = t.get(i) else { break };
            if n.ty & 0xe0 != 0 {
                continue;
            }
            let Some(name) = t.name_of(&n) else { continue };
            let s = lossy(name);
            if s.contains("_$LT$") || s.contains("_rust_oom") {
                return Language::Rust;
            } else if s.starts_with("go.") || s.contains("gopclntab") {
                return Language::Go;
            } else if s.contains("swift_once") {
                return Language::Swift;
            } else if s.starts_with("_Z") || s.starts_with("__Z") {
                cpp = true;
            } else if s.starts_with("_OBJC_") {
                return Language::ObjC;
            } else if s.starts_with("_D2") || s.starts_with("_D4") {
                return Language::DLang;
            } else if s.contains("kotlin_")
                || s.contains("_groovy")
                || s.contains("io_flutter_")
                || s.contains("$_$")
                || s.contains("_$$_")
                || s.starts_with('?')
                || s.starts_with("NimMain")
                || s.ends_with(".nim.c")
            {
                return Language::Other;
            }
        }
    }
    if lc.sections.iter().any(|s| s.sectname.contains("gopclntab") || s.sectname.contains("go_export")) {
        return Language::Go;
    }
    if cpp { Language::Cxx } else { Language::C }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_names() {
        assert_eq!(import_name("_OBJC_CLASS_$_NSObject"), ("OBJC_CLASS", "NSObject"));
        assert_eq!(import_name("_OBJC_METACLASS_$_NSObject"), ("OBJC_METACLASS", "NSObject"));
        assert_eq!(import_name("__ZNSt9exceptionD2Ev"), ("FUNC", "_ZNSt9exceptionD2Ev"));
        assert_eq!(import_name("dyld_stub_binder"), ("FUNC", "dyld_stub_binder"));
        assert_eq!(import_name("___stack_chk_fail"), ("FUNC", "__stack_chk_fail"));
    }

    #[test]
    fn chained_names_are_cut_at_256_bytes() {
        let mut d = vec![b'a'; 300];
        d[256] = 0;
        assert_eq!(chained_name(&d, 0).map(|s| s.len()), Some(256));
        d[256] = b'a';
        d[257] = 0;
        assert_eq!(chained_name(&d, 0), None);
        assert_eq!(chained_name(b"abc", 0), None);
        assert_eq!(chained_name(b"abc\0", 1).as_deref(), Some("bc"));
        assert_eq!(chained_name(b"abc\0", 9), None);
    }
}
