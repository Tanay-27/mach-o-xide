//! The symbol list Rizin 0.9.0 builds when it loads an arm64 Mach-O: defined
//! symbols, import stubs and export-trie entries, in Rizin's order.
//!
//! Written from the clean-room specification `symbols.md`. The nlist_64,
//! LC_DYSYMTAB and export-trie formats are Apple's public ones; the order,
//! limits and address conventions reproduce observed output.

use std::borrow::Cow;
use std::collections::HashSet;

use super::imports::{SymTable, first_stubs};
use crate::binary::MachOBinary;
use crate::macho::LoadCommands;

/// One symbol: raw name bytes (never empty), address and whole-file offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Sym<'a> {
    pub name: Cow<'a, [u8]>,
    pub vaddr: u64,
    pub paddr: u64,
}

/// The first segment mapping `a` gives its file offset; 0 when none does.
fn vaddr_to_paddr(lc: &LoadCommands, a: u64) -> u64 {
    lc.segments
        .iter()
        .find(|g| g.vmaddr <= a && a < g.vmaddr.wrapping_add(g.vmsize))
        .map_or(0, |g| g.fileoff.wrapping_add(a - g.vmaddr))
}

/// The first segment whose file bytes hold `o` gives its address; 0 when none.
fn paddr_to_vaddr(lc: &LoadCommands, o: u64) -> u64 {
    lc.segments
        .iter()
        .find(|g| g.fileoff <= o && o < g.fileoff.wrapping_add(g.filesize))
        .map_or(0, |g| g.vmaddr.wrapping_add(o - g.fileoff))
}

/// One export-trie emission: name and the offset stored for it.
type Export = (Vec<u8>, u64);

/// ULEB128 at `*p` in a trie of `s` bytes (`b` has one extra 0 byte).
fn uleb(b: &[u8], s: usize, p: &mut usize) -> Option<u64> {
    if *p > s {
        return None;
    }
    if *p == s {
        return Some(0);
    }
    if b[*p] == 0 {
        *p += 1;
        return Some(0);
    }
    let mut v = 0u64;
    let mut shift = 0u32;
    loop {
        if *p >= s || shift >= 70 {
            return None;
        }
        let c = b[*p];
        *p += 1;
        if shift < 64 {
            v |= u64::from(c & 0x7f) << shift;
        }
        shift += 7;
        if c & 0x80 == 0 {
            return Some(v);
        }
    }
}

/// The bytes from `q` to the next 0 (empty beyond the buffer).
fn label(b: &[u8], q: usize) -> &[u8] {
    let rest = b.get(q..).unwrap_or(&[]);
    &rest[..rest.iter().position(|&c| c == 0).unwrap_or(rest.len())]
}

struct Visit {
    node: usize,
    descended: u64,
    label: Option<usize>,
    cursor: Option<usize>,
}

/// The export trie of LC_DYLD_INFO(_ONLY), walked as Rizin does (a terminal
/// node with children is emitted again after each child).
fn exports(data: &[u8], lc: &LoadCommands) -> Vec<Export> {
    let mut out = Vec::new();
    let Some(di) = lc.dyld_info.as_ref() else { return out };
    let (off, size) = (di.export.off as usize, di.export.size as usize);
    if size == 0 {
        return out;
    }
    let Some(trie) = off.checked_add(size).and_then(|e| data.get(off..e)) else { return out };
    let s = size;
    let mut b = Vec::with_capacity(s + 1);
    b.extend_from_slice(trie);
    b.push(0);
    let mut budget = data.len().saturating_mul(4).saturating_add(1 << 24);
    let mut stack = vec![Visit { node: 0, descended: 0, label: None, cursor: None }];
    while let Some(top) = stack.last() {
        let mut p = top.node;
        let Some(terminal) = uleb(&b, s, &mut p) else { break };
        if terminal != 0 {
            let Some(flags) = uleb(&b, s, &mut p) else { break };
            let Some(v) = uleb(&b, s, &mut p) else { break };
            let mut resolver = None;
            let reexport = flags & 0x08 != 0;
            if flags & 0x10 != 0 {
                let Some(r) = uleb(&b, s, &mut p) else { break };
                resolver = Some(r);
            } else if reexport {
                p = p.saturating_add(label(&b, p).len() + 1);
            }
            if !reexport {
                let mut name = Vec::new();
                let mut any = false;
                for v in &stack {
                    if let Some(q) = v.label {
                        any = true;
                        name.extend_from_slice(label(&b, q));
                    }
                }
                if !any {
                    break;
                }
                let need = name.len() * if resolver.is_some() { 2 } else { 1 };
                if need > budget {
                    break;
                }
                budget -= need;
                match resolver {
                    Some(r) => {
                        let mut stub = b"stub.".to_vec();
                        stub.extend_from_slice(&name);
                        out.push((stub, v));
                        out.push((name, r));
                    }
                    None => out.push((name, v)),
                }
            }
        }
        let Some(children) = uleb(&b, s, &mut p) else { break };
        let top = stack.last_mut().expect("stack is not empty");
        if top.descended >= children {
            stack.pop();
            continue;
        }
        let start = top.cursor.unwrap_or(p);
        let mut q = start.saturating_add(label(&b, start).len() + 1);
        if q >= s {
            break;
        }
        let Some(child) = uleb(&b, s, &mut q) else { break };
        if child >= s as u64 {
            break;
        }
        let child = child as usize;
        if stack.iter().any(|v| v.node == child) {
            break;
        }
        let top = stack.last_mut().expect("stack is not empty");
        top.descended += 1;
        top.cursor = Some(q);
        stack.push(Visit { node: child, descended: 0, label: Some(start), cursor: None });
    }
    out
}

/// A working-list entry: name (if any), address, slice offset.
type Entry<'a> = (Option<Cow<'a, [u8]>>, u64, u64);

/// Rizin's symbol list for the binary, in its order.
pub(super) fn symbols(bin: &MachOBinary) -> Vec<Sym<'_>> {
    let data = bin.data();
    let lc = &bin.lc;
    let exp = exports(data, lc);
    let ne = exp.len() as u64;
    let table = SymTable::new(data, lc);
    // `entry<i>` names of the nameless section-1 symbols §3.4 may list,
    // made up front so the seen set can borrow every name.
    let entry_names: Vec<(u64, Vec<u8>)> = match &table {
        Some(t) if lc.dysymtab.is_some() => (0..t.nsyms)
            .filter_map(|i| {
                let nl = t.get(i)?;
                (nl.ty & 0xe0 == 0 && nl.sect == 1 && t.name_of(&nl).is_none())
                    .then(|| (u64::from(i), format!("entry{i}").into_bytes()))
            })
            .collect(),
        _ => Vec::new(),
    };
    let mut work: Vec<Entry<'_>> = Vec::new();
    let mut seen: HashSet<(u64, &[u8])> = HashSet::new();
    const NULL: &[u8] = b"(null)";
    let count: u64 = match (&table, lc.dysymtab.as_ref()) {
        (Some(t), Some(dy)) => {
            let sum = dy.nextdefsym.wrapping_add(dy.nlocalsym).wrapping_add(dy.nundefsym);
            let count = u64::from(sum) + u64::from(t.nsyms) + 1;
            let cap = 2 * count;
            for (first, n) in [(dy.iextdefsym, dy.nextdefsym), (dy.ilocalsym, dy.nlocalsym)] {
                if n == 0 {
                    continue;
                }
                let lo = u64::from(first).min(cap);
                let hi = (u64::from(first) + u64::from(n)).min(u64::from(t.nsyms)).min(cap);
                for i in lo..hi {
                    if work.len() as u64 >= count {
                        break;
                    }
                    let Some(nl) = t.get(i as u32) else { break };
                    let name = t.name_of(&nl);
                    if seen.insert((nl.value, name.unwrap_or(NULL))) {
                        work.push((name.map(Cow::Borrowed), nl.value, vaddr_to_paddr(lc, nl.value)));
                    }
                }
            }
            let stubs = first_stubs(data, lc);
            let end = u64::from(t.nsyms).min(u64::from(dy.iundefsym) + u64::from(dy.nundefsym));
            for i in u64::from(dy.iundefsym)..end {
                if work.len() as u64 > count {
                    break;
                }
                let Some(&(off, addr)) = stubs.get(&(i as u32)) else { continue };
                let raw = t.stub_name(i as u32);
                let name = raw.strip_prefix(b"_").unwrap_or(raw);
                work.push((Some(Cow::Borrowed(name)), addr, off));
            }
            let mut i = 0u64;
            while i < u64::from(t.nsyms) && i < count {
                if let Some(nl) = t.get(i as u32)
                    && nl.ty & 0xe0 == 0
                    && nl.sect == 1
                    && (work.len() as u64) < count
                {
                    match t.name_of(&nl) {
                        Some(n) => {
                            if seen.insert((nl.value, n)) {
                                work.push((Some(Cow::Borrowed(n)), nl.value, vaddr_to_paddr(lc, nl.value)));
                            }
                        }
                        None => {
                            let k = entry_names.partition_point(|e| e.0 < i);
                            let n: &[u8] = entry_names.get(k).map_or(&b""[..], |e| &e.1[..]);
                            if seen.insert((nl.value, n)) {
                                work.push((Some(Cow::Owned(n.to_vec())), nl.value, vaddr_to_paddr(lc, nl.value)));
                            }
                        }
                    }
                }
                i += 1;
            }
            count
        }
        _ => {
            if ne == 0 {
                return Vec::new();
            }
            ne
        }
    };
    if ne != 0 && count.saturating_sub(work.len() as u64) >= ne {
        for (name, o) in &exp {
            if work.len() as u64 >= count {
                break;
            }
            let addr = paddr_to_vaddr(lc, *o);
            if seen.insert((addr, &name[..])) {
                work.push((Some(Cow::Owned(name.clone())), addr, *o));
            }
        }
    }
    let base = bin.slice_offset();
    work.into_iter()
        .filter_map(|(name, vaddr, off)| {
            let name = name.filter(|n| !n.is_empty())?;
            (vaddr >= 100).then(|| Sym { name, vaddr, paddr: off.wrapping_add(base) })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::macho::{DyldInfo, Header, LinkeditData};

    fn lc_with_trie(len: usize) -> LoadCommands {
        LoadCommands {
            header: Header { cputype: 0, cpusubtype: 0, filetype: 2, ncmds: 0, sizeofcmds: 0, flags: 0 },
            segments: vec![],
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
            dyld_info: Some(DyldInfo {
                export: LinkeditData { off: 0, size: len as u32 },
                ..Default::default()
            }),
            code_signature: None,
            entry_offset: None,
            build_version: None,
            raw: vec![],
        }
    }

    fn walk(hex: &str) -> Vec<(String, u64)> {
        let b: Vec<u8> = hex.split_whitespace().map(|h| u8::from_str_radix(h, 16).unwrap()).collect();
        exports(&b, &lc_with_trie(b.len())).into_iter().map(|(n, v)| (String::from_utf8(n).unwrap(), v)).collect()
    }

    #[test]
    fn trie_vectors() {
        let s = |n: &str, v| (n.to_string(), v);
        assert_eq!(
            walk("00 01 5f 00 05 00 02 61 00 0d 62 00 13 03 00 80 20 00 00 03 00 90 20 00"),
            vec![s("_a", 0x1000), s("_b", 0x1010)]
        );
        assert_eq!(
            walk("00 01 5f 00 05 03 00 f0 1f 02 61 00 10 62 00 16 03 00 80 20 00 00 03 00 90 20 00"),
            vec![s("_", 0xff0), s("_a", 0x1000), s("_", 0xff0), s("_b", 0x1010), s("_", 0xff0)]
        );
        assert_eq!(walk("00 01 5f 66 00 06 05 10 80 40 80 42 00"), vec![s("stub._f", 0x2000), s("_f", 0x2100)]);
        assert_eq!(walk("03 00 80 20 00"), vec![]);
        assert_eq!(walk("00 02 5f 61 00 0a 5f 62 00 00 03 00 80 20 00"), vec![s("_a", 0x1000)]);
    }

    #[test]
    fn uleb_edges() {
        let b = [0x80u8, 0x01, 0x00];
        let mut p = 0;
        assert_eq!(uleb(&b, 2, &mut p), Some(0x80));
        let mut p = 2;
        assert_eq!(uleb(&b, 2, &mut p), Some(0));
        assert_eq!(p, 2);
        let mut p = 3;
        assert_eq!(uleb(&b, 2, &mut p), None);
        let b = [0x80u8, 0x80, 0];
        let mut p = 0;
        assert_eq!(uleb(&b, 2, &mut p), None);
    }
}
