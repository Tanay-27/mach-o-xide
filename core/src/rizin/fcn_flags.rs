//! The flag table Rizin 0.9.0 holds after loading an arm64 Mach-O (named
//! address labels in flag spaces), and the lookups function analysis makes
//! on it: function names, import-stub recognition, analysis roots and the
//! order `aa` reaches them in.
//!
//! Written from the clean-room specification `fcn_flags.md`. The
//! LC_FUNCTION_STARTS, LC_MAIN and section formats are Apple's public ones;
//! the flag names, their order and the lookup rules reproduce observed
//! output.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use super::classes;
use super::imports::{S_SYMBOL_STUBS, language};
use super::symbols::symbols;
use crate::binary::MachOBinary;
use crate::macho::LoadCommands;

/// Flag spaces, highest lookup priority first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Space {
    Classes,
    Symbols,
    Imports,
    Sections,
    ObjcStubs,
}

/// Rizin's flag-name filter.
pub(super) fn name_filter(name: &str) -> String {
    let ws = |c: &u8| matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    let b = name.as_bytes();
    let lo = b.iter().position(|c| !ws(c)).unwrap_or(b.len());
    let hi = b.iter().rposition(|c| !ws(c)).map_or(lo, |i| i + 1);
    let b = &b[lo..hi];
    let mut out: Vec<u8> = Vec::with_capacity(b.len());
    for (i, &c) in b.iter().enumerate() {
        let after_backslash = i > 0 && b[i - 1] == b'\\';
        let keep = c.is_ascii_alphanumeric() || matches!(c, b':' | b'.' | b'_');
        let escaped = after_backslash && matches!(c, b'a' | b'b' | b'f' | b'n' | b'r' | b't' | b'v');
        out.push(if keep && !escaped { c } else { b'_' });
    }
    let s = if out.iter().any(|&c| c != b'_') {
        let first = out.iter().position(|&c| c != b'_').unwrap_or(0);
        let last = out.iter().rposition(|&c| c != b'_').map_or(0, |i| i + 1);
        &out[first..last]
    } else {
        &out[..]
    };
    // Only ASCII bytes remain.
    String::from_utf8_lossy(s).into_owned()
}

/// The base address: the first segment mapping file offset 0, for
/// executables, dylinkers and filesets only.
fn baddr(lc: &LoadCommands) -> u64 {
    if !matches!(lc.header.filetype, 2 | 7 | 12) {
        return 0;
    }
    lc.segments.iter().find(|g| g.fileoff == 0 && g.filesize != 0).map_or(0, |g| g.vmaddr)
}

/// LC_FUNCTION_STARTS as Rizin reads it (values starting in the blob's last
/// three bytes are not read).
fn function_starts(data: &[u8], lc: &LoadCommands, baddr: u64) -> Vec<u64> {
    let Some(fs) = lc.function_starts.as_ref() else { return Vec::new() };
    if (fs.size as i32) <= 0 {
        return Vec::new();
    }
    let (off, size) = (fs.off as usize, fs.size as usize);
    let Some(blob) = off.checked_add(size).and_then(|e| data.get(off..e)) else { return Vec::new() };
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut acc = 0u64;
    while pos + 3 < size && blob[pos] != 0 {
        let mut v = 0u64;
        let mut shift = 0u32;
        loop {
            let c = blob.get(pos).copied().unwrap_or(0);
            pos += 1;
            if shift < 64 {
                v |= u64::from(c & 0x7f) << shift;
            }
            shift = shift.saturating_add(7);
            if c & 0x80 == 0 {
                break;
            }
        }
        acc = acc.wrapping_add(v);
        out.push(baddr.wrapping_add(acc));
    }
    out
}

/// Whether a flag name looks like a function's.
fn is_function_flag(n: &str) -> bool {
    n.starts_with("sym.") || n.starts_with("method.") || n.starts_with("func.") || n.starts_with("fcn.0")
}

/// No name: a function-start flag, named `sym.func.<addr>` on demand.
const START: u32 = u32::MAX;

/// One live flag as the lookups see it.
#[derive(Debug, Clone, Copy)]
struct At {
    addr: u64,
    order: u32,
    space: Space,
    /// Index into `Flags::names`, or [`START`].
    name: u32,
}

/// The flag table after loading, with its lookups.
pub(super) struct Flags {
    pub entry0: Option<u64>,
    /// Analysis roots, sorted and unique.
    pub roots: Vec<u64>,
    /// Roots listed more than once, sorted and unique.
    pub repeated: Vec<u64>,
    names: Names,
    /// Every live flag, by `(addr, order)`.
    at: Vec<At>,
    /// The only space `get_at` sees, if any.
    selected: Option<Space>,
    first_symbol: HashMap<u64, String>,
    methods: HashMap<u64, String>,
    imports: Vec<u64>,
}

impl Flags {
    fn list(&self, a: u64) -> &[At] {
        let lo = self.at.partition_point(|f| f.addr < a);
        let hi = lo + self.at[lo..].partition_point(|f| f.addr == a);
        &self.at[lo..hi]
    }

    fn name_of(&self, f: &At) -> String {
        if f.name == START { format!("sym.func.{:08x}", f.addr) } else { self.names.get(f.name).to_string() }
    }

    fn is_named(&self, f: &At, n: &str) -> bool {
        if f.name == START {
            n.strip_prefix("sym.func.").is_some_and(|h| h == format!("{:08x}", f.addr))
        } else {
            self.names.get(f.name) == n
        }
    }

    fn best(&self, a: u64, gone: Option<&str>) -> Option<&At> {
        // Lists are in set order, so the first of the best space wins.
        let mut best: Option<&At> = None;
        for f in self.list(a) {
            if gone.is_some_and(|g| self.is_named(f, g)) {
                continue;
            }
            if best.is_none_or(|b| f.space < b.space) {
                best = Some(f);
            }
        }
        best
    }

    /// The flag at `a` in the highest-priority space (earliest set first).
    pub(super) fn by_spaces(&self, a: u64) -> Option<String> {
        self.best(a, None).map(|f| self.name_of(f))
    }

    /// [`by_spaces`](Self::by_spaces) ignoring flags named `gone`.
    pub(super) fn by_spaces_except(&self, a: u64, gone: &str) -> Option<String> {
        self.best(a, Some(gone)).map(|f| self.name_of(f))
    }

    /// The `by_spaces` flag is a constructor/destructor flag (`entry.*`).
    pub(super) fn is_entry_flag(&self, a: u64) -> bool {
        self.best(a, None)
            .is_some_and(|f| f.space == Space::Symbols && f.name != START && self.names.get(f.name).starts_with("entry."))
    }

    /// The flag Rizin's single-flag lookup returns at `a`.
    pub(super) fn get_at(&self, a: u64) -> Option<String> {
        self.get_at_except(a, None)
    }

    /// [`get_at`](Self::get_at) ignoring flags named `gone`.
    pub(super) fn get_at_except(&self, a: u64, gone: Option<&str>) -> Option<String> {
        let mut last = None;
        for f in self.list(a) {
            if self.selected.is_some_and(|s| s != f.space) || gone.is_some_and(|g| self.is_named(f, g)) {
                continue;
            }
            let n = self.name_of(f);
            if !is_function_flag(&n) {
                return Some(n);
            }
            last = Some(n);
        }
        last
    }

    /// The (unfiltered) method name first recorded at `a`.
    pub(super) fn method_at(&self, a: u64) -> Option<String> {
        self.methods.get(&a).cloned()
    }

    /// A flag of space symbols or imports is at `a`.
    pub(super) fn has_symbol_flag(&self, a: u64) -> bool {
        self.list(a).iter().any(|f| matches!(f.space, Space::Symbols | Space::Imports))
    }

    /// A flag named `n` is at `a`.
    pub(super) fn has_name_at(&self, a: u64, n: &str) -> bool {
        self.list(a).iter().any(|f| self.is_named(f, n))
    }

    /// The method at `a`, else the `by_spaces` flag.
    pub(super) fn function_name(&self, a: u64) -> Option<String> {
        self.method_at(a).or_else(|| self.by_spaces(a))
    }

    /// The table as `aa` alone sees it: `aaa`'s later steps neither name
    /// the ObjC selector stubs nor rename methods to their unfiltered
    /// `method.<class>.<selector>` (class methods keep `method.class.`).
    pub(super) fn aa_only(&mut self) {
        self.methods.clear();
        self.at.retain(|f| f.space != Space::ObjcStubs);
    }

    /// `sym.` + the first symbol recorded at a constructor address.
    pub(super) fn entry_symbol(&self, a: u64) -> Option<String> {
        self.first_symbol.get(&a).map(|s| format!("sym.{s}"))
    }

    /// Every address with an imports-space flag, ascending.
    pub(super) fn import_addrs(&self) -> Vec<u64> {
        self.imports.clone()
    }
}

/// The table being built.
#[derive(Default)]
struct Table {
    /// Live named flags: name → index into `recs`.
    by_name: HashMap<String, u32>,
    /// `(addr, order, space, live)`.
    recs: Vec<(u64, u32, Space, bool)>,
    starts: Vec<(u64, u32)>,
    next: u32,
}

impl Table {
    fn tick(&mut self) -> u32 {
        let o = self.next;
        self.next = self.next.saturating_add(1);
        o
    }

    /// The address of the live flag named `n`.
    fn addr_of(&self, n: &str) -> Option<u64> {
        self.by_name.get(n).map(|&i| self.recs[i as usize].0)
    }

    fn set(&mut self, name: String, addr: u64, space: Space) {
        if let Some(&i) = self.by_name.get(&name) {
            if self.recs[i as usize].0 == addr {
                return;
            }
            self.recs[i as usize].3 = false;
        }
        let order = self.tick();
        self.recs.push((addr, order, space, true));
        self.by_name.insert(name, (self.recs.len() - 1) as u32);
    }

    fn set_start(&mut self, addr: u64) {
        let order = self.tick();
        self.starts.push((addr, order));
    }

    /// The addresses with a live imports-space flag, ascending.
    fn import_addrs(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.recs.iter().filter(|r| r.3 && r.2 == Space::Imports).map(|r| r.0).collect();
        v.par_sort_unstable();
        v.dedup();
        v
    }

    /// The lookup index: live names in one buffer, every live flag sorted by
    /// `(addr, order)`, and the addresses with an imports-space flag.
    fn finish(self) -> (Names, Vec<At>, Vec<u64>) {
        let Table { by_name, recs, starts, .. } = self;
        let mut names = Names::default();
        let mut at: Vec<At> = Vec::with_capacity(by_name.len() + starts.len());
        for (name, i) in by_name {
            let (addr, order, space, live) = recs[i as usize];
            if live {
                at.push(At { addr, order, space, name: names.push(&name) });
            }
        }
        drop(recs);
        names.text.shrink_to_fit();
        at.extend(starts.into_iter().map(|(addr, order)| At { addr, order, space: Space::Symbols, name: START }));
        at.par_sort_unstable_by_key(|f| (f.addr, f.order));
        let mut imports: Vec<u64> = at.iter().filter(|f| f.space == Space::Imports).map(|f| f.addr).collect();
        imports.dedup();
        (names, at, imports)
    }
}

/// Flag names in one buffer.
#[derive(Default)]
struct Names {
    text: String,
    ends: Vec<u64>,
}

impl Names {
    fn push(&mut self, n: &str) -> u32 {
        self.text.push_str(n);
        self.ends.push(self.text.len() as u64);
        (self.ends.len() - 1) as u32
    }

    fn get(&self, i: u32) -> &str {
        let i = i as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.text[start..self.ends[i] as usize]
    }
}

/// The flag table of `bin` in Rizin's loading order, up to the classes, with what analysis needs before the
/// rest of it: the roots, the `aa` order and the import addresses (class,
/// method and selector-stub flags have names no import flag has, so they
/// change none of these).
pub(super) struct Begun {
    pub entry0: Option<u64>,
    /// Analysis roots, sorted and unique.
    pub roots: Vec<u64>,
    /// Roots listed more than once, sorted and unique.
    pub repeated: Vec<u64>,
    /// `(address, time)`: when `aa` first analyses each address, by address.
    pub order: Vec<(u64, u32)>,
    /// Every address with an imports-space flag, ascending.
    pub imports: Vec<u64>,
    t: Table,
    first_symbol: HashMap<u64, String>,
    skipped: Vec<Space>,
}

/// Sets every flag set before the classes' (which [`classes::icj`] can
/// read meanwhile); [`Begun::finish`] sets the rest.
pub(super) fn begin(bin: &MachOBinary) -> Begun {
    let data = bin.data();
    let lc = &bin.lc;
    let base = baddr(lc);
    let syms = symbols(bin);
    let lang = language(bin);
    let stub_ranges: Vec<(u64, u64)> = lc
        .sections
        .iter()
        .filter(|s| s.flags & 0xff == S_SYMBOL_STUBS)
        .map(|s| (s.addr, s.addr.saturating_add(s.size)))
        .collect();
    let imported = |a: u64| stub_ranges.iter().any(|&(lo, hi)| lo <= a && a < hi);
    let entry0 = lc.entry_offset.map(|e| e.wrapping_add(base)).filter(|&e| e != 0);
    let starts = function_starts(data, lc, base);
    let mut t = Table::default();

    // main and entry0.
    let main = syms
        .iter()
        .find(|s| {
            let n: &[u8] = &s.name;
            let contains = |x: &[u8]| n.windows(x.len()).any(|w| w == x);
            !imported(s.vaddr)
                && (n == b"__Dmain" || n == b"_main" || n == b"main" || (contains(b"4main") && !contains(b"STATIC")))
        })
        .map(|s| s.vaddr)
        .or(entry0);
    if let Some(m) = main {
        t.set("main".into(), m, Space::Symbols);
    }
    if let Some(e) = entry0 {
        t.set("entry0".into(), e, Space::Symbols);
    }

    // Constructors and destructors.
    let img = bin.image();
    let mut ctors: Vec<u64> = Vec::new();
    let (mut ninit, mut nfini) = (0u32, 0u32);
    for s in &lc.sections {
        let init = s.sectname.contains("_mod_init_func");
        if !init && !s.sectname.contains("_mod_fini_func") {
            continue;
        }
        let slots = (s.backed_len(data.len()) / 8).min(1 << 20);
        for k in 0..slots {
            let Some(p) = img.addr_at(s.addr.wrapping_add(8 * k)) else { continue };
            if p == 0 || p == u64::MAX {
                continue;
            }
            let name = if init {
                ninit += 1;
                format!("entry.init{}", ninit - 1)
            } else {
                nfini += 1;
                format!("entry.fini{}", nfini - 1)
            };
            t.set(name, p, Space::Symbols);
            ctors.push(p);
        }
    }
    let entry_addrs: HashSet<u64> = ctors.iter().copied().collect();

    // Sections.
    for (i, s) in lc.sections.iter().enumerate() {
        t.set(name_filter(&format!("section.{i}.{}.{}", s.segname, s.sectname)), s.addr, Space::Sections);
    }

    // Symbols (names demangled in parallel, set in order).
    let named: Vec<(String, Space)> = syms
        .par_iter()
        .map(|s| {
            let raw = String::from_utf8_lossy(&s.name);
            let shown = lang.demangle(&raw);
            let shown = shown.as_deref().unwrap_or(&raw);
            if imported(s.vaddr) {
                (name_filter(&format!("sym.imp.{shown}")), Space::Imports)
            } else {
                (name_filter(&format!("sym.{shown}")), Space::Symbols)
            }
        })
        .collect();
    let mut first_symbol: HashMap<u64, String> = HashMap::new();
    let mut skipped: Vec<Space> = Vec::new();
    for (s, (name, space)) in syms.iter().zip(named) {
        if entry_addrs.contains(&s.vaddr) {
            first_symbol.entry(s.vaddr).or_insert_with(|| String::from_utf8_lossy(&s.name).into_owned());
        }
        match t.addr_of(&name) {
            Some(a) if a == s.vaddr => skipped.push(space),
            Some(_) => t.set(format!("{name}_0x{:x}", s.vaddr), s.vaddr, space),
            None => t.set(name, s.vaddr, space),
        }
    }

    let sym_addrs: Vec<u64> = syms.iter().map(|s| s.vaddr).collect();
    drop(syms);

    // Function starts.
    for &a in &starts {
        if entry_addrs.contains(&a) {
            first_symbol.entry(a).or_insert_with(|| format!("func.{a:08x}"));
        }
        t.set_start(a);
    }

    // Roots, repeats and the `aa` order.
    let mut all: Vec<u64> = Vec::with_capacity(sym_addrs.len() + starts.len() + ctors.len() + 2);
    all.extend(entry0);
    all.extend(ctors.iter().copied());
    all.extend(sym_addrs.iter().copied());
    all.extend(starts.iter().copied());
    all.extend(main);
    all.par_sort_unstable();
    let mut repeated: Vec<u64> = all.windows(2).filter(|w| w[0] == w[1]).map(|w| w[0]).collect();
    repeated.dedup();
    all.dedup();
    let roots = all;
    let cap = u32::MAX - 2;
    let mut order: Vec<(u64, u32)> = sym_addrs
        .iter()
        .copied()
        .chain(starts.iter().copied())
        .enumerate()
        .map(|(i, a)| (a, u32::try_from(i + 1).unwrap_or(cap).min(cap)))
        .chain(entry0.map(|e| (e, 0)))
        .collect();
    order.par_sort_unstable();
    order.dedup_by_key(|p| p.0);
    drop(sym_addrs);
    let imports = t.import_addrs();
    Begun { entry0, roots, repeated, order, imports, t, first_symbol, skipped }
}

impl Begun {
    /// The whole flag table, given the classes of `bin`.
    pub(super) fn finish(self, bin: &MachOBinary, classes: Vec<classes::RzClass>) -> Flags {
    let Begun { entry0, roots, repeated, order: _, imports: early, mut t, first_symbol, skipped } = self;
    // Classes and methods.
    let mut methods: HashMap<u64, String> = HashMap::new();
    for c in classes {
        if c.classname.is_empty() {
            continue;
        }
        t.set(name_filter(&format!("class.{}", c.classname)), c.addr, Space::Classes);
        for m in &c.methods {
            let Some(sel) = m.name.as_deref() else { continue };
            methods.entry(m.addr).or_insert_with(|| format!("method.{}.{sel}", c.classname));
            let n = if m.class_method {
                format!("method.class.{}.{sel}", c.classname)
            } else {
                format!("method.{}.{sel}", c.classname)
            };
            t.set(name_filter(&n), m.addr, Space::Classes);
        }
    }

    // ObjC selector stubs.
    let stubs = crate::objc::objc_stubs(&bin.image());
    if !stubs.is_empty() {
        let symbol_addrs: HashSet<u64> =
            t.recs.iter().filter(|r| r.3 && r.2 == Space::Symbols).map(|r| r.0).collect();
        for (addr, _, sel) in stubs {
            if symbol_addrs.contains(&addr) {
                continue;
            }
            let mut name = name_filter(&format!("stub.objc_msgSend${sel}"));
            if t.addr_of(&name).is_some_and(|a| a != addr) {
                name = format!("{name}.{addr:x}");
            }
            t.set(name, addr, Space::ObjcStubs);
        }
    }

    let selected = match skipped.len() {
        0 => None,
        1 => Some(Space::Symbols),
        k => Some(skipped[k - 2]),
    };

    let (names, at, imports) = t.finish();
    debug_assert_eq!(imports, early);
    Flags {
        entry0,
        roots,
        repeated,
        names,
        at,
        selected,
        first_symbol,
        methods,
        imports,
    }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_examples() {
        for (i, o) in [
            ("sym._objc_msgSend$foo:bar:", "sym._objc_msgSend_foo:bar:"),
            ("sym.-[Foo bar]", "sym.__Foo_bar"),
            ("method.Foo.bar_", "method.Foo.bar"),
            ("sym.a\\nb", "sym.a__b"),
            ("sym.a\\\\n", "sym.a"),
            ("sym.a\\qb", "sym.a_qb"),
            ("___", "___"),
            ("  _x_ ", "x"),
            ("sym.static int SXColor::colorWithHexString(int, int)", "sym.static_int_SXColor::colorWithHexString_int__int"),
            ("stub.objc_msgSend$BOOL:", "stub.objc_msgSend_BOOL:"),
            ("sym.é", "sym."),
            ("", ""),
        ] {
            assert_eq!(name_filter(i), o, "{i:?}");
        }
    }

    fn table(sets: &[(&str, u64, Space)], selected: Option<Space>) -> Flags {
        let mut t = Table::default();
        for &(n, a, s) in sets {
            t.set(n.to_string(), a, s);
        }
        let (names, at, imports) = t.finish();
        Flags {
            entry0: None,
            roots: vec![],
            repeated: vec![],
            names,
            at,
            selected,
            first_symbol: HashMap::new(),
            methods: HashMap::new(),
            imports,
        }
    }

    #[test]
    fn synthetic_table() {
        let f = table(
            &[
                ("section.0.__TEXT.__text", 0x10, Space::Sections),
                ("sym.foo", 0x10, Space::Symbols),
                ("method.A.b", 0x10, Space::Classes),
                ("sym.imp.bar", 0x20, Space::Imports),
                ("method.C.d", 0x20, Space::Classes),
                ("method.A.b", 0x30, Space::Classes),
            ],
            None,
        );
        assert_eq!(f.by_spaces(0x10).as_deref(), Some("sym.foo"));
        assert_eq!(f.get_at(0x10).as_deref(), Some("section.0.__TEXT.__text"));
        assert_eq!(f.by_spaces(0x20).as_deref(), Some("method.C.d"));
        assert_eq!(f.get_at(0x20).as_deref(), Some("method.C.d"));
        assert_eq!(f.by_spaces(0x30).as_deref(), Some("method.A.b"));
        assert!(f.has_symbol_flag(0x20));
        assert!(!f.has_symbol_flag(0x30));
        assert_eq!(f.import_addrs(), vec![0x20]);
        assert_eq!(f.by_spaces_except(0x10, "sym.foo").as_deref(), Some("section.0.__TEXT.__text"));
        assert_eq!(f.get_at_except(0x10, Some("section.0.__TEXT.__text")).as_deref(), Some("sym.foo"));
        assert!(f.has_name_at(0x10, "sym.foo") && !f.has_name_at(0x10, "method.A.b"));
        let g = table(&[("section.0.__TEXT.__text", 0x10, Space::Sections), ("sym.foo", 0x10, Space::Symbols)], Some(Space::Symbols));
        assert_eq!(g.get_at(0x10).as_deref(), Some("sym.foo"));
    }

    #[test]
    fn start_decoding() {
        use crate::macho::{Header, LinkeditData};
        let blob = [0xc8u8, 0x02, 0x10, 0x04, 0x20, 0x00, 0x00, 0x00];
        let lc = |n: u32| LoadCommands {
            header: Header { cputype: 0, cpusubtype: 0, filetype: 2, ncmds: 0, sizeofcmds: 0, flags: 0 },
            segments: vec![],
            sections: vec![],
            dylibs: vec![],
            rpaths: vec![],
            encryption: vec![],
            uuid: None,
            function_starts: Some(LinkeditData { off: 0, size: n }),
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
        let b = 0x1_0000_0000;
        assert_eq!(function_starts(&blob, &lc(8), b), vec![b + 0x148, b + 0x158, b + 0x15c, b + 0x17c]);
        assert_eq!(function_starts(&blob, &lc(6), b), vec![b + 0x148, b + 0x158]);
        assert!(function_starts(&blob, &lc(0x8000_0000), b).is_empty());
    }
}
