//! [`MachOBinary`]: one analysed slice and every query the tools make of it.
//!
//! Built eagerly on open (headers, symbols, imports, ObjC, strings, functions);
//! the reference index and per-function complexity are built once on first use
//! and kept (`OnceLock`), never recomputed.

use std::collections::HashMap;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::codesign::{self, CodeSignature};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::macho::{self, LoadCommands, SliceInfo};
use crate::objc::{self, ObjcClass};
use crate::strings::{self, StringEntry};
use crate::symbols::{self, ChainedFixups, Export, Import, IndirectMap, PtrTarget, Symbol};
use crate::xrefs::{self, BasicBlock, Ref, RefIndex, RefKind};

/// Owned or memory-mapped file bytes.
pub enum Backing {
    Owned(Vec<u8>),
    Mapped(memmap2::Mmap),
}

impl Deref for Backing {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Backing::Owned(v) => v,
            Backing::Mapped(m) => m,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameSource {
    Symbol,
    Objc,
    /// `objc_msgSend$selector` stubs in __objc_stubs.
    Stub,
    None,
}

#[derive(Debug, Clone)]
pub struct Function {
    pub addr: u64,
    pub size: u32,
    pub name: Option<Box<str>>,
    pub source: NameSource,
}

#[derive(Debug, Clone)]
pub struct ImportEntry {
    pub name: Box<str>,
    pub library: String,
    pub weak: bool,
    /// Address of the call stub (`__stubs`/`__auth_stubs`) for this import.
    pub stub: Option<u64>,
    /// Address of the GOT / lazy pointer slot for this import.
    pub pointer: Option<u64>,
}

/// What an address in the image is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    Function { addr: u64, name: Option<String> },
    ImportStub(String),
    ImportPointer(String),
    ObjcStub(String),
    String { addr: u64, text: String, section: String },
    CfString { text: String },
    Selector(String),
    ClassRef(String),
    Data { section: String },
    Unknown,
}

impl Target {
    pub fn kind(&self) -> &'static str {
        match self {
            Target::Function { .. } => "function",
            Target::ImportStub(_) => "import",
            Target::ImportPointer(_) => "import-pointer",
            Target::ObjcStub(_) => "objc-stub",
            Target::String { .. } => "string",
            Target::CfString { .. } => "cfstring",
            Target::Selector(_) => "selector",
            Target::ClassRef(_) => "classref",
            Target::Data { .. } => "data",
            Target::Unknown => "unknown",
        }
    }
    pub fn label(&self) -> Option<String> {
        match self {
            Target::Function { name, addr } => Some(name.clone().unwrap_or_else(|| format!("fcn.{addr:08x}"))),
            Target::ImportStub(n) | Target::ImportPointer(n) | Target::ObjcStub(n) => Some(n.clone()),
            Target::String { text, .. } | Target::CfString { text } => Some(text.clone()),
            Target::Selector(s) | Target::ClassRef(s) => Some(s.clone()),
            Target::Data { section } => Some(section.clone()),
            Target::Unknown => None,
        }
    }
}

/// A reference plus the function its instruction belongs to.
#[derive(Debug, Clone)]
pub struct Xref {
    pub from: u64,
    pub to: u64,
    pub kind: RefKind,
    pub function: Option<u64>,
}

/// Data-section pointers that lead to strings/selectors/classes: (target, slot).
#[derive(Default)]
struct DataPtrIndex {
    /// (string address, cfstring struct address), sorted by string address.
    cfstrings: Vec<(u64, u64)>,
    /// (selector string address, selref slot), sorted.
    selrefs: Vec<(u64, u64)>,
}

pub struct MachOBinary {
    backing: Arc<Backing>,
    range: Range<usize>,
    pub slices: Vec<SliceInfo>,
    pub selected_slice: usize,
    pub lc: LoadCommands,
    pub symbols: Vec<Symbol>,
    pub exports: Vec<Export>,
    pub imports: Vec<ImportEntry>,
    fixups: Option<ChainedFixups>,
    raw_imports: Vec<Import>,
    binds: HashMap<u64, u32>,
    pub indirect: IndirectMap,
    pub functions: Vec<Function>,
    pub strings: Vec<StringEntry>,
    pub objc: Vec<ObjcClass>,
    pub code_signature: Option<CodeSignature>,
    refs: OnceLock<RefIndex>,
    complexity: OnceLock<Vec<u32>>,
    known_fns: OnceLock<std::collections::HashSet<u64>>,
    rz_strings: OnceLock<crate::rizin::StringTable>,
    rz_functions: OnceLock<crate::rizin::functions::FunctionTable>,
    rz_functions_aa: OnceLock<crate::rizin::functions::FunctionTable>,
    rz_xrefs: OnceLock<crate::rizin::axt::XrefTable>,
    data_ptrs: OnceLock<DataPtrIndex>,
}

impl MachOBinary {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: the map is read-only and private to this process. Truncating the
        // file underneath us would be a bug in the caller (the same assumption
        // every mmap-based parser makes); we never write through it.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Self::from_backing(Arc::new(Backing::Mapped(map)))
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        Self::from_backing(Arc::new(Backing::Owned(data)))
    }

    pub fn from_backing(backing: Arc<Backing>) -> Result<Self> {
        let slices = macho::slices(&backing)?;
        let chosen = macho::preferred_slice(&slices)
            .ok_or_else(|| Error::Unsupported("no 64-bit slice".into()))?
            .clone();
        let selected_slice = slices.iter().position(|s| *s == chosen).unwrap_or(0);
        let range = chosen.offset as usize..(chosen.offset + chosen.size) as usize;
        let b = &backing[range.clone()];
        let lc = macho::parse_load_commands(b)?;
        let symbols = symbols::parse_symtab(b, &lc)?;
        let fixups = symbols::parse_chained_fixups(b, &lc)?;
        let (bind_imports, bind_list) = if fixups.is_none() { symbols::parse_dyld_binds(b, &lc) } else { (Vec::new(), Vec::new()) };
        let raw_imports = match &fixups {
            Some(f) => f.imports.clone(),
            None => bind_imports,
        };
        let binds: HashMap<u64, u32> = bind_list.into_iter().map(|bd| (bd.addr, bd.import)).collect();
        let indirect = symbols::parse_indirect(b, &lc);
        let exports = symbols::parse_exports(b, &lc);
        let code_signature = codesign::parse(b, &lc);
        let strings = strings::build(b, &lc);

        let mut bin = MachOBinary {
            backing: backing.clone(),
            range,
            slices,
            selected_slice,
            lc,
            symbols,
            exports,
            imports: Vec::new(),
            fixups,
            raw_imports,
            binds,
            indirect,
            functions: Vec::new(),
            strings,
            objc: Vec::new(),
            code_signature,
            refs: OnceLock::new(),
            complexity: OnceLock::new(),
            known_fns: OnceLock::new(),
            rz_strings: OnceLock::new(),
            rz_functions: OnceLock::new(),
            rz_functions_aa: OnceLock::new(),
            rz_xrefs: OnceLock::new(),
            data_ptrs: OnceLock::new(),
        };
        bin.objc = objc::parse(&bin.image(), &bin.raw_imports);
        bin.imports = bin.build_imports();
        bin.functions = bin.build_functions()?;
        Ok(bin)
    }

    /// The selected slice's bytes.
    pub fn data(&self) -> &[u8] {
        &self.backing[self.range.clone()]
    }

    /// The whole file (all slices).
    pub fn file_data(&self) -> &[u8] {
        &self.backing
    }

    /// Offset of the selected slice within the file.
    pub fn slice_offset(&self) -> u64 {
        self.range.start as u64
    }

    /// Bytes of a section, by `SEG.sect` or bare `sect` (first match).
    pub fn section_bytes(&self, name: &str) -> Option<&[u8]> {
        let (seg, sect) = match name.split_once('.') {
            Some((g, s)) => (Some(g), s),
            None => (None, name),
        };
        let s = self.lc.section_named(seg, sect)?;
        if s.is_zerofill() || self.lc.is_encrypted_offset(s.offset.into()) {
            return None;
        }
        crate::reader::slice(self.data(), s.offset.into(), s.size)
    }

    pub fn image(&self) -> Image<'_> {
        Image {
            b: self.data(),
            lc: &self.lc,
            fixups: self.fixups.as_ref(),
            binds: &self.binds,
            base: self.lc.image_base(),
        }
    }

    pub fn uses_chained_fixups(&self) -> bool {
        self.fixups.is_some()
    }

    fn build_imports(&self) -> Vec<ImportEntry> {
        // Stub / pointer address per symbol name, from the indirect symbol table.
        let mut stub_by_name: HashMap<&str, u64> = HashMap::new();
        for &(addr, _, sym) in &self.indirect.stubs {
            if let Some(s) = self.symbols.get(sym as usize) {
                stub_by_name.entry(&s.name).or_insert(addr);
            }
        }
        let mut ptr_by_name: HashMap<&str, u64> = HashMap::new();
        for &(addr, sym) in &self.indirect.pointers {
            if let Some(s) = self.symbols.get(sym as usize) {
                ptr_by_name.entry(&s.name).or_insert(addr);
            }
        }
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        let mut push = |name: &str, ordinal: i64, weak: bool| {
            if name.is_empty() || !seen.insert(name.to_string()) {
                return;
            }
            out.push(ImportEntry {
                name: name.into(),
                library: self.lc.ordinal_name(ordinal),
                weak,
                stub: stub_by_name.get(name).copied(),
                pointer: ptr_by_name.get(name).copied(),
            });
        };
        for imp in &self.raw_imports {
            push(&imp.name, imp.library_ordinal, imp.weak);
        }
        // Undefined symbols cover lazy-only imports and images without fixup info.
        for s in self.symbols.iter().filter(|s| s.is_undefined() && s.is_external()) {
            push(&s.name, s.library_ordinal(), s.n_desc & 0x40 != 0);
        }
        out
    }

    fn build_functions(&self) -> Result<Vec<Function>> {
        let b = self.data();
        let mut starts = macho::function_starts(b, &self.lc)?;
        let code_sections: Vec<&macho::Section> = self
            .lc
            .sections
            .iter()
            .filter(|s| s.has_code() && !matches!(s.sectname.as_str(), "__stubs" | "__auth_stubs" | "__stub_helper" | "__objc_stubs"))
            .collect();
        let in_code = |a: u64| code_sections.iter().any(|s| s.contains(a));

        let mut names: HashMap<u64, (Box<str>, NameSource)> = HashMap::new();
        for s in self.symbols.iter().filter(|s| s.is_defined_in_section() && in_code(s.addr)) {
            if s.name.is_empty() || s.name.starts_with("ltmp") {
                continue;
            }
            let replace = match names.get(&s.addr) {
                None => true,
                // Prefer external names over local aliases.
                Some((_, NameSource::Symbol)) => s.is_external(),
                Some(_) => true,
            };
            if replace {
                names.insert(s.addr, (s.name.clone(), NameSource::Symbol));
            }
            starts.push(s.addr);
        }
        for e in &self.exports {
            let Some(a) = e.addr.filter(|&a| in_code(a)) else { continue };
            if !names.contains_key(&a) && !e.name.is_empty() {
                names.insert(a, (e.name.clone(), NameSource::Symbol));
            }
            starts.push(a);
        }
        for cls in &self.objc {
            for (prefix, methods) in [('-', &cls.instance_methods), ('+', &cls.class_methods)] {
                for m in methods {
                    let Some(imp) = m.imp else { continue };
                    if !in_code(imp) {
                        continue;
                    }
                    starts.push(imp);
                    names
                        .entry(imp)
                        .or_insert_with(|| (format!("{prefix}[{} {}]", cls.name, m.name).into(), NameSource::Objc));
                }
            }
        }
        starts.retain(|&a| in_code(a));
        starts.par_sort_unstable();
        starts.dedup();
        let mut out = Vec::with_capacity(starts.len());
        for (i, &a) in starts.iter().enumerate() {
            let sect_end = code_sections.iter().find(|s| s.contains(a)).map(|s| s.addr + s.size).unwrap_or(a);
            let next = starts.get(i + 1).copied().unwrap_or(u64::MAX).min(sect_end);
            let size = u32::try_from(next.saturating_sub(a)).unwrap_or(u32::MAX);
            let (name, source) = match names.remove(&a) {
                Some((n, s)) => (Some(n), s),
                None => (None, NameSource::None),
            };
            out.push(Function { addr: a, size, name, source });
        }
        for (addr, size, sel) in objc::objc_stubs(&self.image()) {
            out.push(Function { addr, size, name: Some(format!("objc_msgSend${sel}").into()), source: NameSource::Stub });
        }
        out.par_sort_unstable_by_key(|f| f.addr);
        out.dedup_by_key(|f| f.addr);
        Ok(out)
    }

    // -- functions ------------------------------------------------------------

    pub fn function_index_containing(&self, addr: u64) -> Option<usize> {
        let i = self.functions.partition_point(|f| f.addr <= addr);
        let f = self.functions.get(i.checked_sub(1)?)?;
        (addr < f.addr + u64::from(f.size)).then_some(i - 1)
    }

    pub fn function_containing(&self, addr: u64) -> Option<&Function> {
        self.function_index_containing(addr).map(|i| &self.functions[i])
    }

    pub fn function_at(&self, addr: u64) -> Option<&Function> {
        let i = self.functions.partition_point(|f| f.addr < addr);
        self.functions.get(i).filter(|f| f.addr == addr)
    }

    pub fn function_name(&self, f: &Function) -> String {
        f.name.as_deref().map(str::to_string).unwrap_or_else(|| format!("fcn.{:08x}", f.addr))
    }

    // -- references -----------------------------------------------------------

    /// The reference index, built on first call (in parallel) and kept.
    pub fn refs(&self) -> &RefIndex {
        self.refs.get_or_init(|| {
            let starts: Vec<u64> = self.functions.iter().map(|f| f.addr).collect();
            let regions = xrefs::regions(&self.lc, &starts, self.data().len());
            let index = xrefs::build(self.data(), &self.lc, &regions);
            crate::alloc::release_freed_memory();
            index
        })
    }

    pub fn refs_built(&self) -> bool {
        self.refs.get().is_some()
    }

    fn with_function(&self, r: Ref) -> Xref {
        Xref { from: r.from, to: r.to, kind: r.kind, function: self.function_containing(r.from).map(|f| f.addr) }
    }

    pub fn xrefs_to(&self, addr: u64) -> Vec<Xref> {
        self.refs().to(addr).into_iter().map(|r| self.with_function(r)).collect()
    }

    pub fn xrefs_to_range(&self, lo: u64, hi: u64) -> Vec<Xref> {
        self.refs().to_range(lo, hi).into_iter().map(|r| self.with_function(r)).collect()
    }

    pub fn xrefs_from(&self, lo: u64, hi: u64) -> Vec<Xref> {
        self.refs().from_range(lo, hi).into_iter().map(|r| self.with_function(r)).collect()
    }

    fn data_ptrs(&self) -> &DataPtrIndex {
        self.data_ptrs.get_or_init(|| {
            let img = self.image();
            let mut idx = DataPtrIndex::default();
            let file_len = self.data().len();
            for s in self.lc.sections_named("__cfstring") {
                for k in 0..(s.backed_len(file_len) / 32) {
                    let slot = s.addr + k * 32;
                    if let Some(t) = img.addr_at(slot + 16) {
                        idx.cfstrings.push((t, slot));
                    }
                }
            }
            for s in self.lc.sections_named("__objc_selrefs") {
                for k in 0..(s.backed_len(file_len) / 8) {
                    let slot = s.addr + k * 8;
                    if let Some(t) = img.addr_at(slot) {
                        idx.selrefs.push((t, slot));
                    }
                }
            }
            idx.cfstrings.sort_unstable();
            idx.selrefs.sort_unstable();
            idx
        })
    }

    /// Code references to a string, directly or through a CFString or selector
    /// reference that points at it. `to` is the address the instruction computed.
    pub fn string_xrefs(&self, s: &StringEntry) -> Vec<Xref> {
        let end = s.vaddr + u64::from(s.len.max(1));
        let mut out = self.xrefs_to_range(s.vaddr, end);
        let dp = self.data_ptrs();
        for list in [&dp.cfstrings, &dp.selrefs] {
            let lo = list.partition_point(|e| e.0 < s.vaddr);
            for &(_, slot) in list[lo..].iter().take_while(|e| e.0 < end) {
                out.extend(self.xrefs_to(slot));
            }
        }
        out.sort_unstable_by_key(|x| (x.from, x.to));
        out.dedup_by_key(|x| (x.from, x.to));
        out
    }

    /// Calls and pointer loads that reach an imported symbol (exact name).
    pub fn import_xrefs(&self, name: &str) -> Vec<Xref> {
        let mut out = Vec::new();
        for imp in self.imports.iter().filter(|i| &*i.name == name) {
            if let Some(stub) = imp.stub {
                out.extend(self.xrefs_to(stub));
            }
            if let Some(p) = imp.pointer {
                out.extend(self.xrefs_to(p));
            }
        }
        out.sort_unstable_by_key(|x| (x.from, x.to));
        out.dedup_by_key(|x| (x.from, x.to));
        out
    }

    /// Who calls (or tail-calls) the function at `addr`.
    pub fn callers(&self, addr: u64) -> Vec<Xref> {
        self.xrefs_to(addr).into_iter().filter(|x| matches!(x.kind, RefKind::Call | RefKind::TailCall)).collect()
    }

    // -- describing addresses -------------------------------------------------

    pub fn string_at(&self, addr: u64) -> Option<&StringEntry> {
        let i = self.strings.partition_point(|e| e.vaddr <= addr);
        let e = self.strings.get(i.checked_sub(1)?)?;
        (addr < e.vaddr + u64::from(e.len.max(1))).then_some(e)
    }

    pub fn string_text(&self, e: &StringEntry) -> String {
        strings::text(self.data(), e)
    }

    pub fn section_name(&self, index: u16) -> String {
        self.lc.sections.get(index as usize).map(|s| s.full_name()).unwrap_or_default()
    }

    fn symbol_name(&self, sym: u32) -> String {
        self.symbols.get(sym as usize).map(|s| s.name.to_string()).unwrap_or_default()
    }

    fn objc_stub_selector(&self, addr: u64) -> Option<String> {
        let dp = self.data_ptrs();
        let img = self.image();
        for r in self.refs().from_range(addr, addr + 32) {
            if r.kind == RefKind::Load {
                if let Ok(i) = dp.selrefs.binary_search_by_key(&r.to, |e| e.1) {
                    return img.string_at(dp.selrefs[i].0);
                }
                if let Some(sel) = img.addr_at(r.to).and_then(|p| img.string_at(p)) {
                    return Some(sel);
                }
            }
        }
        None
    }

    /// Classify an address: function, import stub/pointer, string, selector …
    pub fn describe(&self, addr: u64) -> Target {
        if let Some(f) = self.function_at(addr) {
            return Target::Function { addr, name: f.name.as_deref().map(str::to_string) };
        }
        if let Ok(i) = self.indirect.stubs.binary_search_by_key(&addr, |e| e.0) {
            return Target::ImportStub(self.symbol_name(self.indirect.stubs[i].2));
        }
        if let Ok(i) = self.indirect.pointers.binary_search_by_key(&addr, |e| e.0) {
            return Target::ImportPointer(self.symbol_name(self.indirect.pointers[i].1));
        }
        let Some(sect) = self.lc.section_at(addr) else { return Target::Unknown };
        let img = self.image();
        match sect.sectname.as_str() {
            "__objc_stubs" => {
                if let Some(sel) = self.objc_stub_selector(addr) {
                    return Target::ObjcStub(format!("objc_msgSend${sel}"));
                }
            }
            "__cfstring" => {
                let slot = addr - (addr - sect.addr) % 32;
                if let Some(t) = img.addr_at(slot + 16).and_then(|p| img.string_at(p)) {
                    return Target::CfString { text: t };
                }
            }
            "__objc_selrefs" => {
                if let Some(t) = img.addr_at(addr).and_then(|p| img.string_at(p)) {
                    return Target::Selector(t);
                }
            }
            "__objc_classrefs" | "__objc_superrefs" => match img.ptr_at(addr) {
                Some(PtrTarget::Import(i)) => {
                    if let Some(imp) = self.raw_imports.get(i as usize) {
                        let n = imp.name.strip_prefix("_OBJC_CLASS_$_").unwrap_or(&imp.name);
                        return Target::ClassRef(n.to_string());
                    }
                }
                Some(PtrTarget::Addr(a)) => {
                    let a = a & 0x00ff_ffff_ffff_ffff;
                    if let Some(c) = self.objc.iter().find(|c| c.addr == a) {
                        return Target::ClassRef(c.name.to_string());
                    }
                }
                _ => {}
            },
            _ => {}
        }
        if let Some(e) = self.string_at(addr) {
            return Target::String { addr: e.vaddr, text: self.string_text(e), section: self.section_name(e.section) };
        }
        if sect.has_code() {
            if let Some(f) = self.function_containing(addr) {
                return Target::Function { addr: f.addr, name: f.name.as_deref().map(str::to_string) };
            }
        }
        Target::Data { section: sect.full_name() }
    }

    // -- control flow ---------------------------------------------------------

    pub fn function_code(&self, f: &Function) -> Option<&[u8]> {
        let off = self.lc.vm_to_off(f.addr)?;
        if self.lc.is_encrypted_offset(off) {
            return None;
        }
        crate::reader::slice(self.data(), off, u64::from(f.size))
    }

    /// Every string in the binary as Rizin's `izz` reports it, built on first use.
    pub fn rz_strings(&self) -> &crate::rizin::StringTable {
        self.rz_strings.get_or_init(|| {
            let table = crate::rizin::StringTable::build(self, None);
            crate::alloc::release_freed_memory();
            table
        })
    }

    /// Every function as Rizin's `aaa` lists it (`aflj`), built on first use.
    pub fn rz_functions(&self) -> &crate::rizin::functions::FunctionTable {
        self.rz_functions.get_or_init(|| {
            let table = crate::rizin::functions::FunctionTable::build(self);
            crate::alloc::release_freed_memory();
            table
        })
    }

    /// Rizin's `aflj` after the commands of `profile`, built on first use
    /// (each profile once).
    pub fn rz_functions_profile(&self, profile: crate::rizin::functions::Profile) -> &crate::rizin::functions::FunctionTable {
        use crate::rizin::functions::{FunctionTable, Profile};
        match profile {
            Profile::Aaa => self.rz_functions(),
            Profile::Aa => self.rz_functions_aa.get_or_init(|| {
                let table = FunctionTable::build_profile(self, Profile::Aa);
                crate::alloc::release_freed_memory();
                table
            }),
        }
    }

    /// Every cross-reference as Rizin's `aaa` + `axtj` reports it, built on first use.
    pub fn rz_xrefs(&self) -> &crate::rizin::axt::XrefTable {
        self.rz_xrefs.get_or_init(|| {
            let table = crate::rizin::axt::XrefTable::build(self);
            crate::alloc::release_freed_memory();
            table
        })
    }

    /// Branch targets that end a block as a tail call: import stubs. (Rizin keeps
    /// tail jumps into in-image functions as CFG edges; measured, see xrefs.rs.)
    fn known_functions(&self) -> &std::collections::HashSet<u64> {
        self.known_fns.get_or_init(|| self.indirect.stubs.iter().map(|s| s.0).collect())
    }

    pub fn basic_blocks(&self, f: &Function) -> Vec<BasicBlock> {
        let known = self.known_functions();
        match self.function_code(f) {
            Some(code) => xrefs::basic_blocks(code, f.addr, f.addr + u64::from(f.size), &|t| known.contains(&t)),
            None => Vec::new(),
        }
    }

    /// Cyclomatic complexity of every function (same order as `functions`),
    /// computed once in parallel.
    pub fn complexities(&self) -> &[u32] {
        self.complexity.get_or_init(|| {
            self.functions.par_iter().map(|f| xrefs::cyclomatic(&self.basic_blocks(f))).collect()
        })
    }

    /// Everything a broad scan needs, built now (references and complexity).
    pub fn prewarm(&self) {
        let _ = self.refs();
        let _ = self.data_ptrs();
        let _ = self.complexities();
    }

    pub fn memory_estimate(&self) -> usize {
        self.functions.len() * std::mem::size_of::<Function>()
            + self.strings.len() * std::mem::size_of::<StringEntry>()
            + self.refs.get().map_or(0, RefIndex::memory_bytes)
            + self.complexity.get().map_or(0, |c| c.len() * 4)
    }
}
