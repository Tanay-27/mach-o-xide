//! PyO3 layer. Handles hold an `Arc` to the Rust index; every method builds plain
//! Python values for that one query and keeps nothing on the Python side. Long
//! native work runs with the GIL released.

use std::sync::Arc;

use machoxide_core::binary::NameSource;
use machoxide_core::macho::{self, version_string};
use machoxide_core::objc::{ClassKind, Method};
use machoxide_core::strings::{self as mstrings, Encoding, StringEntry};
use machoxide_core::{Error, Ipa, MachOBinary, Xref, disasm};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

pyo3::create_exception!(machoxide, MachOError, pyo3::exceptions::PyException);

fn err(e: Error) -> PyErr {
    match e {
        Error::NotFound(m) => pyo3::exceptions::PyKeyError::new_err(m),
        Error::Io(io) => pyo3::exceptions::PyOSError::new_err(io.to_string()),
        other => MachOError::new_err(other.to_string()),
    }
}

fn matches(text: &str, query: Option<&str>, ci: bool) -> bool {
    match query {
        None => true,
        Some(q) if ci => text.to_lowercase().contains(&q.to_lowercase()),
        Some(q) => text.contains(q),
    }
}

#[pyclass(frozen, module = "machoxide", name = "MachO")]
struct PyMachO {
    inner: Arc<MachOBinary>,
}

impl PyMachO {
    fn xref_dict<'py>(&self, py: Python<'py>, x: &Xref) -> PyResult<Bound<'py, PyDict>> {
        let b = &self.inner;
        let d = PyDict::new(py);
        d.set_item("from", x.from)?;
        d.set_item("to", x.to)?;
        d.set_item("kind", x.kind.as_str())?;
        d.set_item("function", x.function)?;
        d.set_item("function_name", x.function.and_then(|a| b.function_at(a)).map(|f| b.function_name(f)))?;
        Ok(d)
    }

    fn string_dict<'py>(&self, py: Python<'py>, s: &StringEntry) -> PyResult<Bound<'py, PyDict>> {
        let b = &self.inner;
        let d = PyDict::new(py);
        d.set_item("string", b.string_text(s))?;
        d.set_item("vaddr", s.vaddr)?;
        d.set_item("paddr", b.slice_offset() + u64::from(s.off))?;
        d.set_item("section", b.section_name(s.section))?;
        d.set_item("length", s.len)?;
        d.set_item("encoding", if s.encoding == Encoding::Utf16 { "utf16" } else { "utf8" })?;
        Ok(d)
    }

    fn function_dict<'py>(&self, py: Python<'py>, idx: usize, with_cc: bool) -> PyResult<Bound<'py, PyDict>> {
        let b = &self.inner;
        let f = &b.functions[idx];
        let d = PyDict::new(py);
        d.set_item("addr", f.addr)?;
        d.set_item("size", f.size)?;
        d.set_item("name", b.function_name(f))?;
        d.set_item("named", f.name.is_some())?;
        d.set_item(
            "source",
            match f.source {
                NameSource::Symbol => "symbol",
                NameSource::Objc => "objc",
                NameSource::Stub => "stub",
                NameSource::None => "none",
            },
        )?;
        if with_cc {
            d.set_item("cc", b.complexities()[idx])?;
        }
        Ok(d)
    }

    fn resolve_addrs(&self, target: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
        if let Ok(a) = target.extract::<u64>() {
            return Ok(vec![a]);
        }
        let name: String = target.extract()?;
        Ok(self.inner.functions.iter().filter(|f| f.name.as_deref() == Some(name.as_str())).map(|f| f.addr).collect())
    }
}

fn methods_list<'py>(py: Python<'py>, ms: &[Method]) -> PyResult<Vec<Bound<'py, PyDict>>> {
    ms.iter()
        .map(|m| {
            let d = PyDict::new(py);
            d.set_item("name", &*m.name)?;
            d.set_item("types", &*m.types)?;
            d.set_item("imp", m.imp)?;
            Ok(d)
        })
        .collect()
}

#[pymethods]
impl PyMachO {
    /// Open (memory-map) a Mach-O or fat file from disk.
    #[staticmethod]
    fn open(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let inner = py.detach(|| MachOBinary::open(path)).map_err(err)?;
        Ok(PyMachO { inner: Arc::new(inner) })
    }

    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: Vec<u8>) -> PyResult<Self> {
        let inner = py.detach(|| MachOBinary::from_bytes(data)).map_err(err)?;
        Ok(PyMachO { inner: Arc::new(inner) })
    }

    /// `machoxide.macholib_walk` over this file's bytes (the whole file, every slice).
    fn macholib_walk<'py>(
        &self,
        py: Python<'py>,
        registry: std::collections::HashMap<u32, u64>,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        walk_dict(py, machoxide_core::lcwalk::walk(self.inner.file_data(), &registry))
    }

    /// `machoxide.AsciiStrings` over this file's bytes (the whole file, every slice).
    #[pyo3(signature = (ranges, min_length))]
    fn ascii_strings(&self, py: Python<'_>, ranges: Option<Vec<(u64, u64)>>, min_length: usize) -> PyResult<PyAsciiStrings> {
        let b = self.inner.clone();
        let built = py.detach(move || {
            let data = b.file_data();
            let ranges = ranges.unwrap_or_else(|| vec![(0, data.len() as u64)]);
            machoxide_core::lcwalk::AsciiStrings::build(data, &ranges, min_length)
        });
        PyAsciiStrings::wrap(built)
    }

    /// Size of the whole file in bytes.
    #[getter]
    fn file_size(&self) -> usize {
        self.inner.file_data().len()
    }

    /// File bytes `[start, stop)`, each clamped to the file (Python slice
    /// semantics for non-negative bounds).
    fn read_range<'py>(&self, py: Python<'py>, start: usize, stop: usize) -> Bound<'py, PyBytes> {
        let data = self.inner.file_data();
        let stop = stop.min(data.len());
        PyBytes::new(py, &data[start.min(stop)..stop])
    }

    /// For each needle, whether the file holds it ignoring ASCII case (Python's
    /// `needle in data.lower()` for needles without ASCII uppercase letters).
    fn contains_ascii_ci(&self, py: Python<'_>, needles: Vec<Vec<u8>>) -> PyResult<Vec<bool>> {
        let b = self.inner.clone();
        py.detach(move || machoxide_core::lcwalk::contains_ascii_ci(b.file_data(), &needles))
            .ok_or_else(|| MachOError::new_err("could not build the needle automaton"))
    }

    /// Offsets of the first `limit` occurrences of `needle` in the file, overlaps
    /// included (Python's repeated `data.find(needle, last + 1)`).
    fn find_bytes(&self, py: Python<'_>, needle: Vec<u8>, limit: usize) -> Vec<usize> {
        let b = self.inner.clone();
        py.detach(move || machoxide_core::lcwalk::find_all(b.file_data(), &needle, limit))
    }

    /// Build the reference index, data-pointer maps and complexities now.
    fn prewarm(&self, py: Python<'_>) {
        let b = self.inner.clone();
        py.detach(move || b.prewarm());
    }

    // -- headers --------------------------------------------------------------

    #[getter]
    fn slices<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let hdrs = macho::slice_headers(self.inner.file_data()).unwrap_or_default();
        self.inner
            .slices
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let d = PyDict::new(py);
                d.set_item("arch", s.arch_name())?;
                d.set_item("cputype", s.cputype)?;
                d.set_item("cpusubtype", s.cpusubtype)?;
                d.set_item("offset", s.offset)?;
                d.set_item("size", s.size)?;
                d.set_item("selected", i == self.inner.selected_slice)?;
                if let Some((_, h)) = hdrs.get(i) {
                    d.set_item("flags", h.flags)?;
                    d.set_item("flag_names", h.flag_names())?;
                    d.set_item("pie", h.pie())?;
                    d.set_item("filetype", h.filetype)?;
                }
                Ok(d)
            })
            .collect()
    }

    #[getter]
    fn header<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let h = &self.inner.lc.header;
        let d = PyDict::new(py);
        d.set_item("arch", macho::arch_name(h.cputype, h.cpusubtype))?;
        d.set_item("cputype", h.cputype)?;
        d.set_item("cpusubtype", h.cpusubtype)?;
        d.set_item("filetype", h.filetype)?;
        d.set_item("ncmds", h.ncmds)?;
        d.set_item("flags", h.flags)?;
        d.set_item("flag_names", h.flag_names())?;
        d.set_item("pie", h.pie())?;
        Ok(d)
    }

    #[getter]
    fn encrypted(&self) -> bool {
        self.inner.lc.encrypted()
    }

    #[getter]
    fn encryption_info<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .lc
            .encryption
            .iter()
            .map(|e| {
                let d = PyDict::new(py);
                d.set_item("cryptoff", e.cryptoff)?;
                d.set_item("cryptsize", e.cryptsize)?;
                d.set_item("cryptid", e.cryptid)?;
                Ok(d)
            })
            .collect()
    }

    #[getter]
    fn dylibs<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .lc
            .dylibs
            .iter()
            .map(|l| {
                let d = PyDict::new(py);
                d.set_item("kind", l.kind.as_str())?;
                d.set_item("path", &l.path)?;
                d.set_item("current_version", version_string(l.current_version))?;
                d.set_item("compatibility_version", version_string(l.compatibility_version))?;
                Ok(d)
            })
            .collect()
    }

    #[getter]
    fn rpaths(&self) -> Vec<String> {
        self.inner.lc.rpaths.clone()
    }

    #[getter]
    fn uuid(&self) -> Option<String> {
        self.inner.lc.uuid.map(|u| u.iter().map(|b| format!("{b:02X}")).collect())
    }

    #[getter]
    fn uses_chained_fixups(&self) -> bool {
        self.inner.uses_chained_fixups()
    }

    #[getter]
    fn build_version<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(bv) = self.inner.lc.build_version else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("platform", bv.platform)?;
        d.set_item("minos", version_string(bv.minos))?;
        d.set_item("sdk", version_string(bv.sdk))?;
        Ok(Some(d))
    }

    #[getter]
    fn load_commands(&self) -> Vec<(u32, u32)> {
        self.inner.lc.raw.clone()
    }

    #[getter]
    fn sections<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .lc
            .sections
            .iter()
            .map(|s| {
                let d = PyDict::new(py);
                d.set_item("name", s.full_name())?;
                d.set_item("addr", s.addr)?;
                d.set_item("size", s.size)?;
                d.set_item("offset", s.offset)?;
                d.set_item("flags", s.flags)?;
                Ok(d)
            })
            .collect()
    }

    #[getter]
    fn segments<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .lc
            .segments
            .iter()
            .map(|s| {
                let d = PyDict::new(py);
                d.set_item("name", &s.name)?;
                d.set_item("vmaddr", s.vmaddr)?;
                d.set_item("vmsize", s.vmsize)?;
                d.set_item("fileoff", s.fileoff)?;
                d.set_item("filesize", s.filesize)?;
                d.set_item("initprot", s.initprot)?;
                d.set_item("maxprot", s.maxprot)?;
                Ok(d)
            })
            .collect()
    }

    /// Raw bytes of a section (`"__TEXT.__cstring"` or `"__cstring"`), or None.
    fn section_bytes<'py>(&self, py: Python<'py>, name: &str) -> Option<Bound<'py, PyBytes>> {
        self.inner.section_bytes(name).map(|b| PyBytes::new(py, b))
    }

    #[getter]
    fn code_signature<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(cs) = &self.inner.code_signature else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("identifier", &cs.identifier)?;
        d.set_item("team_id", &cs.team_id)?;
        d.set_item("flags", cs.flags)?;
        d.set_item("adhoc", cs.is_adhoc())?;
        d.set_item("hash_type", cs.hash_name())?;
        d.set_item("code_directory_version", cs.code_directory_version)?;
        d.set_item("has_cms_signature", cs.has_cms_signature)?;
        d.set_item("entitlements_xml", &cs.entitlements_xml)?;
        d.set_item("entitlements_der", cs.entitlements_der.as_deref().map(|b| PyBytes::new(py, b)))?;
        Ok(Some(d))
    }

    // -- symbols and imports --------------------------------------------------

    #[pyo3(signature = (query=None, case_insensitive=false, defined=None, limit=None))]
    fn symbols<'py>(
        &self,
        py: Python<'py>,
        query: Option<&str>,
        case_insensitive: bool,
        defined: Option<bool>,
        limit: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .symbols
            .iter()
            .filter(|s| defined.is_none_or(|d| d != s.is_undefined()))
            .filter(|s| matches(&s.name, query, case_insensitive))
            .take(limit.unwrap_or(usize::MAX))
            .map(|s| {
                let d = PyDict::new(py);
                d.set_item("name", &*s.name)?;
                d.set_item("addr", s.addr)?;
                d.set_item("external", s.is_external())?;
                d.set_item("undefined", s.is_undefined())?;
                Ok(d)
            })
            .collect()
    }

    #[pyo3(signature = (query=None, case_insensitive=false, limit=None))]
    fn imports<'py>(
        &self,
        py: Python<'py>,
        query: Option<&str>,
        case_insensitive: bool,
        limit: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .imports
            .iter()
            .filter(|i| matches(&i.name, query, case_insensitive) || matches(&i.library, query, case_insensitive))
            .take(limit.unwrap_or(usize::MAX))
            .map(|i| {
                let d = PyDict::new(py);
                d.set_item("name", &*i.name)?;
                d.set_item("library", &i.library)?;
                d.set_item("weak", i.weak)?;
                d.set_item("stub", i.stub)?;
                d.set_item("pointer", i.pointer)?;
                Ok(d)
            })
            .collect()
    }

    // -- Objective-C ----------------------------------------------------------

    /// ObjC classes and categories. `query` matches class names, and method
    /// names too when `match_methods` is set.
    #[pyo3(signature = (query=None, case_insensitive=false, match_methods=false, limit=None))]
    fn objc_classes<'py>(
        &self,
        py: Python<'py>,
        query: Option<&str>,
        case_insensitive: bool,
        match_methods: bool,
        limit: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .objc
            .iter()
            .filter(|c| {
                matches(&c.name, query, case_insensitive)
                    || c.mangled_name.as_deref().is_some_and(|m| matches(m, query, case_insensitive))
                    || (match_methods
                        && c.instance_methods.iter().chain(&c.class_methods).any(|m| matches(&m.name, query, case_insensitive)))
            })
            .take(limit.unwrap_or(usize::MAX))
            .map(|c| {
                let d = PyDict::new(py);
                d.set_item("name", &*c.name)?;
                d.set_item("mangled_name", c.mangled_name.as_deref())?;
                d.set_item("kind", if c.kind == ClassKind::Category { "category" } else { "class" })?;
                d.set_item("addr", c.addr)?;
                d.set_item("superclass", c.superclass.as_deref())?;
                d.set_item("is_swift", c.is_swift)?;
                d.set_item("instance_methods", methods_list(py, &c.instance_methods)?)?;
                d.set_item("class_methods", methods_list(py, &c.class_methods)?)?;
                Ok(d)
            })
            .collect()
    }

    // -- strings --------------------------------------------------------------

    /// Rizin `iij`: imports as Rizin 0.9.0 lists them (ordinal, bind, type,
    /// name — demangled when Rizin demangles it — dname, plt).
    fn rz_iij<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let b = self.inner.clone();
        let items = py.detach(move || machoxide_core::rizin::imports::iij(&b));
        let out = PyList::empty(py);
        for i in items {
            let d = PyDict::new(py);
            d.set_item("ordinal", i.ordinal)?;
            d.set_item("bind", "NONE")?;
            d.set_item("type", i.kind)?;
            d.set_item("name", i.name)?;
            if let Some(n) = i.dname {
                d.set_item("dname", n)?;
            }
            if let Some(p) = i.plt {
                d.set_item("plt", p)?;
            }
            out.append(d)?;
        }
        Ok(out)
    }

    /// Rizin `icj`: the Objective-C classes (plus, for C++ binaries, the
    /// classes Rizin derives from symbol names), with Rizin's keys and order.
    fn rz_icj<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let b = self.inner.clone();
        let classes = py.detach(move || machoxide_core::rizin::classes::icj(&b));
        let out = PyList::empty(py);
        for c in classes {
            let d = PyDict::new(py);
            d.set_item("classname", c.classname)?;
            d.set_item("addr", c.addr)?;
            if let Some(s) = c.superclass {
                d.set_item("visibility", "")?;
                d.set_item("super", s)?;
            }
            let methods = PyList::empty(py);
            for m in c.methods {
                let md = PyDict::new(py);
                if let Some(n) = m.name {
                    md.set_item("name", n)?;
                }
                if m.class_method {
                    md.set_item("flags", vec!["class"])?;
                }
                md.set_item("addr", m.addr)?;
                methods.append(md)?;
            }
            d.set_item("methods", methods)?;
            let fields = PyList::empty(py);
            for f in c.fields {
                let fd = PyDict::new(py);
                if let Some(n) = f.name {
                    fd.set_item("name", n)?;
                }
                if let Some(t) = f.ty {
                    fd.set_item("type", t)?;
                }
                fd.set_item("addr", f.addr)?;
                fields.append(fd)?;
            }
            d.set_item("fields", fields)?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// The language Rizin detects for this binary ("swift", "objc", "c++", "c", ...).
    fn rz_lang(&self) -> &'static str {
        machoxide_core::rizin::imports::language(&self.inner).name()
    }

    /// The Rizin `izzj` strings as a Rust-held table (built once, then cached).
    fn rz_strings(&self, py: Python<'_>) -> PyRzStrings {
        let b = self.inner.clone();
        py.detach(|| {
            b.rz_strings();
        });
        PyRzStrings { bin: self.inner.clone() }
    }

    /// The Rizin `aflj` functions as a Rust-held table (built once, then cached).
    fn rz_functions(&self, py: Python<'_>) -> PyRzFunctions {
        let b = self.inner.clone();
        py.detach(|| {
            b.rz_functions();
        });
        PyRzFunctions { bin: self.inner.clone() }
    }

    /// The `icj` classes as a Rust-held table of the names consumers keep
    /// (see `ClassTable`); built afresh on each call.
    fn rz_classes(&self, py: Python<'_>) -> PyRzClasses {
        let b = self.inner.clone();
        let table = py.detach(move || ClassTable::from_icj(machoxide_core::rizin::classes::icj(&b)));
        PyRzClasses { table: Arc::new(table) }
    }

    /// Rizin `aflj`: every function, as a list of dicts. `profile` picks the
    /// analysis reproduced: `"aaa"` (default) or `"aa"` (Rizin's `aa` alone,
    /// run to completion: for a quick check of the functions `aa` finds).
    #[pyo3(signature = (profile="aaa"))]
    fn rz_aflj<'py>(&self, py: Python<'py>, profile: &str) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let p = parse_profile(profile)?;
        let b = self.inner.clone();
        let fns = py.detach(move || machoxide_core::rizin::functions::aflj_profile(&b, p));
        fns.iter().map(|f| rz_function_dict(py, f)).collect()
    }

    /// Rizin `afbj @ addr`: the basic blocks of the function starting at
    /// `addr`, in address order, as Rizin's dicts (`jump`/`fail` only when
    /// the edge exists); empty when no function starts there. `profile` as
    /// in `rz_aflj`.
    #[pyo3(signature = (addr, profile="aaa"))]
    fn rz_afbj<'py>(&self, py: Python<'py>, addr: u64, profile: &str) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let p = parse_profile(profile)?;
        let b = self.inner.clone();
        let blocks = py.detach(move || machoxide_core::rizin::functions::afbj_profile(&b, p, addr));
        blocks
            .iter()
            .map(|k| {
                let d = PyDict::new(py);
                if let Some(j) = k.jump {
                    d.set_item("jump", j)?;
                }
                if let Some(f) = k.fail {
                    d.set_item("fail", f)?;
                }
                d.set_item("opaddr", k.addr)?;
                d.set_item("addr", k.addr)?;
                d.set_item("size", k.size)?;
                d.set_item("inputs", k.inputs)?;
                d.set_item("outputs", k.outputs)?;
                d.set_item("ninstr", k.ninstr)?;
                d.set_item("traced", false)?;
                Ok(d)
            })
            .collect()
    }

    /// Rizin `axtj @ addr`: references to `addr` as `{from, to, type}` dicts,
    /// sorted by `from` (real references only; see rizin::axt).
    fn rz_axtj<'py>(&self, py: Python<'py>, addr: u64) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let xs = py.detach(move || machoxide_core::rizin::axt::axtj(&b, addr));
        xs.iter()
            .map(|x| {
                let d = PyDict::new(py);
                d.set_item("from", x.from)?;
                d.set_item("to", x.to)?;
                d.set_item("type", x.kind)?;
                Ok(d)
            })
            .collect()
    }

    /// Rizin `pdfj @ addr`: the disassembly of the function holding `addr` as
    /// a dict (`name`, `size`, `addr`, `ops`), or None when no function holds
    /// it (Rizin prints nothing then). `xrefs` fills each op's `xrefs_to`,
    /// building the xref index on first use.
    #[pyo3(signature = (addr, xrefs=false))]
    fn rz_pdfj<'py>(&self, py: Python<'py>, addr: u64, xrefs: bool) -> PyResult<Option<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let Some(pdf) = py.detach(move || machoxide_core::rizin::pdf::pdfj(&b, addr, xrefs)) else {
            return Ok(None);
        };
        let ops = PyList::empty(py);
        for o in &pdf.ops {
            let d = PyDict::new(py);
            d.set_item("offset", o.offset)?;
            if o.invalid {
                d.set_item("size", 1)?;
                d.set_item("bytes", &o.bytes)?;
                d.set_item("opcode", "invalid")?;
                ops.append(d)?;
                continue;
            }
            if let Some(p) = o.ptr {
                d.set_item("ptr", p)?;
            }
            if let Some(v) = o.val {
                d.set_item("val", v)?;
            }
            d.set_item("refptr", o.refptr)?;
            d.set_item("fcn_addr", o.fcn_addr)?;
            d.set_item("fcn_last", o.fcn_last)?;
            d.set_item("size", o.size)?;
            d.set_item("opcode", &o.opcode)?;
            d.set_item("disasm", &o.opcode)?;
            d.set_item("bytes", &o.bytes)?;
            d.set_item("family", o.family)?;
            d.set_item("type", o.kind)?;
            d.set_item("reloc", false)?;
            d.set_item("type_num", o.type_num)?;
            d.set_item("type2_num", 0)?;
            if let Some(j) = o.jump {
                d.set_item("jump", j)?;
                if let Some(f) = o.fail {
                    d.set_item("fail", f)?;
                }
            }
            if !o.xrefs_to.is_empty() {
                let xs = PyList::empty(py);
                for x in &o.xrefs_to {
                    let e = PyDict::new(py);
                    e.set_item("addr", x.from)?;
                    e.set_item("type", x.kind)?;
                    xs.append(e)?;
                }
                d.set_item("xrefs_to", xs)?;
            }
            ops.append(d)?;
        }
        let out = PyDict::new(py);
        out.set_item("name", &pdf.name)?;
        out.set_item("size", pdf.size)?;
        out.set_item("addr", pdf.addr)?;
        out.set_item("ops", ops)?;
        Ok(Some(out))
    }

    /// Rizin `afij @ addr`: the functions whose blocks contain `addr`.
    fn rz_afij<'py>(&self, py: Python<'py>, addr: u64) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let fns = py.detach(move || machoxide_core::rizin::functions::afij(&b, addr));
        fns.iter().map(|f| rz_function_dict(py, f)).collect()
    }

    /// Rizin `izzj`: every string in the binary, as Rizin 0.9.0 reports it.
    /// `interval` reproduces Rizin's per-CPU interval split (verification only);
    /// leave it unset to scan the file in one pass.
    #[pyo3(signature = (interval=None))]
    fn rz_izzj<'py>(&self, py: Python<'py>, interval: Option<usize>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let found = py.detach(move || machoxide_core::rizin::izz(&b, interval));
        found
            .into_iter()
            .map(|s| {
                let d = PyDict::new(py);
                d.set_item("vaddr", s.vaddr)?;
                d.set_item("paddr", s.paddr)?;
                d.set_item("size", s.size)?;
                d.set_item("length", s.length)?;
                d.set_item("section", s.section)?;
                d.set_item("type", s.kind)?;
                d.set_item("string", s.string)?;
                Ok(d)
            })
            .collect()
    }

    #[getter]
    fn string_count(&self) -> usize {
        self.inner.strings.len()
    }

    /// Strings from string sections (__cstring, __objc_methname, __ustring, …).
    /// `section` accepts `"__TEXT.__cstring"` or `"__cstring"`.
    #[pyo3(signature = (query=None, case_insensitive=false, section=None, min_length=1, limit=None))]
    fn strings<'py>(
        &self,
        py: Python<'py>,
        query: Option<&str>,
        case_insensitive: bool,
        section: Option<&str>,
        min_length: u32,
        limit: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let q = query.map(str::to_string);
        let sec = section.map(str::to_string);
        let limit = limit.unwrap_or(usize::MAX);
        let picked: Vec<usize> = py.detach(move || {
            let ql = q.as_ref().map(|q| q.to_lowercase());
            b.strings
                .iter()
                .enumerate()
                .filter(|(_, s)| s.len >= min_length)
                .filter(|(_, s)| {
                    sec.as_deref().is_none_or(|want| {
                        let full = b.section_name(s.section);
                        full == want || full.ends_with(&format!(".{want}"))
                    })
                })
                .filter(|(_, s)| match (&q, &ql) {
                    (None, _) => true,
                    (Some(q), Some(ql)) => {
                        let t = b.string_text(s);
                        if case_insensitive { t.to_lowercase().contains(ql.as_str()) } else { t.contains(q.as_str()) }
                    }
                    _ => true,
                })
                .take(limit)
                .map(|(i, _)| i)
                .collect()
        });
        picked.into_iter().map(|i| self.string_dict(py, &self.inner.strings[i])).collect()
    }

    /// Printable ASCII runs over the whole analysed slice (`strings(1)` style).
    #[pyo3(signature = (min_length=4, query=None, limit=None))]
    fn printable_strings(&self, py: Python<'_>, min_length: usize, query: Option<&str>, limit: Option<usize>) -> Vec<String> {
        let b = self.inner.clone();
        let q = query.map(str::to_string);
        py.detach(move || {
            let data = b.data();
            mstrings::printable_runs(data, min_length)
                .into_iter()
                .map(|(o, l)| String::from_utf8_lossy(&data[o..o + l]).into_owned())
                .filter(|s| q.as_deref().is_none_or(|q| s.contains(q)))
                .take(limit.unwrap_or(usize::MAX))
                .collect()
        })
    }

    /// Strings matching `query`, each with the code references that use it
    /// (directly, or via a CFString / selector reference).
    #[pyo3(signature = (query, case_insensitive=false, section=None, limit=50, xref_limit=100))]
    fn string_xrefs<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        case_insensitive: bool,
        section: Option<&str>,
        limit: usize,
        xref_limit: usize,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let q = query.to_string();
        let sec = section.map(str::to_string);
        let found: Vec<(usize, Vec<Xref>)> = py.detach(move || {
            let ql = q.to_lowercase();
            b.strings
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    sec.as_deref().is_none_or(|want| {
                        let full = b.section_name(s.section);
                        full == want || full.ends_with(&format!(".{want}"))
                    })
                })
                .filter(|(_, s)| {
                    let t = b.string_text(s);
                    if case_insensitive { t.to_lowercase().contains(&ql) } else { t.contains(&q) }
                })
                .take(limit)
                .map(|(i, s)| (i, b.string_xrefs(s)))
                .collect()
        });
        found
            .into_iter()
            .map(|(i, xs)| {
                let d = self.string_dict(py, &self.inner.strings[i])?;
                d.set_item("xref_count", xs.len())?;
                let shown: PyResult<Vec<_>> = xs.iter().take(xref_limit).map(|x| self.xref_dict(py, x)).collect();
                d.set_item("xrefs", shown?)?;
                Ok(d)
            })
            .collect()
    }

    /// Code references to the string containing `vaddr` (directly, by an address
    /// inside it, or through a CFString / selector reference). Empty when no
    /// indexed string contains `vaddr`.
    fn string_xrefs_at<'py>(&self, py: Python<'py>, vaddr: u64) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let xs = py.detach(move || b.string_at(vaddr).map(|s| b.string_xrefs(s)).unwrap_or_default());
        xs.iter().map(|x| self.xref_dict(py, x)).collect()
    }

    // -- functions ------------------------------------------------------------

    #[getter]
    fn function_count(&self) -> usize {
        self.inner.functions.len()
    }

    /// Functions, optionally filtered by name substring and/or minimum cyclomatic
    /// complexity (`min_cc` computes complexity for every function once).
    #[allow(clippy::too_many_arguments)] // the Python keyword arguments
    #[pyo3(signature = (query=None, case_insensitive=false, named_only=false, min_cc=None, with_cc=false, limit=None))]
    fn functions<'py>(
        &self,
        py: Python<'py>,
        query: Option<&str>,
        case_insensitive: bool,
        named_only: bool,
        min_cc: Option<u32>,
        with_cc: bool,
        limit: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let q = query.map(str::to_string);
        let limit = limit.unwrap_or(usize::MAX);
        let with_cc = with_cc || min_cc.is_some();
        let picked: Vec<usize> = py.detach(move || {
            let cc = if with_cc { Some(b.complexities()) } else { None };
            let ql = q.as_ref().map(|q| q.to_lowercase());
            b.functions
                .iter()
                .enumerate()
                .filter(|(_, f)| !named_only || f.name.is_some())
                .filter(|(i, _)| match (min_cc, cc) {
                    (Some(m), Some(c)) => c[*i] >= m,
                    _ => true,
                })
                .filter(|(_, f)| match (&q, &ql) {
                    (None, _) => true,
                    (Some(q), Some(ql)) => {
                        let n = b.function_name(f);
                        if case_insensitive { n.to_lowercase().contains(ql.as_str()) } else { n.contains(q.as_str()) }
                    }
                    _ => true,
                })
                .take(limit)
                .map(|(i, _)| i)
                .collect()
        });
        picked.into_iter().map(|i| self.function_dict(py, i, with_cc)).collect()
    }

    fn function_at<'py>(&self, py: Python<'py>, addr: u64) -> PyResult<Option<Bound<'py, PyDict>>> {
        let b = &self.inner;
        let i = b.functions.partition_point(|f| f.addr < addr);
        match b.functions.get(i) {
            Some(f) if f.addr == addr => self.function_dict(py, i, false).map(Some),
            _ => Ok(None),
        }
    }

    fn function_containing<'py>(&self, py: Python<'py>, addr: u64) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.inner.function_index_containing(addr) {
            Some(i) => self.function_dict(py, i, false).map(Some),
            None => Ok(None),
        }
    }

    fn basic_blocks<'py>(&self, py: Python<'py>, addr: u64) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let Some(f) = self.inner.function_containing(addr) else { return Ok(Vec::new()) };
        self.inner
            .basic_blocks(f)
            .iter()
            .map(|bb| {
                let d = PyDict::new(py);
                d.set_item("addr", bb.start)?;
                d.set_item("size", bb.end - bb.start)?;
                d.set_item("jump", bb.jump)?;
                d.set_item("fail", bb.fail)?;
                d.set_item("ninstr", bb.ninstr)?;
                Ok(d)
            })
            .collect()
    }

    fn complexity(&self, addr: u64) -> Option<u32> {
        let f = self.inner.function_containing(addr)?;
        Some(machoxide_core::xrefs::cyclomatic(&self.inner.basic_blocks(f)))
    }

    // -- references -----------------------------------------------------------

    fn xrefs_to<'py>(&self, py: Python<'py>, addr: u64) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let xs = py.detach(move || b.xrefs_to(addr));
        xs.iter().map(|x| self.xref_dict(py, x)).collect()
    }

    /// References made by instructions in [start, end). `end` defaults to the end
    /// of the function containing `start`.
    #[pyo3(signature = (start, end=None))]
    fn xrefs_from<'py>(&self, py: Python<'py>, start: u64, end: Option<u64>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let end = end.or_else(|| self.inner.function_containing(start).map(|f| f.addr + u64::from(f.size))).unwrap_or(start.saturating_add(4));
        let b = self.inner.clone();
        let xs = py.detach(move || b.xrefs_from(start, end));
        xs.iter()
            .map(|x| {
                let d = self.xref_dict(py, x)?;
                let t = self.inner.describe(x.to);
                d.set_item("target_kind", t.kind())?;
                d.set_item("target", t.label())?;
                Ok(d)
            })
            .collect()
    }

    /// Calls and pointer loads reaching an imported symbol (exact name, e.g.
    /// `"_SecTrustEvaluateWithError"`).
    fn import_xrefs<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let n = name.to_string();
        let xs = py.detach(move || b.import_xrefs(&n));
        xs.iter().map(|x| self.xref_dict(py, x)).collect()
    }

    /// Callers of a function, by address or exact function name.
    fn callers<'py>(&self, py: Python<'py>, target: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let addrs = self.resolve_addrs(target)?;
        let b = self.inner.clone();
        let xs: Vec<Xref> = py.detach(move || addrs.iter().flat_map(|&a| b.callers(a)).collect());
        xs.iter().map(|x| self.xref_dict(py, x)).collect()
    }

    fn describe<'py>(&self, py: Python<'py>, addr: u64) -> PyResult<Bound<'py, PyDict>> {
        let t = self.inner.describe(addr);
        let d = PyDict::new(py);
        d.set_item("kind", t.kind())?;
        d.set_item("label", t.label())?;
        Ok(d)
    }

    // -- disassembly ----------------------------------------------------------

    #[pyo3(signature = (addr, count=32))]
    fn disassemble<'py>(&self, py: Python<'py>, addr: u64, count: usize) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let b = self.inner.clone();
        let insns = py.detach(move || disasm::disassemble(&b, addr, count));
        insns
            .iter()
            .map(|i| {
                let d = PyDict::new(py);
                d.set_item("addr", i.addr)?;
                d.set_item("bytes", i.bytes)?;
                d.set_item("text", &i.text)?;
                d.set_item("refs", i.refs.clone())?;
                Ok(d)
            })
            .collect()
    }

    #[pyo3(signature = (addr, count=32))]
    fn disassemble_text(&self, py: Python<'_>, addr: u64, count: usize) -> String {
        let b = self.inner.clone();
        py.detach(move || disasm::render(&disasm::disassemble(&b, addr, count)))
    }

    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = &self.inner;
        let d = PyDict::new(py);
        d.set_item("functions", b.functions.len())?;
        d.set_item("named_functions", b.functions.iter().filter(|f| f.name.is_some()).count())?;
        d.set_item("symbols", b.symbols.len())?;
        d.set_item("exports", b.exports.len())?;
        d.set_item("imports", b.imports.len())?;
        d.set_item("objc_classes", b.objc.len())?;
        d.set_item("strings", b.strings.len())?;
        d.set_item("refs_built", b.refs_built())?;
        d.set_item("index_bytes", b.memory_estimate())?;
        Ok(d)
    }
}

/// Indices `i < n`, ascending, whose `text(i)` may contain any of `needles`: a
/// superset of Python's `any(t in text.lower() for t in needles)` (or of
/// `any(t in text ...)` when `ignore_case` is false), so a caller that re-checks
/// each candidate with its own Python logic gets exactly the full-scan result.
/// Exact for ASCII texts; a non-ASCII text is always a candidate under
/// `ignore_case`, since Unicode lowercasing is left to Python. `None` when the
/// needles are not lowercase ASCII under `ignore_case` (caller scans in Python).
fn candidates_in<'a, F>(n: usize, text: F, needles: &[String], ignore_case: bool) -> Option<Vec<usize>>
where
    F: Fn(usize) -> &'a str + Sync,
{
    use rayon::prelude::*;
    if ignore_case && needles.iter().any(|t| !t.is_ascii() || t.bytes().any(|c| c.is_ascii_uppercase())) {
        return None;
    }
    if needles.is_empty() {
        return Some(Vec::new());
    }
    let ac = aho_corasick::AhoCorasick::builder()
        .ascii_case_insensitive(ignore_case)
        .build(needles)
        .ok()?;
    let keep = |&i: &usize| {
        let t = text(i);
        (ignore_case && !t.is_ascii()) || ac.is_match(t)
    };
    // Spreading a small table over the thread pool costs more than it saves
    // (a scan over every binary of an app asks once per binary).
    if n < 1 << 14 {
        return Some((0..n).filter(keep).collect());
    }
    Some((0..n).into_par_iter().filter(keep).collect())
}

/// Rizin `izzj` strings of one binary, held in Rust. A sequence: `len()`,
/// `rows(start, stop)` for a batch of row tuples, and `search(substring)`.
#[pyclass(frozen, module = "machoxide", name = "RzStrings")]
struct PyRzStrings {
    bin: Arc<MachOBinary>,
}

/// (string, vaddr, paddr, section, length, type, size)
type RzStringRow = (String, u64, u64, String, u32, &'static str, u64);

#[pymethods]
impl PyRzStrings {
    fn __len__(&self) -> usize {
        self.bin.rz_strings().len()
    }

    /// Rows `[start, stop)` as `(string, vaddr, paddr, section, length, type, size)`.
    fn rows(&self, start: usize, stop: usize) -> Vec<RzStringRow> {
        let t = self.bin.rz_strings();
        let stop = stop.min(t.len());
        (start.min(stop)..stop)
            .map(|i| {
                let s = t.get(i);
                (s.string, s.vaddr, s.paddr, s.section, s.length, s.kind, s.size)
            })
            .collect()
    }

    /// Rows at the given indices, in the given order (out-of-range ones skipped).
    fn rows_at(&self, indices: Vec<usize>) -> Vec<RzStringRow> {
        let t = self.bin.rz_strings();
        indices
            .into_iter()
            .filter(|&i| i < t.len())
            .map(|i| {
                let s = t.get(i);
                (s.string, s.vaddr, s.paddr, s.section, s.length, s.kind, s.size)
            })
            .collect()
    }

    /// Ascending indices of strings that may contain any of `needles` (see
    /// `candidates_in`); `None` when the needles need a Python-side scan.
    #[pyo3(signature = (needles, ignore_case=true))]
    fn candidates(&self, py: Python<'_>, needles: Vec<String>, ignore_case: bool) -> Option<Vec<usize>> {
        let b = self.bin.clone();
        py.detach(move || {
            let t = b.rz_strings();
            candidates_in(t.len(), |i| t.text(i), &needles, ignore_case)
        })
    }

    /// Indices of the strings that contain `needle` (case-sensitive).
    fn search(&self, py: Python<'_>, needle: &str) -> Vec<usize> {
        let b = self.bin.clone();
        let needle = needle.to_string();
        py.detach(move || b.rz_strings().search(&needle))
    }

    /// Ascending indices of the strings whose `vaddr` (else `paddr`) lies
    /// within `window` of `anchor`, as `rows` reports them; an address of 0
    /// counts as missing and never matches.
    #[pyo3(signature = (anchor, window, by_vaddr=true))]
    fn near(&self, py: Python<'_>, anchor: u64, window: u64, by_vaddr: bool) -> Vec<usize> {
        use rayon::prelude::*;
        let b = self.bin.clone();
        py.detach(move || {
            let t = b.rz_strings();
            (0..t.len())
                .into_par_iter()
                .filter(|&i| {
                    let (v, p) = t.addrs(i);
                    let a = if by_vaddr { v } else { p };
                    a != 0 && a.abs_diff(anchor) <= window
                })
                .collect()
        })
    }

    /// The section labels rows can carry (`"<index>.<segment>.<section>"`),
    /// in section order; a row's label is one of these or empty.
    fn section_labels(&self) -> Vec<String> {
        self.bin.rz_strings().section_labels().to_vec()
    }

    /// Ascending indices of the rows whose section label is one of `labels`
    /// (labels not in `section_labels()` match nothing), plus the rows with an
    /// empty label when `unlabelled`.
    #[pyo3(signature = (labels, unlabelled=false))]
    fn in_sections(&self, py: Python<'_>, labels: Vec<String>, unlabelled: bool) -> Vec<usize> {
        let b = self.bin.clone();
        py.detach(move || {
            let t = b.rz_strings();
            let wanted: Vec<usize> = t
                .section_labels()
                .iter()
                .enumerate()
                .filter(|(_, l)| labels.contains(l))
                .map(|(k, _)| k)
                .collect();
            t.in_sections(&wanted, unlabelled)
        })
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        self.bin.rz_strings().memory_bytes()
    }
}

/// Python's `str.strip()` with no arguments: trims the characters for which
/// `str.isspace()` is true (bidirectional class WS, B or S, or category Zs),
/// which is not the set Rust's `str::trim` uses (it keeps U+001C..U+001F).
fn py_strip(s: &str) -> &str {
    fn is_py_space(c: char) -> bool {
        matches!(
            c,
            '\u{9}'..='\u{d}'
                | '\u{1c}'..='\u{20}'
                | '\u{85}'
                | '\u{a0}'
                | '\u{1680}'
                | '\u{2000}'..='\u{200a}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
        )
    }
    s.trim_matches(is_py_space)
}

/// The Objective-C classes consumers keep from `icj`, flattened: each class
/// is its name followed by its method names, the way consumers normalise
/// an `icj` list (names stripped as Python
/// strips them, empty names dropped, a class whose stripped name was already
/// seen dropped whole, a method name kept once, at its first position).
struct ClassTable {
    /// Every kept name, back to back.
    text: String,
    /// `ends[i]` is the end of name `i` in `text`; name `i` starts at `ends[i - 1]` (or 0).
    ends: Vec<usize>,
    /// `first[k]` is the name index of class `k`; its methods run up to `first[k + 1]`
    /// (or the last name). Never empty when there are classes.
    first: Vec<usize>,
}

impl ClassTable {
    fn from_icj(classes: Vec<machoxide_core::rizin::classes::RzClass>) -> Self {
        use std::collections::HashSet;
        let mut t = ClassTable { text: String::new(), ends: Vec::new(), first: Vec::new() };
        let mut seen: HashSet<String> = HashSet::new();
        for c in &classes {
            let name = py_strip(&c.classname);
            if name.is_empty() || !seen.insert(name.to_string()) {
                continue;
            }
            t.first.push(t.ends.len());
            t.push(name);
            let mut kept: HashSet<&str> = HashSet::new();
            for m in &c.methods {
                let n = py_strip(m.name.as_deref().unwrap_or(""));
                if !n.is_empty() && kept.insert(n) {
                    t.push(n);
                }
            }
        }
        t.text.shrink_to_fit();
        t.ends.shrink_to_fit();
        t.first.shrink_to_fit();
        t
    }

    fn push(&mut self, s: &str) {
        self.text.push_str(s);
        self.ends.push(self.text.len());
    }

    fn name(&self, i: usize) -> &str {
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.text[start..self.ends[i]]
    }

    fn len(&self) -> usize {
        self.first.len()
    }

    /// The name indices of class `k`: its name, then its methods.
    fn names_of(&self, k: usize) -> std::ops::Range<usize> {
        self.first[k]..self.first.get(k + 1).copied().unwrap_or(self.ends.len())
    }

    fn row(&self, k: usize) -> (String, Vec<String>) {
        let r = self.names_of(k);
        (self.name(r.start).to_string(), (r.start + 1..r.end).map(|i| self.name(i).to_string()).collect())
    }
}

/// Objective-C classes of one binary as consumers keep them, held in Rust.
/// A sequence: `len()`, `rows(start, stop)` for `(classname, [method, ...])`
/// tuples, and `candidates(needles)` to pre-filter scans.
#[pyclass(frozen, module = "machoxide", name = "RzClasses")]
struct PyRzClasses {
    table: Arc<ClassTable>,
}

#[pymethods]
impl PyRzClasses {
    fn __len__(&self) -> usize {
        self.table.len()
    }

    /// Rows `[start, stop)` as `(classname, [method, ...])`.
    fn rows(&self, start: usize, stop: usize) -> Vec<(String, Vec<String>)> {
        let t = &self.table;
        let stop = stop.min(t.len());
        (start.min(stop)..stop).map(|k| t.row(k)).collect()
    }

    /// Rows at the given indices, in the given order (out-of-range ones skipped).
    fn rows_at(&self, indices: Vec<usize>) -> Vec<(String, Vec<String>)> {
        let t = &self.table;
        indices.into_iter().filter(|&k| k < t.len()).map(|k| t.row(k)).collect()
    }

    /// Ascending indices of the classes whose name or any method name may
    /// contain any of `needles` (each name tested as `candidates_in` tests a
    /// text); `None` when the needles need a Python-side scan.
    #[pyo3(signature = (needles, ignore_case=true))]
    fn candidates(&self, py: Python<'_>, needles: Vec<String>, ignore_case: bool) -> Option<Vec<usize>> {
        let t = self.table.clone();
        py.detach(move || {
            let names = candidates_in(t.ends.len(), |i| t.name(i), &needles, ignore_case)?;
            // Map each candidate name to its class: `first` is ascending, so
            // the class of name `i` is the last `k` with `first[k] <= i`.
            let mut out: Vec<usize> = names.iter().map(|&i| t.first.partition_point(|&f| f <= i) - 1).collect();
            out.dedup();
            Some(out)
        })
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        let t = &self.table;
        t.text.capacity() + (t.ends.capacity() + t.first.capacity()) * std::mem::size_of::<usize>()
    }
}

/// The analysis profile named by `rz_aflj` / `rz_afbj`'s `profile`.
fn parse_profile(name: &str) -> PyResult<machoxide_core::rizin::functions::Profile> {
    use machoxide_core::rizin::functions::Profile;
    match name {
        "aaa" => Ok(Profile::Aaa),
        "aa" => Ok(Profile::Aa),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!("unknown analysis profile {name:?} (expected \"aaa\" or \"aa\")"))),
    }
}

/// One Rizin function record as the dict `aflj` / `afij` print.
fn rz_function_dict<'py>(py: Python<'py>, f: &machoxide_core::rizin::functions::RzFunction) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("offset", f.offset)?;
    d.set_item("name", &f.name)?;
    d.set_item("size", f.size)?;
    d.set_item("realsz", f.realsz)?;
    d.set_item("noreturn", f.noreturn)?;
    d.set_item("cc", f.cc)?;
    d.set_item("loops", f.loops)?;
    d.set_item("bits", f.bits)?;
    d.set_item("type", f.type_)?;
    d.set_item("nbbs", f.nbbs)?;
    d.set_item("edges", f.edges)?;
    d.set_item("ebbs", f.ebbs)?;
    d.set_item("nargs", f.nargs)?;
    d.set_item("signature", &f.signature)?;
    d.set_item("minbound", f.minbound)?;
    d.set_item("maxbound", f.maxbound)?;
    Ok(d)
}

/// Rizin `aflj` functions of one binary, held in Rust. A sequence: `len()`,
/// `rows(start, stop)` for a batch of row tuples, and address/name lookups.
#[pyclass(frozen, module = "machoxide", name = "RzFunctions")]
struct PyRzFunctions {
    bin: Arc<MachOBinary>,
}

/// (offset, name, size, cc, nbbs, nargs)
type RzFunctionRow = (u64, String, u64, i32, u32, u32);

#[pymethods]
impl PyRzFunctions {
    fn __len__(&self) -> usize {
        self.bin.rz_functions().len()
    }

    /// Rows `[start, stop)` as `(offset, name, size, cc, nbbs, nargs)`.
    fn rows(&self, start: usize, stop: usize) -> Vec<RzFunctionRow> {
        let t = self.bin.rz_functions();
        let stop = stop.min(t.len());
        (start.min(stop)..stop)
            .map(|i| {
                let f = t.get(i);
                (f.offset, f.name, f.size, f.cc, f.nbbs, f.nargs)
            })
            .collect()
    }

    /// Rows at the given indices, in the given order (out-of-range ones skipped).
    fn rows_at(&self, indices: Vec<usize>) -> Vec<RzFunctionRow> {
        let t = self.bin.rz_functions();
        indices
            .into_iter()
            .filter(|&i| i < t.len())
            .map(|i| {
                let f = t.get(i);
                (f.offset, f.name, f.size, f.cc, f.nbbs, f.nargs)
            })
            .collect()
    }

    /// Ascending indices of functions whose name may contain any of `needles`
    /// (see `candidates_in`); `None` when the needles need a Python-side scan.
    #[pyo3(signature = (needles, ignore_case=true))]
    fn candidates(&self, py: Python<'_>, needles: Vec<String>, ignore_case: bool) -> Option<Vec<usize>> {
        let b = self.bin.clone();
        py.detach(move || {
            let t = b.rz_functions();
            candidates_in(t.len(), |i| t.name(i), &needles, ignore_case)
        })
    }

    /// Index of the function whose `[offset, offset + size)` holds `addr`.
    fn covering(&self, addr: u64) -> Option<usize> {
        self.bin.rz_functions().covering(addr)
    }

    /// Indices of the functions named exactly `name`.
    fn named(&self, name: &str) -> Vec<usize> {
        self.bin.rz_functions().named(name)
    }

    /// Indices of the functions whose lowercased name contains `lower_needle`.
    fn search_ci(&self, py: Python<'_>, lower_needle: &str) -> Vec<usize> {
        let b = self.bin.clone();
        let needle = lower_needle.to_string();
        py.detach(move || b.rz_functions().search_ci(&needle))
    }

    /// Ascending indices of the rows whose `size`, `cc` and `nbbs` (as `rows`
    /// reports them) lie within the given inclusive bounds; a bound left as
    /// `None` is open. A bound beyond a field's range selects all rows or
    /// none, as comparing against it would.
    #[pyo3(signature = (min_size=None, max_size=None, min_cc=None, max_cc=None, min_nbbs=None, max_nbbs=None))]
    #[allow(clippy::too_many_arguments)]
    fn filtered(
        &self,
        py: Python<'_>,
        min_size: Option<i128>,
        max_size: Option<i128>,
        min_cc: Option<i128>,
        max_cc: Option<i128>,
        min_nbbs: Option<i128>,
        max_nbbs: Option<i128>,
    ) -> Vec<usize> {
        use machoxide_core::rizin::functions::FunctionFilter;
        // A bound beyond its field's range: a lower bound above it (or an
        // upper bound below it) selects nothing; one at or past the other end
        // selects everything, so it is left open.
        let b = self.bin.clone();
        py.detach(move || {
            let bound = |v: Option<i128>, lower: bool, min: i128, max: i128| -> Option<Option<i128>> {
                match v {
                    None => Some(None),
                    Some(v) if lower && v > max => None,
                    Some(v) if !lower && v < min => None,
                    Some(v) if lower && v <= min => Some(None),
                    Some(v) if !lower && v >= max => Some(None),
                    Some(v) => Some(Some(v)),
                }
            };
            let (u64lo, u64hi) = (0, i128::from(u64::MAX));
            let (cclo, cchi) = (i128::from(i64::MIN), i128::from(i64::MAX));
            let (nblo, nbhi) = (0, i128::from(u32::MAX));
            let f = (|| {
                Some(FunctionFilter {
                    min_size: bound(min_size, true, u64lo, u64hi)?.map(|v| v as u64),
                    max_size: bound(max_size, false, u64lo, u64hi)?.map(|v| v as u64),
                    min_cc: bound(min_cc, true, cclo, cchi)?.map(|v| v as i64),
                    max_cc: bound(max_cc, false, cclo, cchi)?.map(|v| v as i64),
                    min_nbbs: bound(min_nbbs, true, nblo, nbhi)?.map(|v| v as u32),
                    max_nbbs: bound(max_nbbs, false, nblo, nbhi)?.map(|v| v as u32),
                })
            })();
            f.map_or_else(Vec::new, |f| b.rz_functions().filtered(&f))
        })
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        self.bin.rz_functions().memory_bytes()
    }
}

#[pyclass(frozen, module = "machoxide", name = "Ipa")]
struct PyIpa {
    inner: Arc<Ipa>,
}

#[pymethods]
impl PyIpa {
    #[new]
    fn new(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let inner = py.detach(|| Ipa::open(path)).map_err(err)?;
        Ok(PyIpa { inner: Arc::new(inner) })
    }

    #[getter]
    fn bundle_root(&self) -> String {
        self.inner.bundle_root.clone()
    }

    #[getter]
    fn alternate_roots(&self) -> Vec<String> {
        self.inner.alternate_roots.clone()
    }

    fn files(&self) -> Vec<String> {
        self.inner.files()
    }

    fn zip_name(&self, rel: &str) -> PyResult<String> {
        self.inner.zip_name(rel).map_err(err)
    }

    fn read<'py>(&self, py: Python<'py>, rel: &str) -> PyResult<Bound<'py, PyBytes>> {
        let ipa = self.inner.clone();
        let r = rel.to_string();
        let data = py.detach(move || ipa.read(&r)).map_err(err)?;
        Ok(PyBytes::new(py, &data))
    }

    fn main_executable(&self) -> PyResult<String> {
        self.inner.main_executable().map_err(err)
    }

    fn macho_targets(&self, py: Python<'_>) -> Vec<String> {
        let ipa = self.inner.clone();
        py.detach(move || ipa.macho_targets())
    }

    /// The analysed binary at a bundle-relative path (built once, then shared).
    fn binary(&self, py: Python<'_>, rel: &str) -> PyResult<PyMachO> {
        let ipa = self.inner.clone();
        let r = rel.to_string();
        let inner = py.detach(move || ipa.binary(&r)).map_err(err)?;
        Ok(PyMachO { inner })
    }

    /// Index and prewarm every Mach-O target in parallel. Never raises for a
    /// single bad binary: each result says ok/error.
    #[pyo3(signature = (targets=None))]
    fn index_all<'py>(&self, py: Python<'py>, targets: Option<Vec<String>>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let ipa = self.inner.clone();
        let results = py.detach(move || ipa.index_all(targets));
        results
            .iter()
            .map(|r| {
                let d = PyDict::new(py);
                d.set_item("relpath", &r.relpath)?;
                d.set_item("ok", r.ok)?;
                d.set_item("error", &r.error)?;
                d.set_item("elapsed_s", r.elapsed_s)?;
                Ok(d)
            })
            .collect()
    }

    fn cached_binaries(&self) -> Vec<String> {
        self.inner.cached_binaries()
    }
}

/// The load-command facts macholib reads from `data` (see
/// `machoxide_core::lcwalk`): `{"headers": [{cputype, cpusubtype, filetype,
/// flags}], "dylibs": [str], "encryption_info": [{header_index, cryptoff,
/// cryptsize, cryptid}], "cstring_ranges": [(start, stop)]}`, or `None` where
/// macholib would raise or read the file in a way this does not model; the
/// caller then runs macholib. `registry` is `{cmd: sizeof(command struct)}`
/// from macholib's `LC_REGISTRY`.
#[pyfunction]
fn macholib_walk<'py>(
    py: Python<'py>,
    data: &[u8],
    registry: std::collections::HashMap<u32, u64>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    walk_dict(py, machoxide_core::lcwalk::walk(data, &registry))
}

fn walk_dict<'py>(py: Python<'py>, walk: Option<machoxide_core::lcwalk::Walk>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(w) = walk else { return Ok(None) };
    let d = PyDict::new(py);
    let headers = w
        .headers
        .iter()
        .map(|h| {
            let e = PyDict::new(py);
            e.set_item("cputype", h.cputype)?;
            e.set_item("cpusubtype", h.cpusubtype)?;
            e.set_item("filetype", h.filetype)?;
            e.set_item("flags", h.flags)?;
            Ok(e)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let encryption = w
        .encryption
        .iter()
        .map(|c| {
            let e = PyDict::new(py);
            e.set_item("header_index", c.header_index)?;
            e.set_item("cryptoff", c.cryptoff)?;
            e.set_item("cryptsize", c.cryptsize)?;
            e.set_item("cryptid", c.cryptid)?;
            Ok(e)
        })
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("headers", headers)?;
    d.set_item("dylibs", w.dylibs)?;
    d.set_item("encryption_info", encryption)?;
    d.set_item("cstring_ranges", w.cstring_ranges)?;
    let sections = w
        .sections
        .iter()
        .map(|x| {
            (x.header_index, PyBytes::new(py, &x.segname), PyBytes::new(py, &x.sectname), x.offset, x.size)
        })
        .collect::<Vec<_>>();
    d.set_item("sections", sections)?;
    Ok(Some(d))
}

/// Distinct printable-ASCII runs of a buffer, held in Rust (see
/// `machoxide_core::lcwalk::AsciiStrings`). A sequence of `str`: `len()`,
/// `rows(start, stop)`, `rows_at(indices)`, `candidates(needles, ignore_case)`.
#[pyclass(frozen, module = "machoxide", name = "AsciiStrings")]
struct PyAsciiStrings {
    inner: Arc<machoxide_core::lcwalk::AsciiStrings>,
}

impl PyAsciiStrings {
    fn wrap(built: Option<machoxide_core::lcwalk::AsciiStrings>) -> PyResult<Self> {
        let inner = built.ok_or_else(|| MachOError::new_err("string table exceeds 4 GiB"))?;
        Ok(PyAsciiStrings { inner: Arc::new(inner) })
    }
}

#[pymethods]
impl PyAsciiStrings {
    /// Runs of at least `min_length` bytes in `data[start:stop]` for each of
    /// `ranges` in order (the whole buffer when `None`), each once.
    #[new]
    #[pyo3(signature = (data, ranges, min_length))]
    fn new(py: Python<'_>, data: &[u8], ranges: Option<Vec<(u64, u64)>>, min_length: usize) -> PyResult<Self> {
        let ranges = ranges.unwrap_or_else(|| vec![(0, data.len() as u64)]);
        // `data` borrows an immutable `bytes` object that the caller's
        // argument keeps alive for this whole call, so reading it without the
        // GIL is safe.
        let built = py.detach(|| machoxide_core::lcwalk::AsciiStrings::build(data, &ranges, min_length));
        Self::wrap(built)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Strings `[start, stop)`.
    fn rows(&self, start: usize, stop: usize) -> Vec<&str> {
        let stop = stop.min(self.inner.len());
        (start.min(stop)..stop).map(|i| self.inner.get(i)).collect()
    }

    /// Strings at the given indices, in the given order (out-of-range ones skipped).
    fn rows_at(&self, indices: Vec<usize>) -> Vec<&str> {
        indices.into_iter().filter(|&i| i < self.inner.len()).map(|i| self.inner.get(i)).collect()
    }

    /// Ascending indices of strings that may contain any of `needles` (see
    /// `candidates_in`); `None` when the needles need a Python-side scan.
    #[pyo3(signature = (needles, ignore_case=true))]
    fn candidates(&self, py: Python<'_>, needles: Vec<String>, ignore_case: bool) -> Option<Vec<usize>> {
        let t = self.inner.clone();
        py.detach(move || candidates_in(t.len(), |i| t.get(i), &needles, ignore_case))
    }

    /// Indices of the strings that contain `needle` (case-sensitive).
    fn search(&self, py: Python<'_>, needle: &str) -> Vec<usize> {
        let t = self.inner.clone();
        let needle = needle.to_string();
        py.detach(move || t.search(&needle))
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }
}

#[pyfunction]
fn looks_like_macho(data: &[u8]) -> bool {
    macho::looks_like_macho(data)
}

#[pymodule]
fn _machoxide(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMachO>()?;
    m.add_class::<PyIpa>()?;
    m.add_class::<PyRzStrings>()?;
    m.add_class::<PyRzFunctions>()?;
    m.add_class::<PyRzClasses>()?;
    m.add_class::<PyAsciiStrings>()?;
    m.add_function(wrap_pyfunction!(looks_like_macho, m)?)?;
    m.add_function(wrap_pyfunction!(macholib_walk, m)?)?;
    m.add("MachOError", m.py().get_type::<MachOError>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
