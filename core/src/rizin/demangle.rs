//! The language Rizin detects for a binary and the demangled names it shows.
//!
//! Swift names go to [`super::swift`]. Objective-C method and ivar symbols get
//! Rizin's pseudo-C++ rendering (`public int Foo::bar(int)`). C++ names are
//! demangled by the vendored `cpp_demangle`; this module adds the steps around
//! it that make the text read like Rizin's: symbol decorations removed first
//! (version tags, block suffixes, clone numbers), the special names Rizin
//! prints in its own words (`vtable for`, thunks), integer literal suffixes
//! and fixed-width builtin names. The rules come from Rizin 0.9.0's output on
//! the golden binaries, not from its source.

use std::fmt;

use cpp_demangle::{DemangleOptions, DemangleWrite, Symbol};

/// The language Rizin detects for a binary; picks the demangler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Swift,
    ObjC,
    Cxx,
    C,
    Rust,
    Go,
    DLang,
    Other,
}

/// No demangled name is allowed to grow past this many bytes.
const MAX_OUTPUT: usize = 8 * 1024 - 1;

impl Language {
    /// Rizin's name for the language (`""` for one it does not name).
    pub fn name(self) -> &'static str {
        match self {
            Language::Swift => "swift",
            Language::ObjC => "objc",
            Language::Cxx => "c++",
            Language::C => "c",
            Language::Rust => "rust",
            Language::Go => "go",
            Language::DLang => "dlang",
            Language::Other => "",
        }
    }

    /// `name` demangled with this language's demangler, or `None` when it
    /// does not demangle (or the language has no demangler).
    pub fn demangle(self, name: &str) -> Option<String> {
        if name.starts_with("__OBJC_$") {
            return None;
        }
        let n = name.strip_prefix("__OBJC_").unwrap_or(name);
        if n.is_empty() {
            return None;
        }
        match self {
            Language::Swift => super::swift::demangle(n),
            Language::ObjC => objc(n).or_else(|| cxx(n)),
            Language::Cxx => gnu_v2_accident(n).or_else(|| cxx(n)),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Objective-C

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Field,
    Public,
    Static,
}

/// Rizin's rendering of Objective-C symbols as C++-like declarations.
fn objc(n: &str) -> Option<String> {
    if let Some(c) = n.strip_prefix("_OBJC_Class_").or_else(|| n.strip_prefix("_OBJC_CLASS_$_")) {
        return Some(format!("class {c}"));
    }
    let mut s = n.to_string();

    // `___12-[Foo bar:]_block_invoke`: drop the underscores and the number.
    if s.starts_with('_') {
        let b = s.as_bytes();
        let mut i = b.iter().take_while(|&&c| c == b'_').count();
        let digits = b[i..].iter().take_while(|c| c.is_ascii_digit()).count();
        i += digits;
        if digits > 0 {
            s.drain(..i);
        }
    }

    // Block suffix: `…_block_invoke[_N]` reads ` block_invoke[_N]`.
    let mut suffix = String::new();
    if let Some(at) = s.rfind("_block_invoke") {
        s.replace_range(at..at + 1, " ");
        suffix = s[at..].to_string();
    }

    let mut kind = None;
    let mut class: Option<String> = None;
    let mut sel: Option<String> = None;
    let mut nargs = 0usize;
    let b = s.as_bytes();
    if let Some(rest) = s.strip_prefix("_OBJC_IVAR_$_") {
        kind = Some(Kind::Field);
        match rest.split_once('.') {
            Some((c, f)) => {
                class = Some(c.to_string());
                sel = Some(f.to_string());
            }
            None => class = Some(rest.to_string()),
        }
    } else if b.len() >= 2 && b[1] == b'[' && (b[0] == b'+' || b[0] == b'-') {
        kind = Some(if b[0] == b'+' { Kind::Static } else { Kind::Public });
        let rest = &s[2..];
        match rest.split_once(' ') {
            Some((c, after)) => {
                class = Some(c.to_string());
                nargs = after.bytes().filter(|&c| c == b':').count();
                let end = after.find([']', ':']).unwrap_or(after.len());
                sel = Some(after[..end].to_string());
            }
            None => class = Some(rest.to_string()),
        }
    }

    // GNU runtime: `_i_Class__sel_arg_` (instance) or `_c_Class__sel` (class).
    if b.len() >= 3 && b[0] == b'_' && b[2] == b'_' {
        let rest = &s[3..];
        let (c, after) = rest.split_once("__")?;
        class = Some(c.to_string());
        nargs = after.bytes().filter(|&c| c == b'_').count();
        sel = Some(after.split('_').next().unwrap_or("").to_string());
        match b[1] {
            b'i' => kind = Some(Kind::Public),
            b'c' => kind = Some(Kind::Static),
            _ => {}
        }
    }

    let kind = kind?;
    let class = class.as_deref().unwrap_or("(null)");
    if kind == Kind::Field {
        return Some(format!("field int {class}::{}", sel.as_deref().unwrap_or("(null)")));
    }
    let sel = sel.filter(|s| !s.is_empty())?;
    let args = vec!["int"; nargs].join(", ");
    let kw = if kind == Kind::Static { "static" } else { "public" };
    Some(format!("{kw} int {class}::{sel}({args}){suffix}"))
}

// ---------------------------------------------------------------------------
// C++

/// Rizin tries the GNU v2 scheme before Itanium; of it only
/// `<func>__<len><class>` (no arguments) matches real names, and turns
/// `_ZNSt3__16locale7classicEv` into `locale7classicEv::_ZNSt3(void)`.
fn gnu_v2_accident(n: &str) -> Option<String> {
    let mut p = n;
    while p.starts_with("__") {
        p = &p[1..];
    }
    let at = p.find("__")?;
    if at == 0 {
        return None;
    }
    let func = &p[..at];
    let after = &p[at + 2..];
    if after.contains("__") {
        return None;
    }
    let digits = after.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 || after.as_bytes()[0] == b'0' {
        return None;
    }
    let len: usize = after[..digits].parse().ok()?;
    let class = &after[digits..];
    (class.len() == len).then(|| format!("{class}::{func}(void)"))
}

/// The Itanium demangler with Rizin's pre- and post-processing.
fn cxx(n: &str) -> Option<String> {
    let mut p = n;
    while p.starts_with("__") {
        p = &p[1..];
    }
    if let Some(rest) = p.strip_prefix("__symbol_stub1_").or_else(|| p.strip_prefix("stub.")) {
        p = rest;
    }
    if let Some(at) = p.find("@@CXXABI") {
        p = &p[..at];
    } else if let Some(at) = p.find("@GLIBCXX") {
        let at = if at > 0 && p.as_bytes()[at - 1] == b'@' { at - 1 } else { at };
        p = &p[..at];
    }
    let mut block = None;
    if let Some(at) = p.rfind("_block_invoke") {
        block = Some(&p[at + 1..]);
        p = &p[..at];
    } else {
        p = strip_clone_number(p);
    }
    if !p.starts_with("_Z") {
        return None;
    }
    let mut out = itanium(p)?;
    out = literal_suffixes(&out);
    out = builtin_names(&out);
    if let Some(b) = block {
        out.push(' ');
        out.push_str(b);
    }
    (out.len() <= MAX_OUTPUT).then_some(out)
}

/// `foo_ptr` → `foo`; `foo_5_2` → `foo` (never an underscore at index 0).
fn strip_clone_number(p: &str) -> &str {
    let b = p.as_bytes();
    if b.len() > 4 && p.ends_with("_ptr") {
        return &p[..p.len() - 4];
    }
    if b.len() <= 1 || !b[b.len() - 1].is_ascii_digit() {
        return p;
    }
    let mut end = b.len();
    loop {
        let mut j = end;
        while j > 0 && b[j - 1].is_ascii_digit() {
            j -= 1;
        }
        if j < end && j >= 2 && b[j - 1] == b'_' {
            end = j - 1;
        } else {
            break;
        }
    }
    &p[..end]
}

/// A `cpp_demangle` sink that fails once the text passes [`MAX_OUTPUT`], so a
/// name whose expansion explodes stops early.
struct Capped(String);

impl DemangleWrite for Capped {
    fn write_string(&mut self, s: &str) -> fmt::Result {
        if self.0.len() + s.len() > MAX_OUTPUT {
            return Err(fmt::Error);
        }
        self.0.push_str(s);
        Ok(())
    }
}

/// Demangle a whole `_Z…` mangled name with `cpp_demangle`.
fn demangle_raw(p: &str) -> Option<String> {
    let sym = Symbol::new(p.as_bytes()).ok()?;
    let mut w = Capped(String::new());
    sym.structured_demangle(&mut w, &DemangleOptions::new()).ok()?;
    Some(w.0)
}

/// Special names Rizin words differently from `cpp_demangle`, then the rest.
fn itanium(p: &str) -> Option<String> {
    let rest = p.strip_prefix("_Z")?;
    if let Some(ty) = rest.strip_prefix("TV") {
        return Some(format!("vtable for {}", type_alone(ty)?));
    }
    if let Some(ty) = rest.strip_prefix("TT") {
        return Some(format!("VTT for {}", type_alone(ty)?));
    }
    if let Some(r) = rest.strip_prefix("Th") {
        let enc = nv_offset(r)?;
        return Some(format!("non-virtual thunk to {}", encoding_alone(enc)?));
    }
    if let Some(r) = rest.strip_prefix("Tv") {
        let enc = v_offset(r)?;
        return Some(format!("virtual thunk to {}", encoding_alone(enc)?));
    }
    if let Some(r) = rest.strip_prefix("Tc") {
        let enc = call_offset(call_offset(r)?)?;
        return Some(format!("covariant return thunk to {}", encoding_alone(enc)?));
    }
    demangle_raw(p)
}

/// A type printed on its own, by way of the `typeinfo for` special name.
fn type_alone(ty: &str) -> Option<String> {
    let s = demangle_raw(&format!("_ZTI{ty}"))?;
    s.strip_prefix("typeinfo for ").map(str::to_string)
}

fn encoding_alone(enc: &str) -> Option<String> {
    demangle_raw(&format!("_Z{enc}"))
}

/// `[n]<digits>` followed by `_`; returns the text after the `_`.
fn number_(s: &str) -> Option<&str> {
    let s = s.strip_prefix('n').unwrap_or(s);
    let d = s.bytes().take_while(u8::is_ascii_digit).count();
    if d == 0 {
        return None;
    }
    s[d..].strip_prefix('_')
}

/// `<number>_` (the part after `h`).
fn nv_offset(s: &str) -> Option<&str> {
    number_(s)
}

/// `<number>_<number>_` (the part after `v`).
fn v_offset(s: &str) -> Option<&str> {
    number_(number_(s)?)
}

/// `h<number>_` or `v<number>_<number>_`.
fn call_offset(s: &str) -> Option<&str> {
    if let Some(r) = s.strip_prefix('h') {
        nv_offset(r)
    } else if let Some(r) = s.strip_prefix('v') {
        v_offset(r)
    } else {
        None
    }
}

/// `(long)1` → `1l` and the like: libiberty prints these literals with a
/// suffix rather than a cast.
fn literal_suffixes(s: &str) -> String {
    const CASTS: [(&str, &str); 5] = [
        ("(unsigned long long)", "ull"),
        ("(unsigned long)", "ul"),
        ("(unsigned int)", "u"),
        ("(long long)", "ll"),
        ("(long)", "l"),
    ];
    if !s.contains('(') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    'outer: while i < s.len() {
        let tail = &s[i..];
        if tail.starts_with('(') {
            for (cast, suffix) in CASTS {
                if let Some(after) = tail.strip_prefix(cast) {
                    let neg = usize::from(after.starts_with('-'));
                    let digits = after[neg..].bytes().take_while(u8::is_ascii_digit).count();
                    if digits > 0 {
                        out.push_str(&after[..neg + digits]);
                        out.push_str(suffix);
                        i += cast.len() + neg + digits;
                        continue 'outer;
                    }
                }
            }
        }
        let ch = tail.chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Builtin types libiberty (as Rizin ships it) prints by fixed-width names.
fn builtin_names(s: &str) -> String {
    const NAMES: [(&str, &str); 5] = [
        ("unsigned long long", "uint64_t"),
        ("long long", "int64_t"),
        ("unsigned __int128", "uint128_t"),
        ("__int128", "int128_t"),
        ("__float128", "float128_t"),
    ];
    let mut cur = s.to_string();
    for (from, to) in NAMES {
        if !cur.contains(from) {
            continue;
        }
        let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        let b = cur.as_bytes();
        let mut out = String::with_capacity(cur.len());
        let mut last = 0;
        let mut from_pos = 0;
        while let Some(off) = cur[from_pos..].find(from) {
            let at = from_pos + off;
            let end = at + from.len();
            let ok = (at == 0 || !word(b[at - 1])) && (end == b.len() || !word(b[end]));
            if ok {
                out.push_str(&cur[last..at]);
                out.push_str(to);
                last = end;
                from_pos = end;
            } else {
                from_pos = at + 1;
            }
        }
        out.push_str(&cur[last..]);
        cur = out;
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::Language::{self, *};

    fn check(lang: Language, cases: &[(&str, Option<&str>)]) {
        for &(input, want) in cases {
            assert_eq!(lang.demangle(input).as_deref(), want, "{lang:?} {input}");
        }
    }

    #[test]
    fn names() {
        let all = [Swift, ObjC, Cxx, C, Rust, Go, DLang, Other];
        let want = ["swift", "objc", "c++", "c", "rust", "go", "dlang", ""];
        for (l, w) in all.iter().zip(want) {
            assert_eq!(l.name(), w);
        }
        for l in [C, Rust, Go, DLang, Other] {
            assert_eq!(l.demangle("_ZN3Foo3barEv"), None);
        }
    }

    #[test]
    fn objc_examples() {
        check(
            ObjC,
            &[
                ("_OBJC_CLASS_$_Foo", Some("class Foo")),
                ("_OBJC_Class_Foo", Some("class Foo")),
                ("__OBJC_CLASS_$_Foo", None),
                ("__OBJC_$_INSTANCE_METHODS_Foo", None),
                ("-[Foo bar:baz:]", Some("public int Foo::bar(int, int)")),
                ("+[Foo new]", Some("static int Foo::new()")),
                ("+[Foo bar:]", Some("static int Foo::bar(int)")),
                ("-[Foo]", None),
                ("_OBJC_IVAR_$_Foo._bar", Some("field int Foo::_bar")),
                ("_OBJC_IVAR_$_Foo", Some("field int Foo::(null)")),
                ("_i_Foo__bar_baz_", Some("public int Foo::bar(int, int)")),
                ("_c_Foo__new", Some("static int Foo::new()")),
                ("___12-[Foo bar:]_block_invoke", Some("public int Foo::bar(int) block_invoke")),
                ("___12-[Foo bar:]_block_invoke_2", Some("public int Foo::bar(int) block_invoke_2")),
                ("-[Foo bar]_block_invoke", Some("public int Foo::bar() block_invoke")),
                ("_NSConcreteGlobalBlock", None),
                ("__cxa_throw", None),
                ("___cxa_throw", None),
                ("_ZNKSt13runtime_error4whatEv", Some("std::runtime_error::what() const")),
                ("_ZNSt3__16locale7classicEv", Some("std::__1::locale::classic()")),
                ("", None),
                ("__OBJC_", None),
            ],
        );
    }

    #[test]
    fn gnu_v2_accident() {
        check(
            Cxx,
            &[
                ("_ZNSt3__16locale7classicEv", Some("locale7classicEv::_ZNSt3(void)")),
                ("__ZNSt3__16locale7classicEv", Some("locale7classicEv::_ZNSt3(void)")),
                ("foo__3Bar", Some("Bar::foo(void)")),
                ("_ZNSt3__16localeD1Ev", Some("std::__1::locale::~locale()")),
                ("foo__03Bar", None),
                ("foo__99999999999999999999999Bar", None),
            ],
        );
    }

    #[test]
    fn clone_suffixes() {
        for (i, o) in [("foo_5_2", "foo"), ("a1_2", "a1"), ("x12_3", "x12"), ("x__12", "x_"), ("_1_2", "_1"), ("abc12", "abc12"), ("foo_ptr", "foo"), ("_ptr", "_ptr")] {
            assert_eq!(super::strip_clone_number(i), o, "{i}");
        }
    }

    #[test]
    fn special_names() {
        check(
            Cxx,
            &[
                ("_ZTVN10__cxxabiv117__class_type_infoE", Some("vtable for __cxxabiv1::__class_type_info")),
                ("_ZTTN3FooE", Some("VTT for Foo")),
                ("_ZThn16_N3Foo3barEv", Some("non-virtual thunk to Foo::bar()")),
                ("_ZTv0_n24_N3Foo3barEv", Some("virtual thunk to Foo::bar()")),
                ("_ZTcv0_n24_h8_N3Foo3barEv", Some("covariant return thunk to Foo::bar()")),
                ("_ZThx16_N3Foo3barEv", None),
                ("__ZTCN1A1BE0_N1C1DE", Some("construction vtable for C::D-in-A::B")),
                (
                    "__ZGVZ29-[RLMRealmConfiguration init]E15defaultRealmURL",
                    Some("guard variable for -[RLMRealmConfiguration init]::defaultRealmURL"),
                ),
            ],
        );
    }

    #[test]
    fn literals_and_builtins() {
        check(
            Cxx,
            &[
                ("_Z1fILi5EEvv", Some("void f<5>()")),
                ("_Z1fILm5EEvv", Some("void f<5ul>()")),
                ("_Z1fILj5EEvv", Some("void f<5u>()")),
                ("_Z1fILy5EEvv", Some("void f<5ull>()")),
                ("_Z1fILx5EEvv", Some("void f<5ll>()")),
                ("_Z1fILln3EEvv", Some("void f<-3l>()")),
                (
                    "_ZNSt3__16chrono8durationIxNS_5ratioILl1ELl1000000000EEEEC1Ev",
                    Some("std::__1::chrono::duration<int64_t, std::__1::ratio<1l, 1000000000l> >::duration()"),
                ),
                ("_ZNSt3__19to_stringEy", Some("std::__1::to_string(uint64_t)")),
                ("_ZNSt3__19to_stringEx", Some("std::__1::to_string(int64_t)")),
                ("_ZN3FooC1Eo", Some("Foo::Foo(uint128_t)")),
                ("_Z1fg", Some("f(float128_t)")),
            ],
        );
        assert_eq!(super::builtin_names("xlong long"), "xlong long");
        assert_eq!(super::literal_suffixes("(long)x (long)-7"), "(long)x -7l");
    }

    #[test]
    fn libiberty_compatible() {
        let cases: &[(&str, Option<&str>)] = &[
            ("__ZN1A1BIiEC1ERNS_1CE", Some("A::B<int>::B(A::C&)")),
            ("__ZTCN1A1BE0_N1C1DE", Some("construction vtable for C::D-in-A::B")),
            (
                "__ZZ1fIiEvRT_ENKUlS1_E_clIPcEEDaS1_",
                Some("auto f<int>(int&)::{lambda(auto:1&)#1}::operator()<char*>(int&) const"),
            ),
            ("__Z1fIA10_KcERKT_v", Some("char const (&f<char const [10]>()) [10]")),
            ("__Z1fIiEPFvvEv", Some("void (*f<int>())()")),
            ("__Z1fIKiERKT_S2_", Some("int const& f<int const>(int const)")),
            ("__ZN1AcvPFvPvEEv", Some("A::operator void (*)(void*)()")),
            ("__ZN1AcvNS_1BEB3abcEv", Some("A::operator A::B[abi:abc]()")),
            ("__ZNSt3__110__function12__value_funcIFbmEEC1B7v160006IN5realm5_impl17DeepChangeCheckerEvEEOT_", None),
            (
                "__ZNSt3__14pairIiiEC1B7v160006IRiS3_EEOT_OT0_",
                Some("int& std::__1::pair<int, int>::pair[abi:v160006]<int&, int&>(int&)"),
            ),
            ("__Z1fIZ1gIiEvvEUlvE_EvOT_", Some("void f<g<int>()::{lambda()#1}>(g<int>()::{lambda()#1}&&)")),
            ("__Z1fN3std8functionIFN1A1BEvEEE", Some("f(std::function<A::B ()>)")),
            ("__Z1fDn", Some("f(decltype(nullptr))")),
            ("__Z1fIZ1gvEUlRiE_EvOT_", Some("void f<g()::{lambda(int&)#1}>(g()::{lambda(int&)#1}&&)")),
            ("__Z1fIJicEEvDpRT_", Some("void f<int, char>(int&, char&)")),
            ("__Z1fIJicEEvT_", Some("void f<int, char>(int)")),
            ("__Z1fIiJEEvT_DpT0_", Some("void f<int>(int)")),
            ("__Z1fIJEEvT_", None),
            (
                "__Z1fU8__strongU13block_pointerFvmmE",
                Some("f(void ( block_pointer __strong)(unsigned long, unsigned long))"),
            ),
            (
                "__ZN5realm10StringDataC1INSt3__111char_traitsIcEENS2_9allocatorIcEEEERKNS2_12basic_stringIcT_T0_EE",
                Some(
                    "realm::StringData::StringData<std::__1::char_traits<char>, std::__1::allocator<char> >(std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char> > const&)",
                ),
            ),
            (
                "__Z1fIN1AEEvPNS_9enable_ifIXaasr1BIT_EE5valuesr1CIS2_EE5valueEvE4typeE",
                Some("void f<A>(f::enable_if<B<A>::value&&C<A>::value, void>::type*)"),
            ),
            ("__ZN1N1fIXadL_ZNS_1gEddEEEEvv", Some("void N::f<&N::g>()")),
            ("__Z3fooi_5_2", Some("foo(int)")),
            ("__Z3fooi_ptr", Some("foo(int)")),
            ("__Z3fooi@@CXXABI_1.3", Some("foo(int)")),
            ("_ZN3Foo3barEv_block_invoke_3", Some("Foo::bar() block_invoke_3")),
        ];
        check(ObjC, cases);
        // Under C++ the GNU v2 step comes first; none of these trip it.
        check(Cxx, cases);
    }

    #[test]
    fn hostile_names_stay_small() {
        // A deterministic generator over the alphabet and prefixes in the spec.
        const ALPHA: &[u8] = b"_$sTFWMIvoVCSPfuRxgmdDcGB0123456789eEZNKLbijlmy_.@[]+- :";
        const PREFIXES: [&str; 13] =
            ["$s", "_T", "__T", "T", "_Z", "__Z", "_ZTV", "_ZTh", "-[", "_i_", "_OBJC_IVAR_$_", "___1", ""];
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for i in 0..200_000 {
            let mut s = PREFIXES[i % PREFIXES.len()].to_string();
            let len = (next() % 90) as usize;
            for _ in 0..len {
                s.push(ALPHA[(next() % ALPHA.len() as u64) as usize] as char);
            }
            for l in [Swift, ObjC, Cxx] {
                if let Some(d) = l.demangle(&s) {
                    assert!(d.len() < 8192, "{s}");
                }
            }
        }
    }
}
