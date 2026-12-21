//! Rizin's Swift demangler: a port of libdemangle's `swift.c`
//! (SPDX: MIT, 2015-2019 pancake), which is what the Rizin build in use
//! applies to the import and symbol names of a Swift binary.
//!
//! It is a heuristic and not a real Swift demangler: its output for modern
//! mangling is often odd (`Foundation.URLRequest` for a type metadata accessor,
//! say), but it is what Rizin reports, so it is reproduced step for step,
//! including the C code's pointer walks. The C reads past the end of the name
//! in a few places; here every read past the end sees a NUL, which is what the
//! C sees in all cases that do not crash it.

/// The name as the C code sees it: bytes, then NULs for ever.
struct Buf<'a>(&'a [u8]);

impl Buf<'_> {
    fn at(&self, i: i64) -> u8 {
        if i < 0 {
            return 0;
        }
        self.0.get(i as usize).copied().unwrap_or(0)
    }

    fn strlen(&self, i: i64) -> i64 {
        let mut n = i.max(0);
        while self.at(n) != 0 {
            n += 1;
        }
        n - i.max(0)
    }

    fn starts_with(&self, i: i64, s: &[u8]) -> bool {
        s.iter().enumerate().all(|(k, &c)| self.at(i + k as i64) == c)
    }

    /// `getstring(s, len)` as it ends up in `out`: the C copies `len` bytes
    /// and appends with `strcat`, which stops at the name's terminator.
    fn getstring(&self, i: i64, len: i64) -> Vec<u8> {
        if len < 1 {
            return Vec::new();
        }
        let n = len.min(self.strlen(i));
        (0..n).map(|k| self.at(i + k)).collect()
    }

    /// `strstr(q, needle)`.
    fn strstr(&self, i: i64, needle: &[u8]) -> Option<i64> {
        let end = i + self.strlen(i);
        (i..end).find(|&k| self.starts_with(k, needle))
    }
}

fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}

/// C `atoi` (glibc: `(int) strtol(s, NULL, 10)`, saturating at the `long`
/// range, then truncated to `int`).
fn atoi(b: &Buf, mut i: i64) -> i32 {
    while matches!(b.at(i), b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let neg = match b.at(i) {
        b'-' => {
            i += 1;
            true
        }
        b'+' => {
            i += 1;
            false
        }
        _ => false,
    };
    let mut v: i64 = 0;
    let mut saturated = false;
    while is_digit(b.at(i)) {
        let d = i64::from(b.at(i) - b'0');
        match v.checked_mul(10).and_then(|x| x.checked_add(d)) {
            Some(x) => v = x,
            None => saturated = true,
        }
        i += 1;
    }
    let v = if saturated {
        if neg { i64::MIN } else { i64::MAX }
    } else if neg {
        -v
    } else {
        v
    };
    v as i32
}

/// `getnum`: sets `num` (only when the string is not at its end) and skips
/// the digits.
fn getnum(b: &Buf, mut n: i64, num: Option<&mut i32>) -> i64 {
    if let Some(num) = num {
        if b.at(n) != 0 {
            *num = atoi(b, n);
        }
    }
    while b.at(n) != 0 && is_digit(b.at(n)) {
        n += 1;
    }
    n
}

fn numpos(b: &Buf, mut n: i64) -> i64 {
    while b.at(n) != 0 && !is_digit(b.at(n)) {
        n += 1;
    }
    n
}

type Table = &'static [(&'static str, &'static str)];

const TYPES: Table = &[
    ("Sb", "Bool"),
    ("SS", "String"),
    ("FS", "String"),
    ("GV", "mutableAddressor"),
    ("Ss", "generic"),
    ("S_", "Generic"),
    ("TF", "GenericSpec"),
    ("Ts", "String"),
    ("Sa", "Array"),
    ("Si", "Swift.Int"),
    ("Sf", "Float"),
    ("Sb", "Bool"),
    ("Su", "UInt"),
    ("SQ", "ImplicitlyUnwrappedOptional"),
    ("Sc", "UnicodeScalar"),
    ("Sd", "Double"),
    ("SS", "String"),
    ("Bi1", "Builtin.Int1"),
    ("Bp", "Builtin.RawPointer"),
    ("Bw", "Builtin.Word"),
];

const METAS: Table = &[
    ("FC", "ClassFunc"),
    ("S0_FT", "?"),
    ("RxC", ".."),
    ("S0", "self"),
    ("U__FQ_T_", "<A>(A)"),
    ("ToFC", "@objc class func"),
    ("ToF", "@objc func"),
];

const FLAGS: Table = &[
    ("s", "setter"),
    ("g", "getter"),
    ("m", "method"),
    ("d", "destructor"),
    ("D", "deallocator"),
    ("c", "constructor"),
    ("C", "allocator"),
];

/// `resolve`: on a match sets `attr` and returns the position after the code.
fn resolve(t: Table, b: &Buf, at: Option<i64>, attr: Option<&mut Option<&'static str>>) -> Option<i64> {
    let at = at?;
    if b.at(at) == 0 {
        return None;
    }
    for (code, name) in t {
        if b.starts_with(at, code.as_bytes()) {
            if let Some(a) = attr {
                *a = Some(name);
            }
            return Some(at + code.len() as i64);
        }
    }
    None
}

const OUT_SIZE: usize = 1024;

/// `STRCAT_BOUNDS(x)`: true when the C would `break`.
fn over(out: &[u8], x: i64) -> bool {
    // `(x) + 2 + strlen(out)` is computed in size_t: a negative x wraps.
    let x = x as u64;
    x.wrapping_add(2).wrapping_add(out.len() as u64) > OUT_SIZE as u64
}

/// `libdemangle_handler_swift`.
pub fn demangle(sym: &str) -> Option<String> {
    let bytes = sym.as_bytes();
    // The C works on a NUL-terminated string: an embedded NUL ends it.
    let bytes = &bytes[..bytes.iter().position(|&c| c == 0).unwrap_or(bytes.len())];
    let b = Buf(bytes);
    let mut s: i64 = 0;
    if b.starts_with(s, b"imp.") {
        s += 4;
    }
    if b.starts_with(s, b"reloc.") {
        s += 6;
    }
    if b.at(s) != b'T' && !b.starts_with(s, b"_T") && !b.starts_with(s, b"__T") && !b.starts_with(s, b"$s") {
        return None;
    }
    if b.starts_with(s, b"__") {
        s += 2;
    }
    let rest = &bytes[s as usize..];
    if rest.contains(&b'\'') || rest.contains(&b' ') {
        return None;
    }

    let mut out: Vec<u8> = Vec::new();
    let mut len: i32 = 0;
    let mut is_generic = false;
    let mut is_first = true;
    let mut retmode = false;
    let mut attr: Option<&'static str> = None;
    let mut attr2: Option<&'static str> = None;
    let mut p: Option<i64> = Some(s);
    let q_start = s;
    let q_end = s + b.strlen(s);

    let mut tail: Option<&'static str> = None;
    {
        let p0 = p.unwrap();
        if b.at(p0) != 0 {
            match b.at(p0 + 1) {
                b'W' => {
                    if b.at(p0 + 2) == b'a' {
                        tail = Some("..protocol");
                    }
                }
                b'F' => {
                    if b.at(p0 + 2) == b'e' {
                        tail = Some("..extension");
                        p = Some(p0 + 2);
                    }
                }
                b'M' => {
                    tail = Some(match b.at(p0 + 2) {
                        b'a' => "..accessor.metadata",
                        b'e' => "..override",
                        b'm' => "..metaclass",
                        b'L' => "..lazy.metadata",
                        _ => "..metadata",
                    });
                }
                b'I' => return None,
                _ => {}
            }
        }
    }
    let mut pp = p.unwrap();
    if tail.is_some() {
        if b.at(pp) != 0 {
            pp += 1;
        }
    } else if b.at(pp) != 0 && b.at(pp + 1) != 0 {
        pp += 2;
    }

    let mut q: Option<i64> = Some(getnum(&b, pp, None));
    let c = b.at(pp);
    if is_digit(c) || matches!(c, b'v' | b'I' | b'o' | b'T' | b'V' | b'M' | b'C' | b'F' | b'W') {
        if b.starts_with(pp + 1, b"SS") {
            out.extend_from_slice(b"Swift.String.init (");
            pp += 3;
        }
        if b.starts_with(pp, b"vdv") {
            tail = Some("..field");
            pp += 3;
        }
        if b.starts_with(pp, b"oFC") {
            tail = Some("..init.witnesstable");
            pp += 4;
        }
        getnum(&b, q.unwrap(), Some(&mut len));
        let mut qq = numpos(&b, pp);
        let mut i = 0;
        len = 1;
        while len != 0 && qq < q_end {
            if b.at(qq) == b'P' {
                qq += 1;
            }
            qq = getnum(&b, qq, Some(&mut len));
            if len == 0 {
                break;
            }
            let ee = len == 2 && b.getstring(qq, 2) == b"ee";
            if ee {
                out.extend_from_slice(b"Swift");
            } else {
                if i != 0 && !out.is_empty() {
                    out.push(b'.');
                }
                if over(&out, i64::from(len)) {
                    break;
                }
                len = (i64::from(len)).min(b.strlen(qq)) as i32;
                out.extend(b.getstring(qq, i64::from(len)));
            }
            qq += i64::from(len);
            i += 1;
        }
        if qq > q_end {
            return None;
        }
        q = Some(qq);
        p = resolve(FLAGS, &b, q, Some(&mut attr));
        if p.is_none() && matches!(b.at(qq), b'U' | b'R') {
            p = resolve(METAS, &b, q, Some(&mut attr));
            if attr.is_some() && b.at(qq) == b'R' {
                attr = None;
                q = Some(qq + 3);
            }
        }
        if attr.is_some() {
            accessor(&b, &mut out, q.unwrap(), &mut attr, &mut attr2);
        } else {
            params(
                &b,
                &mut out,
                q,
                p,
                q_start,
                q_end,
                &mut attr,
                &mut len,
                &mut is_generic,
                &mut is_first,
                &mut retmode,
            );
        }
    }
    if out.is_empty() {
        return None;
    }
    if let Some(t) = tail {
        out.extend_from_slice(t.as_bytes());
    }
    let s = String::from_utf8_lossy(&out).into_owned();
    Some(s.replace(")(", "__"))
}

/// The `/* parse accessors */` branch.
fn accessor(b: &Buf, out: &mut Vec<u8>, q0: i64, attr: &mut Option<&'static str>, attr2: &mut Option<&'static str>) {
    let mut len: i32 = 0;
    resolve(TYPES, b, Some(q0), Some(attr));
    let q = getnum(b, q0 + 1, Some(&mut len));
    let ql = b.strlen(q);
    // `len < strlen(q)` compares as size_t.
    if len >= 0 && i64::from(len) < ql {
        resolve(TYPES, b, Some(q + i64::from(len)), Some(attr2));
    } else {
        resolve(TYPES, b, Some(q), Some(attr2));
    }
    let name = b.getstring(q, i64::from(len));
    #[allow(clippy::never_loop)]
    loop {
        if !name.is_empty() {
            out.push(b'.');
            if over(out, name.len() as i64) {
                break;
            }
            out.extend_from_slice(&name);
        }
        if let Some(a) = attr.filter(|a| !a.is_empty()) {
            out.push(b'.');
            if over(out, a.len() as i64) {
                break;
            }
            out.extend_from_slice(a.as_bytes());
        }
        if let Some(a) = attr2.filter(|a| !a.is_empty()) {
            out.extend_from_slice(b"__");
            if over(out, a.len() as i64) {
                break;
            }
            out.extend_from_slice(a.as_bytes());
        }
        break;
    }
    if b.at(q) == b'_' {
        out.extend_from_slice(b" -> ()");
    }
}

/// `strcat(out, " -> "); STRCAT_BOUNDS(strlen(attr)); strcat(out, attr);`
/// Returns true when the bound made the C `break` out of the loop.
fn arrow(out: &mut Vec<u8>, attr: Option<&'static str>) -> bool {
    if let Some(a) = attr {
        out.extend_from_slice(b" -> ");
        if over(out, a.len() as i64) {
            return true;
        }
        out.extend_from_slice(a.as_bytes());
    }
    false
}

/// The `/* parse function parameters here */` loop.
#[allow(clippy::too_many_arguments)]
fn params(
    b: &Buf,
    out: &mut Vec<u8>,
    mut q: Option<i64>,
    mut p: Option<i64>,
    q_start: i64,
    q_end: i64,
    attr: &mut Option<&'static str>,
    len: &mut i32,
    is_generic: &mut bool,
    is_first: &mut bool,
    retmode: &mut bool,
) {
    // `q` is never NULL inside this loop in the C; it is an Option only
    // because `resolve` results flow into it.
    // Hostile names can make the cursor cycle; real ones take a step per
    // parameter.
    let mut budget = 4 * (q_end - q_start).max(0) + 64;
    while let Some(mut qq) = q {
        if !(qq < q_end && qq >= q_start) || budget == 0 {
            break;
        }
        budget -= 1;
        if b.at(qq) == b'f' {
            qq += 1;
        }
        match b.at(qq) {
            b's' => {
                let mut n = 0i32;
                let qn = getnum(b, qq + 1, Some(&mut n));
                out.extend(b.getstring(qn, i64::from(n)));
                let next = qn + i64::from(n) + 1;
                // A negative length would step backwards forever.
                if next <= qq {
                    break;
                }
                q = Some(next);
                continue;
            }
            b'u' => {
                if b.starts_with(qq, b"uRxs") {
                    out.extend_from_slice(b"..");
                    let mut n = 0i32;
                    let qn = getnum(b, qq + 4, Some(&mut n));
                    out.extend(b.getstring(qn, i64::from(n)));
                    let next = qn + i64::from(n) + 1;
                    // A negative length would step backwards forever.
                    if next <= qq {
                        break;
                    }
                    q = Some(next);
                    continue;
                }
            }
            b'S' => {
                if b.at(qq + 1) == b'1' {
                    qq += 1;
                }
                match b.at(qq + 1) {
                    b'0' => {
                        out.extend_from_slice(b" (self) -> ()");
                        if let Some(a) = *attr {
                            out.extend_from_slice(a.as_bytes());
                        }
                        qq += 1;
                        p = Some(qq);
                        *attr = Some("");
                    }
                    b'S' => out.extend_from_slice(b"__String"),
                    b'_' if b.at(qq) != 0 && b.at(qq + 1) != 0 && b.at(qq + 2) != 0 => {
                        out.extend_from_slice(b"..");
                        let mut n = 0i32;
                        let qn = getnum(b, qq + 2, Some(&mut n));
                        out.extend(b.getstring(qn, i64::from(n)));
                        let next = qn + i64::from(n) + 1;
                        // A negative length would step backwards forever.
                        if next <= qq {
                            break;
                        }
                        q = Some(next);
                        continue;
                    }
                    _ => {}
                }
            }
            b'B' | b'T' | b'I' => {
                p = resolve(TYPES, b, Some(qq), Some(attr));
                if let Some(pv) = p {
                    if b.at(pv) != 0 && is_digit(b.at(pv + 1)) {
                        p = Some(pv - 1);
                    }
                }
            }
            b'F' => {
                out.extend_from_slice(b" ()");
                // `strlen(q) > 2 ? q + 3 : ""`; resolving "" fails.
                p = if b.strlen(qq) > 2 { resolve(TYPES, b, Some(qq + 3), Some(attr)) } else { None };
            }
            b'G' => {
                qq += 2;
                if b.starts_with(qq, b"_V") {
                    qq += 2;
                }
                p = resolve(TYPES, b, Some(qq), Some(attr));
            }
            b'V' => p = resolve(TYPES, b, Some(qq + 1), Some(attr)),
            b'_' => p = resolve(TYPES, b, Some(qq + 1), Some(attr)),
            _ => p = resolve(TYPES, b, Some(qq), Some(attr)),
        }

        if let Some(pv) = p {
            qq = getnum(b, pv, Some(len));
            if *attr == Some("generic") {
                *is_generic = true;
            }
            if *len == 0 {
                if *retmode {
                    if qq + 1 > q_end {
                        arrow(out, *attr);
                        break;
                    }
                    let at = if b.at(qq) != 0 { qq + 1 } else { qq };
                    resolve(TYPES, b, Some(at), Some(attr));
                    arrow(out, *attr);
                    break;
                }
                *retmode = true;
                *len += 1;
            }
            if *len < 0 || *len > 256 {
                break;
            }
            let l = i64::from(*len);
            if l <= q_end - qq && b.at(qq + l) != 0 {
                let s = b.getstring(qq, l);
                if !s.is_empty() {
                    if *is_first {
                        out.push(if *is_generic { b'<' } else { b'(' });
                        *is_first = false;
                    }
                    if let Some(a) = *attr {
                        if over(out, a.len() as i64) {
                            break;
                        }
                        out.extend_from_slice(a.as_bytes());
                        out.push(b' ');
                    }
                    if over(out, s.len() as i64) {
                        break;
                    }
                    out.extend_from_slice(&s);
                    // `is_last = q[len]`, never 0 here.
                    out.push(if *is_generic { b'>' } else { b')' });
                    *is_first = s[0] != b'_';
                    if *is_generic && !*is_first {
                        break;
                    }
                } else if arrow(out, *attr) {
                    break;
                }
            } else if arrow(out, *attr) {
                break;
            }
            qq += l;
            p = Some(qq);
            q = Some(qq);
        } else {
            if b.at(qq) != 0 {
                qq += 1;
            } else {
                break;
            }
            if let Some(n) = b.strstr(qq, b"__") {
                q = Some(n + 1);
            } else if let Some(n) = b.strstr(qq, b"_") {
                q = Some(n + 1);
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::demangle;

    #[test]
    fn rejects_non_swift() {
        assert_eq!(demangle("objc_msgSend"), None);
        assert_eq!(demangle("_ZNSt3__16vectorIiE"), None);
        assert_eq!(demangle("$s has space"), None);
    }

    #[test]
    fn hostile_inputs_terminate() {
        for s in ["T", "_T", "__T", "$s", "$s9", "$s-5", "_TFe", "_TFoFC", "$s99999999999999999999x", "_TM", "_TWa"] {
            let _ = demangle(s);
        }
        let long = format!("$s{}", "5Hello".repeat(400));
        let d = demangle(&long).unwrap();
        assert!(d.len() < 1100, "{}", d.len());
    }
}
