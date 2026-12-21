//! Swift runtime names as the ObjC runtime sees them (`_TtC6Module4Name`).
//!
//! This is the small, fixed grammar the compiler uses for `@objc` class and
//! protocol names, not general Swift demangling: kind letters, an optional `s`
//! standard-library module, length-prefixed identifiers, and `P<len>_<hash>`
//! private discriminators. Anything else (generics, substitutions) returns None
//! and callers keep the raw name.

fn ident(s: &[u8], pos: &mut usize) -> Option<String> {
    let start = *pos;
    while *pos < s.len() && s[*pos].is_ascii_digit() {
        *pos += 1;
    }
    if *pos == start || *pos - start > 6 {
        return None;
    }
    let n: usize = std::str::from_utf8(&s[start..*pos]).ok()?.parse().ok()?;
    let end = pos.checked_add(n)?;
    let id = s.get(*pos..end)?;
    *pos = end;
    Some(String::from_utf8_lossy(id).into_owned())
}

/// `_TtC6Veriff20ABTestingServiceImpl` → `Veriff.ABTestingServiceImpl`;
/// `_TtCC6Veriff8FlipView5Inner` → `Veriff.FlipView.Inner`;
/// `_TtP6Module5Proto_` → `Module.Proto`.
pub fn demangle_runtime_name(name: &str) -> Option<String> {
    let s = name.as_bytes();
    let rest = name.strip_prefix("_Tt")?.as_bytes();
    let mut pos = 3usize;
    let mut kinds = 0usize;
    while let Some(&k) = rest.get(kinds) {
        if matches!(k, b'C' | b'V' | b'O' | b'P') {
            kinds += 1;
        } else {
            break;
        }
    }
    if kinds == 0 {
        return None;
    }
    pos += kinds;
    let module = if s.get(pos) == Some(&b's') {
        pos += 1;
        "Swift".to_string()
    } else {
        ident(s, &mut pos)?
    };
    let mut parts = vec![module];
    for _ in 0..kinds {
        // Private entities carry a discriminator: P<len>_<hash>.
        if s.get(pos) == Some(&b'P') && s.get(pos + 1).is_some_and(u8::is_ascii_digit) {
            pos += 1;
            ident(s, &mut pos)?;
        }
        parts.push(ident(s, &mut pos)?);
    }
    // Protocols end with `_`; nothing else may follow.
    let tail = &s[pos..];
    if !(tail.is_empty() || tail == b"_") {
        return None;
    }
    Some(parts.join("."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_names() {
        assert_eq!(demangle_runtime_name("_TtC6Veriff20ABTestingServiceImpl").as_deref(), Some("Veriff.ABTestingServiceImpl"));
        assert_eq!(demangle_runtime_name("_TtCC6Veriff8FlipView5Inner").as_deref(), Some("Veriff.FlipView.Inner"));
        assert_eq!(demangle_runtime_name("_TtCs12_SwiftObject").as_deref(), Some("Swift._SwiftObject"));
        assert_eq!(demangle_runtime_name("_TtP6Module5Proto_").as_deref(), Some("Module.Proto"));
        assert_eq!(
            demangle_runtime_name("_TtC6VeriffP33_0123456789ABCDEF0123456789ABCDEF4Impl").as_deref(),
            Some("Veriff.Impl")
        );
        assert_eq!(demangle_runtime_name("NSObject"), None);
        assert_eq!(demangle_runtime_name("_TtGC6Module3BoxSi_"), None);
        assert_eq!(demangle_runtime_name("_TtC999999999"), None);
    }
}
