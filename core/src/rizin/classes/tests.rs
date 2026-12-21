use super::*;

const V: u64 = 0x1_0000_0000;

fn put(buf: &mut [u8], at: usize, b: &[u8]) {
    buf[at..at + b.len()].copy_from_slice(b);
}

fn name16(s: &str) -> [u8; 16] {
    let mut n = [0u8; 16];
    n[..s.len()].copy_from_slice(s.as_bytes());
    n
}

/// A thin arm64 MH_EXECUTE image: one `__DATA` segment at V mapping file
/// offset 0 (size 0x1000), with the given (segname, sectname, addr, size, offset) sections.
fn image(sections: &[(&str, &str, u64, u64, u32)], body: &[(usize, Vec<u8>)]) -> MachOBinary {
    let mut f = vec![0u8; 0x1000];
    let ncmds = 1u32;
    let cmdsize = 72 + 80 * sections.len() as u32;
    let mut h = Vec::new();
    for v in [0xfeed_facfu32, 0x0100_000c, 0, 2, ncmds, cmdsize, 0, 0] {
        h.extend_from_slice(&v.to_le_bytes());
    }
    h.extend_from_slice(&0x19u32.to_le_bytes());
    h.extend_from_slice(&cmdsize.to_le_bytes());
    h.extend_from_slice(&name16("__DATA"));
    for v in [V, 0x1000, 0, 0x1000] {
        h.extend_from_slice(&v.to_le_bytes());
    }
    for v in [3u32, 3, sections.len() as u32, 0] {
        h.extend_from_slice(&v.to_le_bytes());
    }
    for &(seg, sect, addr, size, off) in sections {
        h.extend_from_slice(&name16(sect));
        h.extend_from_slice(&name16(seg));
        h.extend_from_slice(&addr.to_le_bytes());
        h.extend_from_slice(&size.to_le_bytes());
        for v in [off, 3, 0, 0, 0, 0, 0, 0] {
            h.extend_from_slice(&v.to_le_bytes());
        }
    }
    put(&mut f, 0, &h);
    for (at, b) in body {
        put(&mut f, *at, b);
    }
    MachOBinary::from_bytes(f).expect("synthetic image parses")
}

fn q(vals: &[u64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn widget_body(classlist: u64) -> Vec<(usize, Vec<u8>)> {
    let mut b = vec![
        (0x400, q(&[classlist])),
        // class_t and its metaclass
        (0x500, q(&[V + 0x540, 0, 0, 0, V + 0x600])),
        (0x540, q(&[0, 0, 0, 0, V + 0x680])),
        // class_ro_t: flags .. name @24, methods @32, protocols, ivars @48, weak, props
        (0x600, q(&[0, 0, 0, V + 0xa00, V + 0x700, 0, V + 0x800, 0, 0])),
        (0x680, q(&[1, 0, 0, V + 0xa00, V + 0x780, 0, 0, 0, 0])),
        // method lists (big entries: name, types, imp)
        (0x700, [24u32.to_le_bytes(), 2u32.to_le_bytes()].concat()),
        (0x708, q(&[V + 0xa40, V + 0xa60, V + 0x2000, V + 0xa48, V + 0xa60, V + 0x1000])),
        (0x780, [24u32.to_le_bytes(), 1u32.to_le_bytes()].concat()),
        (0x788, q(&[V + 0xa50, V + 0xa60, V + 0x3000])),
        // ivar list: offset ptr, name, type, align/size
        (0x800, [32u32.to_le_bytes(), 2u32.to_le_bytes()].concat()),
        (0x808, q(&[V + 0x900, V + 0xa70, V + 0xa78, 0x8_0000_0003, V + 0x908, V + 0xa74, V + 0xa78, 0x8_0000_0003])),
        (0x900, q(&[16, 8])),
    ];
    for (at, s) in [(0xa00, "_TtC5Mymod6Widget"), (0xa40, "zeta"), (0xa48, "alpha"), (0xa50, "make"), (0xa60, "v16@0:8"), (0xa70, "_b"), (0xa74, "_a"), (0xa78, "q")] {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        b.push((at, v));
    }
    b
}

const WIDGET_SECTIONS: [(&str, &str, u64, u64, u32); 2] =
    [("__DATA", "__objc_classlist", V + 0x400, 8, 0x400), ("__DATA", "__objc_data", V + 0x500, 0x400, 0x500)];

#[test]
fn synthetic_class() {
    let bin = image(&WIDGET_SECTIONS, &widget_body(V + 0x500));
    let got = icj(&bin);
    let m = |n: &str, c: bool, a: u64| RzMethod { name: Some(n.into()), class_method: c, addr: a };
    let f = |n: &str, t: &str, a: u64| RzField { name: Some(n.into()), ty: Some(t.into()), addr: a };
    assert_eq!(
        got,
        vec![RzClass {
            classname: "Mymod.Widget".into(),
            addr: V + 0x540,
            superclass: None,
            methods: vec![m("alpha", false, V + 0x1000), m("zeta", false, V + 0x2000), m("make", true, V + 0x3000)],
            fields: vec![
                f("isa", "struct objc_class *", u64::MAX),
                f("Mymod.Widget::(ivar)_a", "q", V + 0x908),
                f("Mymod.Widget::(ivar)_b", "q", V + 0x900),
            ],
        }]
    );
}

#[test]
fn synthetic_variants() {
    let bin = image(&WIDGET_SECTIONS, &widget_body(0xdead_0000_0000));
    let got = icj(&bin);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].classname, "UnnamedClass0");
    assert_eq!(got[0].addr, 0);

    let renamed = [("__DATA", "__objc_clslist", V + 0x400, 8, 0x400), WIDGET_SECTIONS[1]];
    assert!(icj(&image(&renamed, &widget_body(V + 0x500))).is_empty());
}

fn window(s: &[u8]) -> Vec<u8> {
    let mut w = s.to_vec();
    w.resize(256, 0);
    w
}

#[test]
fn swift_names() {
    let cases: [(&[u8], &str); 8] = [
        (b"_TtC5Mymod6Widget\0", "Mymod.Widget"),
        (b"_TtC5MymodP33_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456Widget\0", "Mymod.Widget"),
        (b"_TtC5Mymod7Widget\0", "_TtC5Mymod7Widget"),
        (b"_TtC9Mymod\0", "_TtC9Mymod"),
        (b"_TtC5Mymod\x006Widget\0", "_TtC5Mymod"),
        (b"_TtCs12_SwiftObject\0", "_TtCs12_SwiftObject"),
        (b"Plain\0", "Plain"),
        (b"_TtC6Apollo12ApolloClient\0", "Apollo.ApolloClient"),
    ];
    for (w, want) in cases {
        assert_eq!(String::from_utf8(swift_class_name(&window(w))).unwrap(), want, "{w:?}");
    }
}

#[test]
fn c_atoi() {
    assert_eq!(atoi(b"4294967297x", 0).0, 1);
    assert_eq!(atoi(b"99999999999999999999", 0).0, -1);
    assert_eq!(atoi(b"12ab", 0), (12, 2));
    assert_eq!(atoi(b"", 0), (0, 0));
}

#[test]
fn sorts() {
    // Exchange sort with a non-transitive comparator (differences truncated to 32 bits).
    let mut l = List { items: vec![3, 1, 2], sorted: false };
    sort_list(&mut l, &mut |a, b| (*a as i32) - (*b as i32));
    assert_eq!(l.items, vec![1, 2, 3]);
    assert!(l.sorted);
    let mut l = List { items: vec![3, 1, 2], sorted: true };
    sort_list(&mut l, &mut |a, b| (*a as i32) - (*b as i32));
    assert_eq!(l.items, vec![3, 1, 2]);
    // Merge sort: stable, first half wins ties.
    let mut v: Vec<(u8, u8)> = (0..100).map(|i| ((i * 7 % 5) as u8, i as u8)).collect();
    merge_sort(&mut v, &mut |a, b| i32::from(a.0) - i32::from(b.0));
    assert!(v.windows(2).all(|w| w[0].0 < w[1].0 || (w[0].0 == w[1].0 && w[0].1 < w[1].1)));
    assert_eq!(diff32(1 << 32, 0), 0);
    assert_eq!(diff32(0, 1), -1);
}

fn post_classes(names: &[&str]) -> Vec<RzClass> {
    let mut records = Vec::new();
    let mut methods = Vec::new();
    let mut fields = Vec::new();
    let mut post = Post::new(&mut records, &mut methods, &mut fields);
    for n in names {
        post.cxx_name(n, NONE, NONE);
    }
    records.iter().map(|r| r.output(&methods, &fields)).collect()
}

#[test]
fn cxx_split() {
    type Split<'a> = Option<(&'a str, &'a str, bool)>;
    let cases: [(&str, Split); 9] = [
        ("std::__1::__next_prime(unsigned long)", Some(("std::__1", "__next_prime(unsigned long)", true))),
        ("EventDispatcher::getInstance()::instance", Some(("EventDispatcher", "getInstance()::instance", true))),
        ("ns::Foo<a::b>::bar(int)", Some(("ns::Foo<a::b>", "bar(int)", true))),
        ("std::__1::codecvt<char, char, __mbstate_t>::id", Some(("std::__1::codecvt<char, char, __mbstate_t>", "id", false))),
        ("locale7classicEv::_ZNSt3(void)", Some(("locale7classicEv", "_ZNSt3(void)", true))),
        ("Foo<a::b>", None),
        ("(anonymous namespace)::Foo::x", Some(("(anonymous namespace)::Foo", "x", false))),
        ("vtable for Foo::Bar", None),
        ("non-virtual thunk to Foo::bar()", None),
    ];
    for (d, want) in cases {
        let got = post_classes(&[d]);
        match want {
            None => assert!(got.is_empty(), "{d}"),
            Some((class, member, method)) => {
                assert_eq!(got.len(), 1, "{d}");
                assert_eq!(got[0].classname, class);
                assert_eq!(got[0].addr, u64::MAX);
                if method {
                    assert_eq!(got[0].methods, vec![RzMethod { name: Some(member.into()), class_method: false, addr: u64::MAX }]);
                } else {
                    assert_eq!(got[0].fields, vec![RzField { name: Some(member.into()), ty: None, addr: u64::MAX }]);
                }
            }
        }
    }
    // Same key twice: one entry; members of one class share its record.
    let got = post_classes(&["A::f()", "A::f()", "A::g()", "A::x"]);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].methods.len(), 2);
    assert_eq!(got[0].fields.len(), 1);
}

#[test]
fn objc_guess() {
    assert_eq!(objc_dotted_class("-[Foo bar]"), None);
    assert_eq!(objc_dotted_class("_i_Foo__x.Bar.baz"), Some("Bar".into()));
    assert_eq!(objc_dotted_class("_i_Foo__x.Bar"), None);
    assert_eq!(objc_dotted_class("_i_Foo__x.bar.Baz"), None);
    assert_eq!(objc_dotted_class("Foo.Bar"), None);
}

#[test]
fn invalid_utf8_is_dropped() {
    assert_eq!(text(b"a\xffb\xc3\xa9"), "ab\u{e9}");
}

#[test]
fn chained_pointer_formats() {
    let bind = |f, v| matches!(decode(f, v, 0x1000, 0), Some((Decoded::Bind { .. }, _, _)));
    assert!(bind(1, 1 << 62));
    assert!(bind(2, 1 << 63));
    assert!(bind(3, 1 << 31));
    assert!(!bind(7, 1 << 63));
    assert!(decode(9, 0, 0, 0).is_none());
    // PTR_64 rebase: high8 at bits 36..43, next at 51.
    let Some((Decoded::Rebase { value }, next, stride)) = decode(2, (0xab << 36) | (3 << 51) | 0x1234, 0, 0) else { panic!() };
    assert_eq!((value, next, stride), ((0xab << 56) | 0x1234, 3, 4));
    // PTR_64_OFFSET adds the base address.
    let Some((Decoded::Rebase { value }, ..)) = decode(6, 0x10, 0x1_0000_0000, 0) else { panic!() };
    assert_eq!(value, 0x1_0000_0010);
    // ARM64E auth rebase: low 32 bits plus base.
    let Some((Decoded::Rebase { value }, _, 8)) = decode(1, (1 << 63) | 0x40, 0x1000, 0) else { panic!() };
    assert_eq!(value, 0x1040);
}
