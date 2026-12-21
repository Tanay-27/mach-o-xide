//! Objective-C runtime metadata: classes (incl. Swift classes visible to the ObjC
//! runtime), metaclass methods and categories, from __objc_classlist /
//! __objc_catlist. Handles pointer and relative ("small") method lists.

use crate::image::Image;
use crate::symbols::{Import, PtrTarget};

pub const MAX_CLASSES: usize = 1 << 20;
pub const MAX_METHODS_PER_LIST: u32 = 1 << 16;
/// Total methods read across all lists: a crafted image cannot make us do
/// classes x lists x 64k reads.
pub const MAX_TOTAL_METHODS: usize = 1 << 22;

#[derive(Debug, Clone)]
pub struct Method {
    pub name: Box<str>,
    pub types: Box<str>,
    /// Implementation address, when present in this image.
    pub imp: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassKind {
    Class,
    Category,
}

#[derive(Debug, Clone)]
pub struct ObjcClass {
    /// Display name: Swift runtime names demangled (`Module.Class`), else raw.
    pub name: Box<str>,
    /// The raw runtime name when it differs from `name` (`_TtC6Module5Class`).
    pub mangled_name: Option<Box<str>>,
    pub kind: ClassKind,
    /// Address of the class_t (or category_t).
    pub addr: u64,
    /// Superclass name (in-image class or imported `_OBJC_CLASS_$_X` stripped to X).
    /// For categories: the extended class.
    pub superclass: Option<Box<str>>,
    pub instance_methods: Vec<Method>,
    pub class_methods: Vec<Method>,
    /// Swift class (FAST_IS_SWIFT bits in the data pointer).
    pub is_swift: bool,
}

fn section_ptrs(img: &Image, sect: &str) -> Vec<u64> {
    let mut out = Vec::new();
    for s in img.lc.sections_named(sect) {
        let n = (s.backed_len(img.b.len()) / 8) as usize;
        for k in 0..n.min(MAX_CLASSES) {
            if let Some(a) = img.addr_at(s.addr + (k as u64) * 8) {
                out.push(a);
            }
        }
    }
    out
}

fn display(raw: &str) -> Box<str> {
    crate::swift::demangle_runtime_name(raw).map(Into::into).unwrap_or_else(|| raw.into())
}

fn import_class_name(imports: &[Import], idx: u32) -> Option<Box<str>> {
    let name = &imports.get(idx as usize)?.name;
    let stripped = name
        .strip_prefix("_OBJC_CLASS_$_")
        .or_else(|| name.strip_prefix("_OBJC_METACLASS_$_"))
        .unwrap_or(name);
    Some(display(stripped))
}

fn ro_name(img: &Image, ro: u64) -> Option<Box<str>> {
    let name_ptr = img.addr_at(ro + 24)?;
    Some(img.string_at(name_ptr)?.into())
}

fn class_data(img: &Image, cls: u64) -> Option<(u64, bool)> {
    let raw = img.addr_at(cls + 32)?;
    Some((raw & !0x7, raw & 0x3 != 0))
}

fn class_name(img: &Image, imports: &[Import], slot_addr: u64) -> Option<Box<str>> {
    match img.ptr_at(slot_addr)? {
        PtrTarget::Import(i) => import_class_name(imports, i),
        PtrTarget::Addr(a) => {
            let (ro, _) = class_data(img, a & 0x00ff_ffff_ffff_ffff)?;
            ro_name(img, ro).map(|n| display(&n))
        }
        PtrTarget::Null => None,
    }
}

fn method_list(img: &Image, list: u64, budget: &mut usize) -> Vec<Method> {
    let mut out = Vec::new();
    let (Some(entsize_flags), Some(count)) = (img.u32_at(list), img.u32_at(list + 4)) else { return out };
    let relative = entsize_flags & 0x8000_0000 != 0;
    let entsize = u64::from(entsize_flags & 0xfffc);
    if entsize == 0 || count > MAX_METHODS_PER_LIST || count as usize > *budget {
        return out;
    }
    *budget -= count as usize;
    for i in 0..u64::from(count) {
        let e = list + 8 + i * entsize;
        let m = if relative {
            // name: offset to a selector reference (a pointer to the selector string)
            let sel_ref = img.i32_at(e).map(|v| e.wrapping_add(v as i64 as u64));
            let name = sel_ref.and_then(|r| img.addr_at(r)).and_then(|s| img.string_at(s));
            let types = img.i32_at(e + 4).map(|v| (e + 4).wrapping_add(v as i64 as u64)).and_then(|t| img.string_at(t));
            let imp = img.i32_at(e + 8).filter(|&v| v != 0).map(|v| (e + 8).wrapping_add(v as i64 as u64));
            name.map(|n| Method { name: n.into(), types: types.unwrap_or_default().into(), imp })
        } else {
            let name = img.addr_at(e).and_then(|s| img.string_at(s));
            let types = img.addr_at(e + 8).and_then(|t| img.string_at(t));
            let imp = img.addr_at(e + 16);
            name.map(|n| Method { name: n.into(), types: types.unwrap_or_default().into(), imp })
        };
        if let Some(m) = m {
            out.push(m);
        }
    }
    out
}

fn ro_methods(img: &Image, ro: u64, budget: &mut usize) -> Vec<Method> {
    img.addr_at(ro + 32).map(|l| method_list(img, l, budget)).unwrap_or_default()
}

pub fn parse(img: &Image, imports: &[Import]) -> Vec<ObjcClass> {
    let mut out = Vec::new();
    let mut budget = MAX_TOTAL_METHODS;
    for cls in section_ptrs(img, "__objc_classlist") {
        let Some((ro, is_swift)) = class_data(img, cls) else { continue };
        let Some(name) = ro_name(img, ro) else { continue };
        let superclass = class_name(img, imports, cls + 8);
        let instance_methods = ro_methods(img, ro, &mut budget);
        let class_methods = img
            .addr_at(cls)
            .and_then(|meta| class_data(img, meta))
            .map(|(mro, _)| ro_methods(img, mro, &mut budget))
            .unwrap_or_default();
        let shown = display(&name);
        let mangled_name = (shown != name).then_some(name);
        out.push(ObjcClass {
            name: shown,
            mangled_name,
            kind: ClassKind::Class,
            addr: cls,
            superclass,
            instance_methods,
            class_methods,
            is_swift,
        });
    }
    for cat in section_ptrs(img, "__objc_catlist") {
        let Some(name) = img.addr_at(cat).and_then(|p| img.string_at(p)) else { continue };
        let target = class_name(img, imports, cat + 8);
        let instance_methods = img.addr_at(cat + 16).map(|l| method_list(img, l, &mut budget)).unwrap_or_default();
        let class_methods = img.addr_at(cat + 24).map(|l| method_list(img, l, &mut budget)).unwrap_or_default();
        let full = format!("{}({})", target.as_deref().unwrap_or("?"), name);
        out.push(ObjcClass {
            name: full.into(),
            mangled_name: None,
            kind: ClassKind::Category,
            addr: cat,
            superclass: target,
            instance_methods,
            class_methods,
            is_swift: false,
        });
    }
    out
}

/// `__objc_stubs` (Xcode 14+ selector stubs): (stub address, size, selector).
/// Each stub loads its selector reference into x1 (ADRP + LDR) and branches to
/// objc_msgSend; trailing BRK padding belongs to the stub.
pub fn objc_stubs(img: &Image) -> Vec<(u64, u32, String)> {
    let mut out = Vec::new();
    for s in img.lc.sections_named("__objc_stubs") {
        let end = s.addr + s.backed_len(img.b.len());
        let mut pc = s.addr;
        while pc < end && out.len() < MAX_CLASSES * 4 {
            let start = pc;
            let (mut page, mut sel) = (None, None);
            let mut done = false;
            while pc < end {
                let Some(ins) = img.u32_at(pc) else { return out };
                pc += 4;
                if ins & 0x9f00_001f == 0x9000_0001 {
                    // adrp x1
                    let imm = ((ins >> 5) & 0x7_ffff) << 2 | ((ins >> 29) & 3);
                    let imm = ((u64::from(imm) << 43) as i64 >> 43) << 12;
                    page = Some((((pc - 4) & !0xfff) as i64).wrapping_add(imm) as u64);
                } else if ins & 0xffc0_03ff == 0xf940_0021 {
                    // ldr x1, [x1, #imm]
                    if let Some(p) = page {
                        let slot = p + u64::from((ins >> 10) & 0xfff) * 8;
                        sel = img.addr_at(slot).and_then(|a| img.string_at(a));
                    }
                } else if ins & 0xfffffc1f == 0xd61f_0000 || ins & 0xfc00_0000 == 0x1400_0000 {
                    done = true;
                    break; // br xN / b
                }
                if pc - start > 64 {
                    break; // not a stub we understand
                }
            }
            // Padding after the branch (brk / zero words) belongs to this stub.
            while pc < end && matches!(img.u32_at(pc), Some(0xd420_0020) | Some(0)) {
                pc += 4;
            }
            if let (true, Some(sel)) = (done, sel) {
                out.push((start, (pc - start) as u32, sel));
            }
        }
    }
    out
}
