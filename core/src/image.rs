//! Address-based reads over one slice: virtual address → bytes, pointer slots
//! decoded through chained fixups or dyld_info binds.

use std::collections::HashMap;

use crate::macho::LoadCommands;
use crate::reader::{cstr, i32le, u32le, u64le};
use crate::symbols::{ChainedFixups, PtrTarget, decode_ptr};

pub struct Image<'a> {
    pub b: &'a [u8],
    pub lc: &'a LoadCommands,
    pub fixups: Option<&'a ChainedFixups>,
    /// dyld_info images: bound slot address → import index.
    pub binds: &'a HashMap<u64, u32>,
    pub base: u64,
}

impl<'a> Image<'a> {
    pub fn off(&self, addr: u64) -> Option<usize> {
        let off = self.lc.vm_to_off(addr)?;
        if self.lc.is_encrypted_offset(off) {
            return None;
        }
        usize::try_from(off).ok()
    }

    pub fn u32_at(&self, addr: u64) -> Option<u32> {
        u32le(self.b, self.off(addr)?)
    }

    pub fn i32_at(&self, addr: u64) -> Option<i32> {
        i32le(self.b, self.off(addr)?)
    }

    pub fn raw_u64_at(&self, addr: u64) -> Option<u64> {
        u64le(self.b, self.off(addr)?)
    }

    /// Decode the pointer-sized slot at `addr`.
    pub fn ptr_at(&self, addr: u64) -> Option<PtrTarget> {
        let raw = self.raw_u64_at(addr)?;
        match self.fixups {
            Some(f) => {
                let seg = self.lc.segment_index_at(addr)?;
                let fmt = f.segment_formats.get(seg).copied().unwrap_or(0);
                Some(decode_ptr(raw, fmt, self.base))
            }
            None => {
                if let Some(&imp) = self.binds.get(&addr) {
                    return Some(PtrTarget::Import(imp));
                }
                Some(decode_ptr(raw, 0, self.base))
            }
        }
    }

    /// Pointer slot resolved to an in-image address, with the top byte (tag) dropped.
    pub fn addr_at(&self, addr: u64) -> Option<u64> {
        match self.ptr_at(addr)? {
            PtrTarget::Addr(a) => Some(a & 0x00ff_ffff_ffff_ffff),
            _ => None,
        }
    }

    pub fn cstr_at(&self, addr: u64) -> Option<&'a [u8]> {
        cstr(self.b, self.off(addr)?, 1 << 16)
    }

    pub fn string_at(&self, addr: u64) -> Option<String> {
        self.cstr_at(addr).map(|s| String::from_utf8_lossy(s).into_owned())
    }
}
