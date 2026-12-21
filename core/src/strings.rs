//! Section-aware string tables.
//!
//! Strings are indexed by position only (address, file offset, length); their bytes
//! stay in the binary's buffer and are read per query. That keeps a 678k-string
//! main binary at ~16 bytes per string instead of a heap string each.

use crate::macho::{LoadCommands, S_CSTRING_LITERALS};

pub const MAX_STRINGS: usize = 1 << 25;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Utf8,
    Utf16,
}

#[derive(Debug, Clone, Copy)]
pub struct StringEntry {
    pub vaddr: u64,
    pub off: u32,
    /// Length in bytes, excluding the terminator.
    pub len: u32,
    pub section: u16,
    pub encoding: Encoding,
}

/// Sections whose contents are string tables: every S_CSTRING_LITERALS section
/// (__cstring, __objc_methname, __objc_classname, __objc_methtype, __oslogstring,
/// Swift __swift5_reflstr …) plus __ustring (UTF-16).
pub fn is_string_section(sect: &crate::macho::Section) -> bool {
    sect.section_type() == S_CSTRING_LITERALS || sect.sectname == "__ustring" || sect.sectname == "__swift5_reflstr"
}

pub fn build(b: &[u8], lc: &LoadCommands) -> Vec<StringEntry> {
    let mut out = Vec::new();
    for (si, s) in lc.sections.iter().enumerate() {
        if !is_string_section(s) || s.is_zerofill() || s.offset == 0 {
            continue;
        }
        let start = u64::from(s.offset);
        if lc.is_encrypted_offset(start) {
            continue; // FairPlay ciphertext: no strings to read.
        }
        let Some(bytes) = crate::reader::slice(b, start, s.backed_len(b.len())) else { continue };
        let utf16 = s.sectname == "__ustring";
        let mut i = 0usize;
        while i < bytes.len() && out.len() < MAX_STRINGS {
            let (end, next) = if utf16 {
                let mut j = i;
                while j + 1 < bytes.len() && !(bytes[j] == 0 && bytes[j + 1] == 0) {
                    j += 2;
                }
                (j.min(bytes.len()), j + 2)
            } else {
                let j = bytes[i..].iter().position(|&c| c == 0).map_or(bytes.len(), |p| i + p);
                (j, j + 1)
            };
            if end > i {
                out.push(StringEntry {
                    vaddr: s.addr + i as u64,
                    off: (start + i as u64) as u32,
                    len: (end - i) as u32,
                    section: si as u16,
                    encoding: if utf16 { Encoding::Utf16 } else { Encoding::Utf8 },
                });
            }
            i = next.max(i + 1);
        }
    }
    out.sort_unstable_by_key(|e| e.vaddr);
    out
}

pub fn text(b: &[u8], e: &StringEntry) -> String {
    let Some(raw) = crate::reader::slice(b, e.off.into(), e.len.into()) else { return String::new() };
    match e.encoding {
        Encoding::Utf8 => String::from_utf8_lossy(raw).into_owned(),
        Encoding::Utf16 => {
            let units: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            String::from_utf16_lossy(&units)
        }
    }
}

/// Printable-ASCII runs of at least `min_len` bytes anywhere in `data` (the
/// classic `strings(1)` scan). Used for wrapper/stripped binaries where section
/// metadata is missing or misleading.
pub fn printable_runs(data: &[u8], min_len: usize) -> Vec<(usize, usize)> {
    let min_len = min_len.max(1);
    let mut out = Vec::new();
    let mut start = None;
    for (i, &c) in data.iter().enumerate() {
        let printable = (0x20..0x7f).contains(&c) || c == b'\t';
        match (printable, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                if i - s >= min_len {
                    out.push((s, i - s));
                }
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        if data.len() - s >= min_len {
            out.push((s, data.len() - s));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printable() {
        let r = printable_runs(b"\x00abcd\x01xy\x00hello", 4);
        assert_eq!(r, vec![(1, 4), (9, 5)]);
    }
}
