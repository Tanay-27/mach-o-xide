//! The load-command facts a macholib-based reader takes from a Mach-O, read the
//! way macholib 1.16 reads them, plus the printable-ASCII string list such a
//! reader extracts from `__TEXT.__cstring`.
//!
//! This exists so a Python caller that used to run `macholib.MachO` over every
//! binary (temp file, every section's bytes copied, every string a Python
//! object) gets the same values from Rust. The values follow macholib's reading
//! literally, including where it differs from the Mach-O format:
//!
//! - every slice of a fat file is walked, in fat-arch order;
//! - a dylib name is the command's raw bytes after the 24-byte `dylib_command`
//!   (not the bytes at its `lc_str` offset), strict UTF-8, trailing NULs dropped;
//! - a section's `offset` is the raw field, which the caller applies to the
//!   whole file even inside a fat slice.
//!
//! macholib raises on many malformed inputs (unknown command, segment size
//! mismatch, a second LC_ID_DYLIB, a section offset outside the slice, short
//! reads, a command total that differs from `sizeofcmds` …). [`walk`] returns
//! `None` for each of those and for every input it does not model exactly
//! (big-endian slices, a slice past the end of the file, a truncated command
//! body). The caller then runs macholib itself, so a `None` never changes a
//! result, it only costs the slow path.

use std::collections::{HashMap, HashSet};

use crate::reader::{i32le, u32be, u32le, u64be, u64le};

const FAT_MAGIC: u32 = 0xcafe_babe;
const FAT_MAGIC_64: u32 = 0xcafe_babf;
/// `MH_CIGAM` / `MH_CIGAM_64`: a little-endian header read big-endian.
const MH_CIGAM: u32 = 0xcefa_edfe;
const MH_CIGAM_64: u32 = 0xcffa_edfe;

const LC_SEGMENT: u32 = 0x1;
const LC_SEGMENT_64: u32 = 0x19;
const LC_LOAD_DYLIB: u32 = 0xc;
const LC_ID_DYLIB: u32 = 0xd;
const LC_ENCRYPTION_INFO: u32 = 0x21;
const LC_ENCRYPTION_INFO_64: u32 = 0x2c;
const S_ZEROFILL: u32 = 0x1;

/// `sizeof(section)` / `sizeof(section_64)` in macholib.
const SECTION_32: u64 = 68;
const SECTION_64: u64 = 80;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub cputype: i32,
    pub cpusubtype: u32,
    pub filetype: u32,
    pub flags: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encryption {
    pub header_index: usize,
    pub cryptoff: u32,
    pub cryptsize: u32,
    pub cryptid: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Walk {
    /// One per slice, in fat-arch order (one for a thin file).
    pub headers: Vec<Header>,
    /// LC_LOAD_DYLIB names across all slices, first occurrence order, no repeats.
    pub dylibs: Vec<String>,
    /// LC_ENCRYPTION_INFO(_64) across all slices, in command order.
    pub encryption: Vec<Encryption>,
    /// `[offset, offset + size)` of each `__TEXT.__cstring`, raw section fields
    /// (not slice-relative, not clamped), in command order across slices.
    pub cstring_ranges: Vec<(u64, u64)>,
    /// Every section of every LC_SEGMENT(_64), in command order across slices.
    pub sections: Vec<SectionRef>,
}

/// One section as macholib lists it under its segment command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionRef {
    pub header_index: usize,
    /// The 16-byte `segname` field of the segment command (not the section's own).
    pub segname: [u8; 16],
    pub sectname: [u8; 16],
    /// Raw `offset` field: file offset within the slice.
    pub offset: u64,
    pub size: u64,
}

/// A 16-byte name field that macholib would decode and `rstrip("\0")` to `want`.
fn name_is(field: &[u8], want: &[u8]) -> bool {
    field.len() == 16 && field.starts_with(want) && field[want.len()..].iter().all(|&c| c == 0)
}

/// Load commands of every slice, as macholib reads them; `None` wherever
/// macholib would raise or where this reader does not model it exactly.
///
/// `registry` maps each load command macholib knows to `sizeof` its command
/// struct (macholib's `LC_REGISTRY`); an unlisted command is one macholib rejects.
pub fn walk(data: &[u8], registry: &HashMap<u32, u64>) -> Option<Walk> {
    let len = data.len() as u64;
    let magic = u32be(data, 0)?;
    let slices: Vec<(u64, u64)> = if magic == FAT_MAGIC || magic == FAT_MAGIC_64 {
        let nfat = u64::from(u32be(data, 4)?);
        let arch = if magic == FAT_MAGIC { 20u64 } else { 32 };
        if 8 + nfat * arch > len {
            return None;
        }
        (0..nfat)
            .map(|i| {
                let at = (8 + i * arch) as usize;
                if magic == FAT_MAGIC {
                    Some((u64::from(u32be(data, at + 8)?), u64::from(u32be(data, at + 12)?)))
                } else {
                    Some((u64be(data, at + 8)?, u64be(data, at + 16)?))
                }
            })
            .collect::<Option<_>>()?
    } else {
        vec![(0, len)]
    };
    let mut out = Walk::default();
    let mut seen_dylibs: HashSet<String> = HashSet::new();
    for (index, &(start, size)) in slices.iter().enumerate() {
        let end = start.checked_add(size)?;
        if end > len {
            return None;
        }
        let view = &data[start as usize..end as usize];
        slice_commands(view, index, registry, &mut out, &mut seen_dylibs)?;
    }
    Some(out)
}

fn slice_commands(
    view: &[u8],
    index: usize,
    registry: &HashMap<u32, u64>,
    out: &mut Walk,
    seen_dylibs: &mut HashSet<String>,
) -> Option<()> {
    let size = view.len() as u64;
    let is64 = match u32be(view, 0)? {
        MH_CIGAM => false,
        MH_CIGAM_64 => true,
        _ => return None,
    };
    let header_size: u64 = if is64 { 32 } else { 28 };
    if header_size > size {
        return None;
    }
    let ncmds = u32le(view, 16)?;
    let sizeofcmds = u64::from(u32le(view, 20)?);
    out.headers.push(Header {
        cputype: i32le(view, 4)?,
        cpusubtype: u32le(view, 8)?,
        filetype: u32le(view, 12)?,
        flags: u32le(view, 24)?,
    });
    let mut pos = header_size;
    let mut read_bytes = 0u64;
    let mut have_id = false;
    for _ in 0..ncmds {
        if pos + 8 > size {
            return None;
        }
        let cmd = u32le(view, pos as usize)?;
        let cmdsize = u64::from(u32le(view, pos as usize + 4)?);
        let klass = *registry.get(&cmd)?;
        let body = pos + 8;
        if body.checked_add(klass)? > size {
            return None;
        }
        if cmd == LC_ID_DYLIB {
            if have_id {
                return None;
            }
            have_id = true;
        }
        if cmd == LC_SEGMENT || cmd == LC_SEGMENT_64 {
            let (nsects_at, sect_size) = if cmd == LC_SEGMENT { (40, SECTION_32) } else { (56, SECTION_64) };
            let nsects = u64::from(u32le(view, (body + nsects_at) as usize)?);
            if Some(cmdsize) != (klass + 8).checked_add(sect_size * nsects) {
                return None;
            }
            let segname = view.get(body as usize..body as usize + 16)?;
            let text = name_is(segname, b"__TEXT");
            let mut at = body + klass;
            for _ in 0..nsects {
                if at + sect_size > size {
                    return None;
                }
                let s = at as usize;
                let (sect_bytes, offset, flags) = if cmd == LC_SEGMENT {
                    (u64::from(u32le(view, s + 36)?), u64::from(u32le(view, s + 40)?), u32le(view, s + 56)?)
                } else {
                    (u64le(view, s + 40)?, u64::from(u32le(view, s + 48)?), u32le(view, s + 64)?)
                };
                // macholib seeks to every non-zerofill section's offset inside
                // the slice to read its bytes; a seek past the slice raises.
                if flags & S_ZEROFILL != S_ZEROFILL && offset > size {
                    return None;
                }
                let sectname: [u8; 16] = view.get(s..s + 16)?.try_into().ok()?;
                if text && name_is(&sectname, b"__cstring") {
                    // Python ints do not wrap; past the end of the file is
                    // past the end either way.
                    out.cstring_ranges.push((offset, offset.saturating_add(sect_bytes)));
                }
                out.sections.push(SectionRef {
                    header_index: index,
                    segname: segname.try_into().ok()?,
                    sectname,
                    offset,
                    size: sect_bytes,
                });
                at += sect_size;
            }
            pos = at;
        } else {
            let data_size = cmdsize.checked_sub(klass.checked_add(8)?)?;
            let data_at = body + klass;
            if data_at.checked_add(data_size)? > size {
                return None;
            }
            if cmd == LC_LOAD_DYLIB {
                let raw = &view[data_at as usize..(data_at + data_size) as usize];
                if let Ok(text) = std::str::from_utf8(raw) {
                    let name = text.trim_end_matches('\0');
                    if !name.is_empty() && seen_dylibs.insert(name.to_string()) {
                        out.dylibs.push(name.to_string());
                    }
                }
            } else if cmd == LC_ENCRYPTION_INFO || cmd == LC_ENCRYPTION_INFO_64 {
                let b = body as usize;
                out.encryption.push(Encryption {
                    header_index: index,
                    cryptoff: u32le(view, b)?,
                    cryptsize: u32le(view, b + 4)?,
                    cryptid: u32le(view, b + 8)?,
                });
            }
            pos = data_at + data_size;
        }
        read_bytes += cmdsize;
    }
    (read_bytes == sizeofcmds).then_some(())
}

/// Printable-ASCII (0x20..=0x7e) runs of at least `min_length` bytes, each
/// distinct run once, in first-seen order: what Python's
/// `re.findall(rb"[\x20-\x7e]{n,}", data)` plus an order-keeping de-dup gives.
/// Runs are stored back to back in one buffer.
#[derive(Debug, Default)]
pub struct AsciiStrings {
    text: String,
    /// End offset of each string in `text`; string `i` starts at `ends[i-1]`.
    ends: Vec<u32>,
}

impl AsciiStrings {
    /// Strings of `data[start..stop]` for each range in order (each clamped to
    /// `data` the way a Python slice is), de-duplicated across ranges.
    pub fn build(data: &[u8], ranges: &[(u64, u64)], min_length: usize) -> Option<Self> {
        let min_length = min_length.max(1);
        let mut out = AsciiStrings::default();
        let mut seen: HashSet<&[u8]> = HashSet::new();
        let len = data.len() as u64;
        for &(start, stop) in ranges {
            let s = start.min(len) as usize;
            let e = (stop.min(len) as usize).max(s);
            let bytes = &data[s..e];
            let mut i = 0;
            while i < bytes.len() {
                if !is_printable(bytes[i]) {
                    i += 1;
                    continue;
                }
                let run = bytes[i..].iter().position(|&c| !is_printable(c)).map_or(bytes.len(), |p| i + p);
                let piece = &bytes[i..run];
                if piece.len() >= min_length && seen.insert(piece) {
                    // Printable ASCII is valid UTF-8.
                    out.text.push_str(std::str::from_utf8(piece).ok()?);
                    out.ends.push(u32::try_from(out.text.len()).ok()?);
                }
                i = run;
            }
        }
        out.text.shrink_to_fit();
        out.ends.shrink_to_fit();
        Some(out)
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    pub fn get(&self, i: usize) -> &str {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.text[start..self.ends[i] as usize]
    }

    /// Indices of the strings containing `needle` (case-sensitive), ascending.
    pub fn search(&self, needle: &str) -> Vec<usize> {
        (0..self.len()).filter(|&i| self.get(i).contains(needle)).collect()
    }

    pub fn memory_bytes(&self) -> usize {
        self.text.capacity() + self.ends.capacity() * 4
    }
}

/// For each needle, whether `data` holds it ignoring ASCII case: Python's
/// `needle in data.lower()` for a needle without ASCII uppercase letters.
pub fn contains_ascii_ci(data: &[u8], needles: &[Vec<u8>]) -> Option<Vec<bool>> {
    // An empty needle is in every buffer.
    let mut found: Vec<bool> = needles.iter().map(|n| n.is_empty()).collect();
    let live: Vec<usize> = (0..needles.len()).filter(|&i| !found[i]).collect();
    if live.is_empty() {
        return Some(found);
    }
    let ac = aho_corasick::AhoCorasick::builder()
        .ascii_case_insensitive(true)
        .build(live.iter().map(|&i| &needles[i]))
        .ok()?;
    let mut left = live.len();
    for m in ac.find_overlapping_iter(data) {
        let i = live[m.pattern().as_usize()];
        if !found[i] {
            found[i] = true;
            left -= 1;
            if left == 0 {
                break;
            }
        }
    }
    Some(found)
}

/// Offsets of the first `limit` occurrences of `needle` in `data`, overlaps
/// included (each search resumes one byte after the last hit).
pub fn find_all(data: &[u8], needle: &[u8], limit: usize) -> Vec<usize> {
    if data.is_empty() || needle.is_empty() {
        return Vec::new();
    }
    let finder = memchr::memmem::Finder::new(needle);
    let mut out = Vec::new();
    let mut start = 0;
    while out.len() < limit {
        match finder.find(&data[start..]) {
            Some(p) => {
                out.push(start + p);
                start += p + 1;
            }
            None => break,
        }
    }
    out
}

#[inline]
fn is_printable(c: u8) -> bool {
    (0x20..=0x7e).contains(&c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> HashMap<u32, u64> {
        [(LC_SEGMENT_64, 64), (LC_LOAD_DYLIB, 16), (LC_ID_DYLIB, 16), (LC_ENCRYPTION_INFO_64, 16), (0x1b, 16)]
            .into_iter()
            .collect()
    }

    fn seg64(name: &[u8], sects: &[(&[u8], u64, u32, u32)]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(LC_SEGMENT_64.to_le_bytes());
        b.extend(((72 + 80 * sects.len()) as u32).to_le_bytes());
        let mut n = [0u8; 16];
        n[..name.len()].copy_from_slice(name);
        b.extend(n);
        b.extend([0u8; 32]);
        b.extend([0u8; 8]);
        b.extend((sects.len() as u32).to_le_bytes());
        b.extend([0u8; 4]);
        for &(sname, size, offset, flags) in sects {
            let mut s = [0u8; 16];
            s[..sname.len()].copy_from_slice(sname);
            b.extend(s);
            b.extend(n);
            b.extend(0u64.to_le_bytes());
            b.extend(size.to_le_bytes());
            b.extend(offset.to_le_bytes());
            b.extend([0u8; 12]);
            b.extend(flags.to_le_bytes());
            b.extend([0u8; 12]);
        }
        b
    }

    fn dylib(cmd: u32, name: &[u8], pad: usize) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(cmd.to_le_bytes());
        b.extend(((24 + name.len() + pad) as u32).to_le_bytes());
        b.extend(24u32.to_le_bytes());
        b.extend([0u8; 12]);
        b.extend(name);
        b.extend(vec![0u8; pad]);
        b
    }

    fn thin(cmds: &[Vec<u8>], tail: &[u8]) -> Vec<u8> {
        let body: Vec<u8> = cmds.concat();
        let mut b = Vec::new();
        b.extend(MH_CIGAM_64.to_be_bytes());
        b.extend(0x0100_000cu32.to_le_bytes());
        b.extend(0x8000_0002u32.to_le_bytes());
        b.extend(2u32.to_le_bytes());
        b.extend((cmds.len() as u32).to_le_bytes());
        b.extend((body.len() as u32).to_le_bytes());
        b.extend(0x0020_0085u32.to_le_bytes());
        b.extend([0u8; 4]);
        b.extend(body);
        b.extend(tail);
        b
    }

    #[test]
    fn reads_dylibs_cstrings_and_header() {
        let head = 32 + 72 + 80 + 48 + 48;
        let cmds = vec![
            seg64(b"__TEXT", &[(b"__cstring", 12, head as u32, 2)]),
            dylib(LC_LOAD_DYLIB, b"/usr/lib/libz.dylib", 5),
            dylib(LC_LOAD_DYLIB, b"/usr/lib/libz.dylib", 5),
        ];
        let data = thin(&cmds, b"ab\0cdef\0ab\0\x01x");
        let w = walk(&data, &registry()).unwrap();
        assert_eq!(w.headers, vec![Header { cputype: 0x0100_000c, cpusubtype: 0x8000_0002, filetype: 2, flags: 0x0020_0085 }]);
        assert_eq!(w.dylibs, vec!["/usr/lib/libz.dylib".to_string()]);
        assert_eq!(w.cstring_ranges, vec![(head as u64, head as u64 + 12)]);
        let s = AsciiStrings::build(&data, &w.cstring_ranges, 1).unwrap();
        assert_eq!((0..s.len()).map(|i| s.get(i)).collect::<Vec<_>>(), vec!["ab", "cdef"]);
        let s = AsciiStrings::build(&data, &[(head as u64, u64::MAX)], 3).unwrap();
        assert_eq!((0..s.len()).map(|i| s.get(i)).collect::<Vec<_>>(), vec!["cdef"]);
    }

    #[test]
    fn rejects_what_macholib_rejects() {
        let reg = registry();
        // Unknown command.
        assert!(walk(&thin(&[dylib(0x7777, b"x", 3)], b""), &reg).is_none());
        // Two LC_ID_DYLIB.
        assert!(walk(&thin(&[dylib(LC_ID_DYLIB, b"a", 7), dylib(LC_ID_DYLIB, b"a", 7)], b""), &reg).is_none());
        // Section offset outside the slice.
        assert!(walk(&thin(&[seg64(b"__DATA", &[(b"__data", 4, 1 << 20, 0)])], b""), &reg).is_none());
        // ... unless zerofill.
        assert!(walk(&thin(&[seg64(b"__DATA", &[(b"__bss", 4, 1 << 20, 1)])], b""), &reg).is_some());
        // sizeofcmds mismatch.
        let mut d = thin(&[dylib(LC_LOAD_DYLIB, b"a", 7)], b"");
        d[20] += 8;
        assert!(walk(&d, &reg).is_none());
        // Truncated anywhere.
        let d = thin(&[dylib(LC_LOAD_DYLIB, b"abc", 5)], b"");
        for n in 0..d.len() {
            assert!(walk(&d[..n], &reg).is_none(), "{n}");
        }
        // Non-UTF-8 dylib name is skipped, not an error.
        let w = walk(&thin(&[dylib(LC_LOAD_DYLIB, b"\xff\xfe", 6)], b""), &reg).unwrap();
        assert!(w.dylibs.is_empty());
    }

    #[test]
    fn huge_section_size_reads_to_end_of_file() {
        let head = 32 + 72 + 80;
        let data = thin(&[seg64(b"__TEXT", &[(b"__cstring", u64::MAX, head as u32, 2)])], b"abc\0def");
        let w = walk(&data, &registry()).unwrap();
        assert_eq!(w.cstring_ranges, vec![(head as u64, u64::MAX)]);
        let s = AsciiStrings::build(&data, &w.cstring_ranges, 1).unwrap();
        assert_eq!((0..s.len()).map(|i| s.get(i)).collect::<Vec<_>>(), vec!["abc", "def"]);
    }

    #[test]
    fn byte_searches_match_python() {
        let data = b"xxJailBREAKyy jailbroken aaa";
        let needles: Vec<Vec<u8>> = vec![b"jailbreak".to_vec(), b"jailbroken".to_vec(), b"cydia".to_vec(), Vec::new(), b"aa".to_vec()];
        assert_eq!(contains_ascii_ci(data, &needles).unwrap(), vec![true, true, false, true, true]);
        assert_eq!(find_all(b"aaaa", b"aa", 10), vec![0, 1, 2]);
        assert_eq!(find_all(b"aaaa", b"aa", 2), vec![0, 1]);
        assert_eq!(find_all(b"", b"a", 2), Vec::<usize>::new());
        assert_eq!(find_all(b"abc", b"", 2), Vec::<usize>::new());
        assert_eq!(find_all(b"abcabc", b"abc", 5), vec![0, 3]);
    }

    #[test]
    fn fat_walks_every_slice() {
        let one = thin(&[dylib(LC_LOAD_DYLIB, b"/a", 6)], b"");
        let two = thin(&[dylib(LC_LOAD_DYLIB, b"/b", 6), dylib(LC_LOAD_DYLIB, b"/a", 6)], b"");
        let mut d = Vec::new();
        d.extend(FAT_MAGIC.to_be_bytes());
        d.extend(2u32.to_be_bytes());
        let off1 = 64u32;
        let off2 = off1 + one.len() as u32;
        for (off, sz) in [(off1, one.len() as u32), (off2, two.len() as u32)] {
            d.extend([0u8; 8]);
            d.extend(off.to_be_bytes());
            d.extend(sz.to_be_bytes());
            d.extend([0u8; 4]);
        }
        d.resize(off1 as usize, 0);
        d.extend(&one);
        d.extend(&two);
        let w = walk(&d, &registry()).unwrap();
        assert_eq!(w.headers.len(), 2);
        assert_eq!(w.dylibs, vec!["/a".to_string(), "/b".to_string()]);
        // A slice running past the end of the file is left to macholib.
        assert!(walk(&d[..d.len() - 1], &registry()).is_none());
    }
}
