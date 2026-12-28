//! Rizin-compatible views of a [`MachOBinary`]: the same listings, names and
//! field values Rizin 0.9.0 reports, so a consumer built on Rizin's JSON can
//! switch backends without changing its parsing.
//!
//! Compatibility is measured against real Rizin 0.9.0 runs (scripts/rizin_golden.py
//! and scripts/golden_compare.py). Where Rizin's output depends on the host (CPU
//! count, host architecture for fat files) or is simply wrong (no strings at all
//! for large files, sections misnamed in fat files), we return the correct
//! answer; each such place says so.

pub mod axt;
pub mod classes;
pub mod demangle;
mod emu;
mod fcn_cfg;
mod fcn_flags;
pub mod functions;
pub mod imports;
pub mod izz;
pub mod pdf;
pub mod swift;
mod symbols;
mod latin1_score;
mod unicode_tables;

use crate::binary::MachOBinary;
use crate::macho::LoadCommands;

/// One `izzj` entry.
#[derive(Debug, Clone)]
pub struct RzString {
    /// `u64::MAX` when no segment maps the offset (Rizin prints it as such).
    pub vaddr: u64,
    /// File offset (of the whole file for a fat binary).
    pub paddr: u64,
    pub size: u64,
    pub length: u32,
    /// `"<index>.<segment>.<section>"`, or empty outside every section.
    pub section: String,
    pub kind: &'static str,
    pub string: String,
}

const S_ZEROFILL: u32 = 0x1;
/// Rizin lists only the first 128 sections.
const MAX_SECTIONS: usize = 128;

// Rizin's paddr→vaddr maps through the last segment (with any protection)
// whose `[fileoff, fileoff + vmsize)` holds the offset; see `StringTable::get`.

/// Rizin's section label for each section it lists, with the file range it
/// matches offsets against (a section counts as empty only when its flags are
/// exactly `S_ZEROFILL`).
fn section_ranges(lc: &LoadCommands) -> Vec<(u64, u64, String)> {
    lc.sections
        .iter()
        .take(MAX_SECTIONS)
        .enumerate()
        .map(|(i, s)| {
            let seg = lc
                .segments
                .iter()
                .find(|g| s.addr >= g.vmaddr && s.addr < g.vmaddr.wrapping_add(g.vmsize))
                .or_else(|| lc.segments.first())
                .map(|g| g.name.as_str())
                .unwrap_or("");
            let size = if s.flags == S_ZEROFILL { 0 } else { s.size };
            let from = u64::from(s.offset);
            (from, from.saturating_add(size), format!("{i}.{seg}.{}", s.sectname))
        })
        .collect()
}

/// `izzj` results for a binary, stored compactly: one shared text arena and a
/// fixed-size record per string (2 M strings take ~130 MB, not gigabytes of
/// per-string objects).
pub struct StringTable {
    entries: Vec<Entry>,
    text: String,
    sections: Vec<String>,
    /// (fileoff, vmsize, vmaddr) of every mapped segment, last first.
    maps: Vec<(u64, u64, u64)>,
    base: u64,
}

#[derive(Clone, Copy)]
struct Entry {
    off: u64,
    text_start: u64,
    text_len: u32,
    size: u32,
    length: u32,
    section: u16,
    encoding: izz::Encoding,
}

const NO_SECTION: u16 = u16::MAX;

impl StringTable {
    /// `interval` as in [`izz::scan`].
    pub fn build(bin: &MachOBinary, interval: Option<usize>) -> StringTable {
        let lc = &bin.lc;
        let ranges = section_ranges(lc);
        // The scan's text buffer becomes the table's: no per-string copies.
        let izz::Compact { items, mut text } = izz::scan_compact(bin.data(), interval);
        text.shrink_to_fit();
        let entries = items
            .into_iter()
            .map(|f| {
                let section = ranges
                    .iter()
                    .position(|(from, to, _)| f.offset >= *from && f.offset < *to)
                    .map_or(NO_SECTION, |i| i as u16);
                Entry {
                    off: f.offset,
                    text_start: f.text_start,
                    text_len: f.text_len,
                    size: f.size as u32,
                    length: f.length,
                    section,
                    encoding: f.encoding,
                }
            })
            .collect();
        let mut entries: Vec<Entry> = entries;
        entries.shrink_to_fit();
        let maps = lc
            .segments
            .iter()
            .rev()
            .filter(|g| g.initprot != 0)
            .map(|g| (g.fileoff, g.vmsize, g.vmaddr))
            .collect();
        StringTable {
            entries,
            text,
            sections: ranges.into_iter().map(|(_, _, n)| n).collect(),
            maps,
            base: bin.slice_offset(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The string text of entry `i`.
    pub fn text(&self, i: usize) -> &str {
        let e = &self.entries[i];
        &self.text[e.text_start as usize..e.text_start as usize + e.text_len as usize]
    }

    /// String `i`'s `(vaddr, paddr)` as [`get`](Self::get) reports them
    /// (`vaddr` is `u64::MAX` outside every mapped segment).
    pub fn addrs(&self, i: usize) -> (u64, u64) {
        let e = &self.entries[i];
        let vaddr = self
            .maps
            .iter()
            .find(|(off, size, _)| e.off >= *off && e.off - *off < *size)
            .map_or(u64::MAX, |(off, _, va)| va + (e.off - off));
        (vaddr, self.base + e.off)
    }

    pub fn get(&self, i: usize) -> RzString {
        let e = &self.entries[i];
        let (vaddr, paddr) = self.addrs(i);
        RzString {
            vaddr,
            paddr,
            size: u64::from(e.size),
            length: e.length,
            section: if e.section == NO_SECTION { String::new() } else { self.sections[e.section as usize].clone() },
            kind: e.encoding.name(),
            string: self.text(i).to_string(),
        }
    }

    /// Indices of the strings containing `needle`, in table order.
    pub fn search(&self, needle: &str) -> Vec<usize> {
        (0..self.entries.len()).filter(|&i| self.text(i).contains(needle)).collect()
    }

    /// The section labels strings can carry, as [`get`](Self::get) spells
    /// them; a string's label is one of these or empty.
    pub fn section_labels(&self) -> &[String] {
        &self.sections
    }

    /// Indices of the strings, ascending, that lie in one of the sections
    /// numbered `sections` (positions in [`section_labels`](Self::section_labels);
    /// others ignored), plus the unlabelled ones when `unlabelled`.
    pub fn in_sections(&self, sections: &[usize], unlabelled: bool) -> Vec<usize> {
        let mut want = vec![false; self.sections.len()];
        for &k in sections {
            if let Some(w) = want.get_mut(k) {
                *w = true;
            }
        }
        (0..self.entries.len())
            .filter(|&i| match self.entries[i].section {
                NO_SECTION => unlabelled,
                k => want[k as usize],
            })
            .collect()
    }

    pub fn memory_bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<Entry>() + self.text.capacity()
    }
}

/// `izzj`: every string in the selected slice, in file order.
///
/// `interval` as in [`izz::scan`]: `None` (served) scans in one pass;
/// `Some(n)` reproduces Rizin's per-CPU split for verification.
pub fn izz(bin: &MachOBinary, interval: Option<usize>) -> Vec<RzString> {
    let t = StringTable::build(bin, interval);
    (0..t.len()).map(|i| t.get(i)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(sections: &[u16]) -> StringTable {
        let entries = sections
            .iter()
            .enumerate()
            .map(|(i, &section)| Entry {
                off: i as u64,
                text_start: i as u64,
                text_len: 1,
                size: 2,
                length: 1,
                section,
                encoding: izz::Encoding::Ascii,
            })
            .collect();
        StringTable {
            entries,
            text: "abcdefgh"[..sections.len()].to_string(),
            sections: vec!["0.__TEXT.__text".into(), "1.__TEXT.__cstring".into(), "2.__DATA.__data".into()],
            maps: vec![],
            base: 0,
        }
    }

    #[test]
    fn in_sections_selects_by_section_number() {
        let t = table(&[1, NO_SECTION, 2, 1, 0, NO_SECTION]);
        assert_eq!(t.section_labels().len(), 3);
        assert_eq!(t.in_sections(&[1], false), vec![0, 3]);
        assert_eq!(t.in_sections(&[2, 0], false), vec![2, 4]);
        assert_eq!(t.in_sections(&[], true), vec![1, 5]);
        assert_eq!(t.in_sections(&[1], true), vec![0, 1, 3, 5]);
        assert_eq!(t.in_sections(&[], false), Vec::<usize>::new());
        // Out-of-range numbers are ignored.
        assert_eq!(t.in_sections(&[7, 2], false), vec![2]);
        // Every selected row carries the label it was selected by.
        for k in 0..3 {
            for i in t.in_sections(&[k], false) {
                assert_eq!(t.get(i).section, t.section_labels()[k]);
            }
        }
        for i in t.in_sections(&[], true) {
            assert_eq!(t.get(i).section, "");
        }
    }
}
