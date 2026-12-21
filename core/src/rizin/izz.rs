//! `izzj`: every string in a byte buffer, found and typed the way Rizin's
//! whole-file string scan reports them (ASCII, UTF-8, UTF-16/32 in either
//! byte order, and IBM037 EBCDIC).
//!
//! Written from the clean-room specification `izz.md`. UTF-8/16/32 and
//! IBM037 facts are the published encodings; the guess order, the length
//! budget, the false-positive filter and the EBCDIC plausibility test
//! reproduce observed output. The character tables come from
//! [`super::unicode_tables`].
//!
//! The scan state between two iterations is only `(position, cooldown)`,
//! and every cooldown `≤ 0` behaves the same. [`scan`] therefore scans
//! chunks speculatively in parallel and stitches each one to the real scan
//! as soon as the real scan reaches a state the chunk's scan also had.

use rayon::prelude::*;

use super::unicode_tables::{
    BLOCKS, FORMAT_RANGES, IBM037_TO_UNI, LATIN1_CLASS, LATIN1_SCORE, PRIVATE_RANGES, UNDEFINED_RANGES,
};

/// Minimum characters per string.
pub const MIN_LENGTH: usize = 4;
/// The length budget, in output (UTF-8) bytes.
pub const MAX_LENGTH: usize = 0x800;

/// A string's encoding (Rizin's `type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Ascii,
    Utf8,
    Utf16Le,
    Utf16Be,
    Utf32Le,
    Utf32Be,
    Ibm037,
}

impl Encoding {
    pub fn name(self) -> &'static str {
        match self {
            Encoding::Ascii => "ascii",
            Encoding::Utf8 => "utf8",
            Encoding::Utf16Le => "utf16le",
            Encoding::Utf16Be => "utf16be",
            Encoding::Utf32Le => "utf32le",
            Encoding::Utf32Be => "utf32be",
            Encoding::Ibm037 => "ibm037",
        }
    }

    /// Output bytes kept free at the end of the budget.
    fn reserve(self) -> usize {
        match self {
            Encoding::Ascii => 1,
            Encoding::Utf16Le | Encoding::Utf16Be => 2,
            _ => 4,
        }
    }
}

/// One string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    /// Offset in the scanned data.
    pub offset: u64,
    /// Bytes, terminator and byte-order mark included.
    pub size: u64,
    /// Characters.
    pub length: u32,
    pub encoding: Encoding,
    pub text: String,
}

/// One string of a [`Compact`] result; its text is
/// `text[text_start .. text_start + text_len]`.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub offset: u64,
    pub size: u64,
    pub length: u32,
    pub encoding: Encoding,
    pub text_start: u64,
    pub text_len: u32,
}

/// Scan results with every text in one buffer.
#[derive(Default)]
pub struct Compact {
    pub items: Vec<Item>,
    pub text: String,
}

impl Compact {
    pub fn into_found(self) -> Vec<Found> {
        let text = self.text;
        self.items
            .into_iter()
            .map(|i| Found {
                offset: i.offset,
                size: i.size,
                length: i.length,
                encoding: i.encoding,
                text: text[i.text_start as usize..i.text_start as usize + i.text_len as usize].to_string(),
            })
            .collect()
    }

    fn append(&mut self, mut other: Compact, from: usize, shift: u64) {
        if from >= other.items.len() {
            return;
        }
        let t0 = other.items[from].text_start as usize;
        let base = self.text.len() as u64;
        self.text.push_str(&other.text[t0..]);
        self.items.extend(other.items.drain(from..).map(|mut i| {
            i.text_start = i.text_start - t0 as u64 + base;
            i.offset += shift;
            i
        }));
    }
}

// ---------------------------------------------------------------------------
// Characters

fn in_ranges(r: &[(u32, u32)], cp: u32) -> bool {
    let i = r.partition_point(|x| x.1 < cp);
    i < r.len() && r[i].0 <= cp
}

fn defined(cp: u32) -> bool {
    cp <= 0x10_ffff && !in_ranges(UNDEFINED_RANGES, cp)
}

fn legal(cp: u32) -> bool {
    !(0xd800..=0xdfff).contains(&cp) && defined(cp)
}

fn printable(cp: u32) -> bool {
    if cp <= 0x7f {
        return (0x20..=0x7e).contains(&cp);
    }
    !(0x80..=0x9f).contains(&cp)
        && legal(cp)
        && !in_ranges(FORMAT_RANGES, cp)
        && !in_ranges(PRIVATE_RANGES, cp)
}

fn is_escape(cp: u32) -> bool {
    matches!(cp, 0x07..=0x0d | 0x1b | 0x5c)
}

fn block_of(cp: u32) -> usize {
    let i = BLOCKS.partition_point(|b| b.1 < cp);
    if i < BLOCKS.len() && BLOCKS[i].0 <= cp { i } else { BLOCKS.len() - 1 }
}

fn utf8(b: &[u8], p: usize) -> Option<(usize, u32)> {
    let c = *b.get(p)?;
    if c < 0x80 {
        return Some((1, u32::from(c)));
    }
    let (n, init, min) = match c {
        0xc0..=0xdf => (2, u32::from(c & 0x1f), 0x80),
        0xe0..=0xef => (3, u32::from(c & 0x0f), 0x800),
        0xf0..=0xf7 => (4, u32::from(c & 0x07), 0x1_0000),
        _ => return None,
    };
    let s = b.get(p..p.checked_add(n)?)?;
    let mut cp = init;
    for &x in &s[1..] {
        if x & 0xc0 != 0x80 {
            return None;
        }
        cp = cp << 6 | u32::from(x & 0x3f);
    }
    (cp >= min && legal(cp)).then_some((n, cp))
}

fn unit16(b: &[u8], p: usize, be: bool) -> u32 {
    if be { u32::from(b[p]) << 8 | u32::from(b[p + 1]) } else { u32::from(b[p + 1]) << 8 | u32::from(b[p]) }
}

fn utf16(b: &[u8], p: usize, be: bool) -> Option<(usize, u32)> {
    if b.len().saturating_sub(p) < 2 {
        return None;
    }
    let u = unit16(b, p, be);
    if b.len() - p >= 4 {
        let v = unit16(b, p + 2, be);
        if (0xd8..=0xdb).contains(&(u >> 8)) && (0xdc..=0xdf).contains(&(v >> 8)) {
            let cp = 0x1_0000 + ((u - 0xd800) << 10 | (v - 0xdc00));
            return legal(cp).then_some((4, cp));
        }
    }
    legal(u).then_some((2, u))
}

fn utf32(b: &[u8], p: usize, be: bool) -> Option<(usize, u32)> {
    let s = b.get(p..p.checked_add(4)?)?;
    let a = [s[0], s[1], s[2], s[3]];
    let cp = if be { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) };
    legal(cp).then_some((4, cp))
}

fn ibm037(b: &[u8], p: usize) -> Option<(usize, u32)> {
    let c = *b.get(p)?;
    if c == 0 {
        return Some((1, 0));
    }
    let cp = IBM037_TO_UNI[c as usize];
    (cp != 0).then_some((1, cp))
}

fn decode(e: Encoding, b: &[u8], p: usize) -> Option<(usize, u32)> {
    match e {
        Encoding::Ascii | Encoding::Utf8 => utf8(b, p),
        Encoding::Utf16Le => utf16(b, p, false),
        Encoding::Utf16Be => utf16(b, p, true),
        Encoding::Utf32Le => utf32(b, p, false),
        Encoding::Utf32Be => utf32(b, p, true),
        Encoding::Ibm037 => ibm037(b, p),
    }
}

// ---------------------------------------------------------------------------
// The scanner

/// A string the reader found (its text is at the end of the output text).
#[derive(Clone, Copy)]
struct Read {
    offset: usize,
    size: usize,
    length: u32,
    encoding: Encoding,
}

#[derive(PartialEq, Eq)]
enum Verdict {
    Accept,
    Skip,
    Retry,
}

struct Scanner<'a> {
    buf: &'a [u8],
    max_len: usize,
}

/// The state at the start of an iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct State {
    pos: usize,
    cooldown: i64,
}

impl Scanner<'_> {
    /// Reads one string at `s`, appending its text to `text` (which is left
    /// unchanged when nothing is found).
    fn read(&self, s: usize, mut enc: Encoding, ascii_only: bool, text: &mut String) -> Option<Read> {
        if self.max_len < MIN_LENGTH {
            return None;
        }
        let b = self.buf;
        let t0 = text.len();
        let (mut p, mut i, mut n) = (s, 0usize, 0u32);
        while i < self.max_len - enc.reserve() && p < b.len() {
            let Some((w, cp)) = decode(enc, b, p) else { break };
            if enc == Encoding::Ascii && w > 1 {
                enc = Encoding::Utf8;
            }
            if ascii_only && cp > 0x7f {
                break;
            }
            p += w;
            let Some(c) = char::from_u32(cp) else { break };
            if printable(cp) && cp != 0x5c {
                text.push(c);
                i += c.len_utf8();
                n += 1;
            } else if is_escape(cp) && i + 32 < self.max_len {
                text.push(c);
                i += 1;
                n += 1;
            } else {
                break;
            }
        }
        if (n as usize) < MIN_LENGTH {
            text.truncate(t0);
            return None;
        }
        let bom: &[u8] = match enc {
            Encoding::Utf16Le => &[0xff, 0xfe],
            Encoding::Utf16Be => &[0xfe, 0xff],
            Encoding::Utf32Le => &[0xff, 0xfe, 0, 0],
            Encoding::Utf32Be => &[0, 0, 0xfe, 0xff],
            _ => &[],
        };
        let k = if !bom.is_empty() && s >= bom.len() && &b[s - bom.len()..s] == bom { bom.len() } else { 0 };
        Some(Read { offset: s - k, size: p - s + k, length: n, encoding: enc })
    }

    fn filter(text: &str, enc: Encoding) -> Verdict {
        if matches!(enc, Encoding::Ascii | Encoding::Ibm037) {
            return Verdict::Accept;
        }
        let (mut chars, mut ascii, mut latin1) = (0usize, 0usize, 0usize);
        let mut blocks: Vec<usize> = Vec::new();
        let mut it = text.chars().peekable();
        while let Some(c) = it.next() {
            let cp = c as u32;
            chars += 1;
            ascii += usize::from(cp < 0x80);
            latin1 += usize::from(cp < 0x100);
            if it.peek().is_some() {
                let bl = block_of(cp);
                if !blocks.contains(&bl) {
                    blocks.push(bl);
                }
            } else if c.len_utf8() > 1 {
                blocks.push(usize::MAX);
            }
        }
        if latin1 == chars {
            return Verdict::Accept;
        }
        let nb = blocks.len().max(1);
        if ascii > chars / nb {
            Verdict::Retry
        } else if nb > 4 {
            Verdict::Skip
        } else {
            Verdict::Accept
        }
    }

    fn emit(r: Read, text_start: usize, out: &mut Compact) {
        out.items.push(Item {
            offset: r.offset as u64,
            size: r.size as u64,
            length: r.length,
            encoding: r.encoding,
            text_start: text_start as u64,
            text_len: (out.text.len() - text_start) as u32,
        });
    }

    /// Reads at `p` with the false-positive filter; the new position, and
    /// whether a string was emitted.
    fn filtered(&self, p: usize, enc: Encoding, out: &mut Compact) -> (usize, bool) {
        let t0 = out.text.len();
        let Some(r) = self.read(p, enc, false, &mut out.text) else { return (p + 1, false) };
        match Self::filter(&out.text[t0..], r.encoding) {
            Verdict::Accept => {
                Self::emit(r, t0, out);
                (p + r.size, true)
            }
            Verdict::Skip => {
                out.text.truncate(t0);
                (p + 1, false)
            }
            Verdict::Retry => {
                out.text.truncate(t0);
                match self.read(p, r.encoding, true, &mut out.text) {
                    Some(r2) => {
                        Self::emit(r2, t0, out);
                        (p + r2.size, true)
                    }
                    None => (p + 1, false),
                }
            }
        }
    }

    fn le_pattern(&self, p: usize, wide32: bool) -> bool {
        let b = self.buf;
        let Some((r, _)) = utf8(b, p) else { return false };
        let Some(s) = b.get(p + r..p + r + 5) else { return false };
        if wide32 {
            s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] != 0 && s[4] == 0
        } else {
            s[0] == 0 && s[1] != 0 && s[2] == 0 && s[3] != 0 && s[4] == 0
        }
    }

    fn be_pattern(&self, p: usize, wide32: bool) -> bool {
        let Some(s) = self.buf.get(p..p + 7) else { return false };
        if wide32 {
            s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] != 0 && s[4] == 0 && s[5] == 0 && s[6] == 0
        } else {
            s[0] == 0 && s[1] != 0 && s[2] == 0 && s[3] != 0 && s[4] == 0 && s[5] != 0 && s[6] == 0
        }
    }

    /// The EBCDIC plausibility score at `p` and the run length it saw.
    fn ebcdic_score(&self, p: usize) -> (i32, usize) {
        let end = self.buf.len().min(p + 15);
        let mut prev: Option<u32> = None;
        let (mut score, mut k) = (0i32, 0usize);
        for &c in &self.buf[p..end] {
            let cp = IBM037_TO_UNI[c as usize];
            if !printable(cp) || (cp == 0) {
                break;
            }
            if let Some(a) = prev {
                if a > 0x7f {
                    score -= 6;
                }
                let w = LATIN1_SCORE[LATIN1_CLASS[(a & 0xff) as usize] as usize * 7 + LATIN1_CLASS[(cp & 0xff) as usize] as usize];
                score += if w == 0 { -100 } else { i32::from(w) };
            }
            prev = Some(cp);
            k += 1;
        }
        (score, k)
    }

    /// One iteration from `st`; the next state.
    fn step(&self, st: State, out: &mut Compact) -> State {
        let p = st.pos;
        let mut cooldown = st.cooldown - 1;
        let b = self.buf;
        let pos = if self.le_pattern(p, true) {
            self.filtered(p, Encoding::Utf32Le, out).0
        } else if self.le_pattern(p, false) {
            self.filtered(p, Encoding::Utf16Le, out).0
        } else if let Some(wide32) =
            if self.be_pattern(p, true) { Some(true) } else { self.be_pattern(p, false).then_some(false) }
        {
            let (k, le, be) = if wide32 {
                (3, Encoding::Utf32Le, Encoding::Utf32Be)
            } else {
                (1, Encoding::Utf16Le, Encoding::Utf16Be)
            };
            if !self.le_pattern(p + k, wide32) {
                self.filtered(p, be, out).0
            } else {
                let t0 = out.text.len();
                if let Some(r) = self.read(p + k, le, false, &mut out.text) {
                    Self::emit(r, t0, out);
                    p + k + r.size
                } else if let Some(r) = self.read(p, be, false, &mut out.text) {
                    Self::emit(r, t0, out);
                    p + r.size
                } else {
                    p + 1
                }
            }
        } else if (b[p] < 0x20 || b[p] > 0x3f) && cooldown < 0 {
            let (score, k) = self.ebcdic_score(p);
            if score >= 36 {
                let (pos, emitted) = self.filtered(p, Encoding::Ibm037, out);
                if emitted {
                    cooldown = 0;
                }
                pos
            } else {
                return State { pos: p, cooldown: k as i64 + 1 };
            }
        } else if utf8(b, p).is_none() {
            p + 1
        } else {
            self.filtered(p, Encoding::Ascii, out).0
        };
        State { pos, cooldown }
    }

    /// Iterates from `st` while the position is below `stop`; the state at
    /// the first iteration at or past it. With `record`, keeps the first
    /// [`RECORD`] iteration states (relative to `st.pos`).
    fn run(&self, mut st: State, stop: usize, out: &mut Compact, mut record: Option<&mut Vec<Rec>>) -> State {
        let stop = stop.min(self.buf.len());
        let base = st.pos;
        while st.pos < stop {
            if let Some(rec) = record.as_mut()
                && rec.len() < RECORD
            {
                rec.push(Rec {
                    rel: (st.pos - base) as u32,
                    // Every cooldown ≤ 0 behaves the same.
                    cooldown: st.cooldown.clamp(-1, 127) as i8,
                    items: out.items.len() as u32,
                });
            }
            st = self.step(st, out);
        }
        st
    }
}

/// One recorded iteration state of a speculative chunk scan: position
/// relative to the chunk start, cooldown (≤ 0 stored as -1) and the number of
/// strings found before it.
#[derive(Clone, Copy)]
struct Rec {
    rel: u32,
    cooldown: i8,
    items: u32,
}

impl Rec {
    fn matches(self, st: State, base: usize) -> bool {
        self.rel as usize + base == st.pos
            && (i64::from(self.cooldown) == st.cooldown || (self.cooldown <= 0 && st.cooldown <= 0))
    }
}

fn max_len_for(n: usize) -> usize {
    MAX_LENGTH.min(n)
}

/// One buffer scanned in a single pass.
fn scan_one(buf: &[u8], max_len: usize) -> Compact {
    let sc = Scanner { buf, max_len };
    let mut out = Compact::default();
    sc.run(State { pos: 0, cooldown: 0 }, buf.len(), &mut out, None);
    out
}

/// Bytes per speculative chunk of the parallel scan.
const CHUNK: usize = 1 << 20;
/// Iteration states each chunk keeps for stitching (the real scan almost
/// always meets the chunk's scan within the first string or two).
const RECORD: usize = 4096;

/// The whole buffer, scanned in parallel chunks and stitched (identical to
/// [`scan_one`]).
fn scan_parallel(buf: &[u8]) -> Compact {
    if buf.len() < 2 * CHUNK {
        return scan_one(buf, MAX_LENGTH);
    }
    let sc = Scanner { buf, max_len: MAX_LENGTH };
    let starts: Vec<usize> = (0..buf.len()).step_by(CHUNK).collect();
    let spec: Vec<(Compact, Vec<Rec>, State)> = starts
        .par_iter()
        .map(|&s| {
            let mut out = Compact::default();
            let mut rec = Vec::new();
            let end = sc.run(State { pos: s, cooldown: 0 }, s + CHUNK, &mut out, Some(&mut rec));
            out.items.shrink_to_fit();
            out.text.shrink_to_fit();
            (out, rec, end)
        })
        .collect();
    // Stitch: which strings of each chunk the real scan keeps.
    let mut pieces: Vec<(Compact, usize)> = Vec::new();
    let mut st = State { pos: 0, cooldown: 0 };
    for (c, (items, rec, end)) in spec.into_iter().enumerate() {
        let (start, stop) = (starts[c], starts[c] + CHUNK);
        let mut local = Compact::default();
        loop {
            if st.pos >= stop || st.pos >= buf.len() {
                break;
            }
            let i = rec.partition_point(|r| (r.rel as usize) + start < st.pos);
            if let Some(r) = rec[i..].iter().take_while(|r| r.rel as usize + start == st.pos).find(|r| r.matches(st, start)) {
                pieces.push((std::mem::take(&mut local), 0));
                pieces.push((items, r.items as usize));
                st = end;
                break;
            }
            if rec.last().is_none_or(|r| (r.rel as usize) + start < st.pos) {
                st = sc.run(st, stop, &mut local, None);
                break;
            }
            st = sc.step(st, &mut local);
        }
        pieces.push((local, 0));
    }
    let n: usize = pieces.iter().map(|(p, from)| p.items.len().saturating_sub(*from)).sum();
    let t: usize = pieces
        .iter()
        .filter(|(p, from)| *from < p.items.len())
        .map(|(p, from)| p.text.len() - p.items[*from].text_start as usize)
        .sum();
    let mut result = Compact { items: Vec::with_capacity(n), text: String::with_capacity(t) };
    for (p, from) in pieces {
        result.append(p, from, 0);
    }
    result
}

/// Rizin's per-CPU split: `n`-byte intervals, the last one zero-padded.
fn scan_intervals(data: &[u8], n: usize) -> Compact {
    let n = n.max(1);
    let mut out = Compact::default();
    let mut s = 0usize;
    while s < data.len() {
        let e = s.saturating_add(n).min(data.len());
        let part = if e - s == n {
            scan_one(&data[s..e], max_len_for(n))
        } else {
            let mut padded = data[s..e].to_vec();
            padded.resize(n, 0);
            scan_one(&padded, max_len_for(n))
        };
        out.append(part, 0, s as u64);
        s = e;
    }
    out
}

/// Every string in `data`, compactly. `None`: one pass over all of `data`;
/// `Some(n)`: Rizin's interval split.
pub fn scan_compact(data: &[u8], interval: Option<usize>) -> Compact {
    match interval {
        None => scan_parallel(data),
        Some(n) => scan_intervals(data, n),
    }
}

/// Every string in `data`, in output order.
pub fn scan(data: &[u8], interval: Option<usize>) -> Vec<Found> {
    scan_compact(data, interval).into_found()
}

/// Single-threaded reference of `scan(data, None)`.
#[doc(hidden)]
pub fn scan_sequential(data: &[u8]) -> Vec<Found> {
    scan_one(data, MAX_LENGTH).into_found()
}

/// Rizin's interval for a file of `size` bytes on `cpus` CPUs, or `None`
/// where Rizin reports no strings.
pub fn rizin_interval(size: usize, cpus: usize) -> Option<usize> {
    let mut sz = size / cpus.max(1);
    if sz % 0x10000 != 0 {
        sz = (sz / 0x10000 + 1) * 0x10000;
    }
    if sz == 0 {
        sz = 0x10000;
    }
    (sz <= 0xa0_0000).then_some(sz)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le16(s: &str) -> Vec<u8> {
        s.encode_utf16().flat_map(|u| u.to_le_bytes()).collect()
    }
    fn be16(s: &str) -> Vec<u8> {
        s.encode_utf16().flat_map(|u| u.to_be_bytes()).collect()
    }
    fn le32(s: &str) -> Vec<u8> {
        s.chars().flat_map(|c| (c as u32).to_le_bytes()).collect()
    }
    fn be32(s: &str) -> Vec<u8> {
        s.chars().flat_map(|c| (c as u32).to_be_bytes()).collect()
    }
    fn cat(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }
    fn got(b: &[u8]) -> Vec<(u64, u64, u32, &'static str, String)> {
        let r = scan(b, None);
        assert_eq!(r, scan_sequential(b));
        r.into_iter().map(|f| (f.offset, f.size, f.length, f.encoding.name(), f.text)).collect()
    }
    fn t(o: u64, s: u64, l: u32, e: &'static str, x: &str) -> (u64, u64, u32, &'static str, String) {
        (o, s, l, e, x.to_string())
    }

    #[test]
    fn synthetic_ascii_and_utf8() {
        assert_eq!(
            got(b"\x01\x02hello world\0abc\0longer one\0"),
            vec![t(2, 12, 11, "ascii", "hello world"), t(18, 11, 10, "ascii", "longer one")]
        );
        assert_eq!(
            got(b"\x01ab\ncd\0\x01\x07abc\0\x01x\\yz\0"),
            vec![t(1, 6, 5, "ascii", "ab\ncd"), t(8, 5, 4, "ascii", "\u{7}abc"), t(14, 5, 4, "ascii", "x\\yz")]
        );
        assert_eq!(
            got(b"\x01abcd\x01efgh\x7fijkl\0"),
            vec![t(1, 5, 4, "ascii", "abcd"), t(6, 5, 4, "ascii", "efgh"), t(11, 5, 4, "ascii", "ijkl")]
        );
        assert_eq!(got(b"\x01ab\xc2\xa0cd\xc2\xadef\0"), vec![t(1, 8, 5, "utf8", "ab\u{a0}cd")]);
        assert_eq!(got(b"\x01abcd\xc2\x85efgh\0"), vec![t(1, 6, 4, "utf8", "abcd"), t(7, 5, 4, "ascii", "efgh")]);
        assert_eq!(got("\x01abcdefgh中文\0".as_bytes()), vec![t(1, 8, 8, "utf8", "abcdefgh")]);
        assert_eq!(got("\x01ab中文字\0".as_bytes()), vec![t(2, 11, 4, "utf8", "b中文字")]);
        assert_eq!(got("\x01αаאاب\0".as_bytes()), vec![t(3, 9, 4, "utf8", "аאاب")]);
        assert_eq!(got(b"\x01abcd\xee\x80\x80efgh\0"), vec![t(1, 7, 4, "utf8", "abcd"), t(8, 5, 4, "ascii", "efgh")]);
        assert_eq!(got(b"\x01abcd\xef\xbf\xbeefgh\0"), vec![t(1, 4, 4, "ascii", "abcd"), t(8, 5, 4, "ascii", "efgh")]);
        assert_eq!(got(b"\x01abcd\xc0\x80efgh\0"), vec![t(1, 4, 4, "ascii", "abcd"), t(7, 5, 4, "ascii", "efgh")]);
    }

    #[test]
    fn synthetic_wide() {
        assert_eq!(got(&cat(&[b"\x01", &le16("Wide text"), b"\0\0\x01"])), vec![t(1, 20, 9, "utf16le", "Wide text")]);
        assert_eq!(
            got(&cat(&[b"\x01\xff\xfe", &le16("Wide"), b"\0\0\x01zzzzz\0"])),
            vec![t(1, 12, 4, "utf16le", "Wide"), t(15, 5, 4, "ascii", "zzzz")]
        );
        assert_eq!(
            got(&cat(&[b"\x01", &le16("abcd"), b"\xff\xfe", &le16("efgh"), b"\0\0\x01"])),
            vec![t(1, 10, 4, "utf16le", "abcd"), t(9, 12, 4, "utf16le", "efgh")]
        );
        assert_eq!(got(&cat(&[b"\x01", &le32("Wide"), b"\0\0\0\0\x01"])), vec![t(1, 20, 4, "utf32le", "Wide")]);
        assert_eq!(
            got(&cat(&[b"\x01\xff\xfe\0\0", &le32("Wide"), b"\0\0\0\0\x01"])),
            vec![t(1, 24, 4, "utf32le", "Wide")]
        );
        assert_eq!(got(&cat(&[b"\x01", &be16("Wide text"), b"\0\0\x01"])), vec![t(2, 20, 10, "utf16le", "Wide text\u{100}")]);
        assert_eq!(got(&cat(&[b"\x01", &be32("Wide"), b"\0\0\0\0\x01"])), vec![t(4, 16, 4, "utf32le", "Wide")]);
        assert_eq!(got(&cat(&[b"\x01", &be16("été chaud"), b"\0\0\x01"])), vec![t(1, 20, 9, "utf16be", "été chaud")]);
        assert_eq!(got(&cat(&[b"\x01", &le16("élan vital"), b"\0\0\x01"])), vec![t(3, 20, 9, "utf16le", "lan vital")]);
        assert_eq!(got(&cat(&[b"\x01\x01", &be16("éabc"), b"\0\0\x01"])), vec![t(2, 10, 4, "utf16be", "éabc")]);
        assert_eq!(
            got(&cat(&[b"\x01", &le16("abcd"), b"\0\xd8", &le16("efgh"), b"\0\0\x01"])),
            vec![t(1, 8, 4, "utf16le", "abcd"), t(11, 10, 4, "utf16le", "efgh")]
        );
        assert_eq!(got(b"\x01\xc3\xa9\0A\0B\0C\0\0\0\x01"), vec![t(1, 10, 4, "utf16le", "꧃䄀䈀䌀")]);
        assert_eq!(
            got(&cat(&[b"\x01", &le16("abcdef"), b"\xb1\x03\xb2\x03\0\0\x01"])),
            vec![t(1, 12, 6, "utf16le", "abcdef")]
        );
    }

    #[test]
    fn budgets() {
        let mut b = vec![1u8];
        for _ in 0..215 {
            b.extend_from_slice(b"Hello, world. ");
        }
        b.push(0);
        let r = got(&b);
        assert_eq!(r.iter().map(|x| (x.0, x.1, x.2)).collect::<Vec<_>>(), vec![(1, 2047, 2047), (2048, 964, 963)]);
        let mut b = vec![1u8];
        b.extend("中".repeat(1000).as_bytes());
        b.push(0);
        let r = got(&b);
        assert_eq!(r.iter().map(|x| (x.0, x.1, x.2)).collect::<Vec<_>>(), vec![(1, 2046, 682), (2047, 955, 318)]);
        let mut b = vec![1u8];
        b.extend(std::iter::repeat_n(b'x', 2016));
        b.extend(b"\nabcdefgh\0");
        let r = got(&b);
        assert_eq!(r.iter().map(|x| (x.0, x.1, x.2)).collect::<Vec<_>>(), vec![(1, 2017, 2016), (2018, 9, 8)]);
        let mut b = vec![1u8];
        b.extend(std::iter::repeat_n(b'x', 2015));
        b.extend(b"\nabcdefgh\0");
        assert_eq!(got(&b).iter().map(|x| (x.0, x.1)).collect::<Vec<_>>(), vec![(1, 2025)]);
        let mut b = vec![1u8];
        b.extend(std::iter::repeat_n(b'x', 2045));
        b.extend("中yyyy\0".as_bytes());
        let r = got(&b);
        assert_eq!(r.iter().map(|x| (x.0, x.1, x.2, x.3)).collect::<Vec<_>>(), vec![(1, 2044, 2044, "utf8"), (2049, 5, 4, "ascii")]);
    }

    #[test]
    fn ebcdic() {
        let hello = [0xc8u8, 0x85, 0x93, 0x93, 0x96, 0x40, 0xa6, 0x96, 0x99, 0x93, 0x84];
        assert_eq!(got(&cat(&[b"\x01", &hello, b"\0"])), vec![t(1, 12, 11, "ibm037", "Hello world")]);
        assert_eq!(got(&cat(&[b"\x01", &[0x42; 8], &hello, b"\0"])), vec![t(1, 8, 8, "utf8", "BBBBBBBB")]);
        let mut h = hello;
        h[5] = 0x2f;
        assert_eq!(
            got(&cat(&[b"\x01", &h, b"\0"])),
            vec![t(1, 5, 5, "ibm037", "Hello"), t(7, 6, 5, "ibm037", "world")]
        );
        assert_eq!(got(&[b'a'; 40]), vec![t(0, 40, 40, "ibm037", &"/".repeat(40))]);
        assert_eq!(got(b"\x01aaaaa\0"), vec![t(1, 6, 5, "ascii", "aaaaa")]);
    }

    #[test]
    fn intervals() {
        let g = |b: &[u8], n| scan(b, Some(n)).into_iter().map(|f| (f.offset, f.size, f.text)).collect::<Vec<_>>();
        assert_eq!(g(b"abcdefghijklmnop", 8), vec![(0, 7, "abcdefg".into()), (8, 7, "ijklmno".into())]);
        assert_eq!(g(b"abcdefghijkl", 8), vec![(0, 7, "abcdefg".into()), (8, 5, "ijkl".into())]);
        assert!(g(b"abcdefghijklmnop\0", 3).is_empty());
        assert!(g(b"abcdefghijklmnop\0", 4).is_empty());
        let b = cat(&[&[1u8; 12], b"hello world\0"]);
        assert_eq!(g(&b, 16), vec![(12, 4, "hell".into()), (16, 8, "o world".into())]);
        let b = cat(&[&[1u8; 14], b"\xff\xfe", &le16("Wide"), b"\0\0"]);
        assert_eq!(g(&b, 16), vec![(16, 10, "Wide".into())]);
        assert!(scan(b"", None).is_empty() && scan(b"", Some(0)).is_empty() && scan(b"abc", Some(1)).is_empty());
        assert!(scan(b"abcdefgh", Some(0)).is_empty());
    }

    #[test]
    fn rizin_intervals() {
        assert_eq!(rizin_interval(100_000, 8), Some(0x10000));
        assert_eq!(rizin_interval(1, 8), Some(0x10000));
        assert_eq!(rizin_interval(295_000_000, 8), None);
        assert_eq!(rizin_interval(668_624, 11), Some(0x10000));
        assert_eq!(rizin_interval(0, 0), Some(0x10000));
    }

    #[test]
    fn parallel_equals_sequential() {
        // Several MiB of mixed content, strings straddling chunk edges.
        let mut x: u32 = 0x9e37_79b9;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let mut b: Vec<u8> = Vec::with_capacity(5 << 20);
        while b.len() < (5 << 20) + 12345 {
            match rnd() % 7 {
                0 => b.extend((0..rnd() % 3000).map(|_| b'a' + (rnd() % 26) as u8)),
                1 => b.extend(le16(&"wide str ".repeat((rnd() % 300) as usize))),
                2 => b.extend("ünïcödé 中文 ".repeat((rnd() % 200) as usize).as_bytes()),
                3 => b.extend((0..rnd() % 500).map(|_| rnd() as u8)),
                4 => b.extend(std::iter::repeat_n(0u8, (rnd() % 100) as usize)),
                5 => b.extend((0..rnd() % 400).map(|_| 0x81 + (rnd() % 9) as u8)),
                _ => b.extend(be32(&"BE32 ".repeat((rnd() % 50) as usize))),
            }
        }
        let par = scan(&b, None);
        let seq = scan_sequential(&b);
        assert!(par.len() > 1000);
        assert_eq!(par, seq);
    }
}
