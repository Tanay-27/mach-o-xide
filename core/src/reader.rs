//! Bounds-checked little-endian reads. Every accessor returns `Option` so a
//! truncated or hostile file turns into an error at the call site, never a panic.

#[inline]
pub(crate) fn u16le(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(o..o.checked_add(2)?)?.try_into().ok()?))
}

#[inline]
pub(crate) fn u32le(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o.checked_add(4)?)?.try_into().ok()?))
}

#[inline]
pub(crate) fn i32le(b: &[u8], o: usize) -> Option<i32> {
    u32le(b, o).map(|v| v as i32)
}

#[inline]
pub(crate) fn u64le(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(o..o.checked_add(8)?)?.try_into().ok()?))
}

#[inline]
pub(crate) fn u32be(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(o..o.checked_add(4)?)?.try_into().ok()?))
}

#[inline]
pub(crate) fn u64be(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from_be_bytes(b.get(o..o.checked_add(8)?)?.try_into().ok()?))
}

/// `len` bytes at `off`, if entirely inside `b`.
#[inline]
pub(crate) fn slice(b: &[u8], off: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(off).ok()?;
    let end = start.checked_add(usize::try_from(len).ok()?)?;
    b.get(start..end)
}

/// NUL-terminated bytes starting at `off`, not including the NUL. Stops at `max`
/// bytes or the end of `b` if no NUL is found first.
pub(crate) fn cstr(b: &[u8], off: usize, max: usize) -> Option<&[u8]> {
    let tail = b.get(off..)?;
    let tail = &tail[..tail.len().min(max)];
    let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
    Some(&tail[..end])
}

/// Fixed-width, NUL-padded name (segment and section names).
pub(crate) fn fixed_name(b: &[u8], off: usize, width: usize) -> Option<String> {
    let raw = b.get(off..off.checked_add(width)?)?;
    let end = raw.iter().position(|&c| c == 0).unwrap_or(width);
    Some(String::from_utf8_lossy(&raw[..end]).into_owned())
}

pub(crate) fn uleb(b: &[u8], pos: &mut usize) -> Option<u64> {
    let mut v: u64 = 0;
    let mut shift = 0u32;
    loop {
        let byte = *b.get(*pos)?;
        *pos += 1;
        if shift >= 64 {
            // Over-long encoding: only accept padding bytes that add nothing.
            if byte & 0x7f != 0 {
                return None;
            }
        } else {
            v |= u64::from(byte & 0x7f) << shift;
        }
        shift += 7;
        if byte & 0x80 == 0 {
            return Some(v);
        }
    }
}

pub(crate) fn sleb(b: &[u8], pos: &mut usize) -> Option<i64> {
    let mut v: i64 = 0;
    let mut shift = 0u32;
    loop {
        let byte = *b.get(*pos)?;
        *pos += 1;
        if shift < 64 {
            v |= i64::from(byte & 0x7f) << shift;
        }
        shift += 7;
        if byte & 0x80 == 0 {
            if shift < 64 && byte & 0x40 != 0 {
                v |= -1i64 << shift;
            }
            return Some(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb_roundtrip() {
        let mut p = 0;
        assert_eq!(uleb(&[0xe5, 0x8e, 0x26], &mut p), Some(624485));
        assert_eq!(p, 3);
        p = 0;
        assert_eq!(sleb(&[0xc0, 0xbb, 0x78], &mut p), Some(-123456));
        p = 0;
        assert_eq!(uleb(&[0x80], &mut p), None, "truncated");
    }

    #[test]
    fn reads_are_bounds_checked() {
        assert_eq!(u32le(&[1, 2, 3], 0), None);
        assert_eq!(u32le(&[1, 0, 0, 0], 0), Some(1));
        assert_eq!(u64le(&[0; 8], usize::MAX - 2), None);
        assert_eq!(slice(&[0; 4], 2, 3), None);
        assert_eq!(cstr(b"ab\0cd", 0, 100), Some(&b"ab"[..]));
        assert_eq!(cstr(b"abcd", 1, 2), Some(&b"bc"[..]));
    }
}
