use std::fmt;

/// Every failure the library reports. Malformed input is always an `Err`, never a
/// panic: binaries come from untrusted uploads.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// Not a Mach-O (or fat) file at all.
    NotMachO,
    /// A Mach-O we recognise but do not analyse (e.g. 32-bit only, big-endian).
    Unsupported(String),
    /// Structurally broken input: truncated, out of range, inconsistent.
    Malformed(String),
    Zip(String),
    NotFound(String),
    /// A hard resource limit was hit (sizes, counts). Raised instead of allocating
    /// without bound on hostile input.
    Limit(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::NotMachO => write!(f, "not a Mach-O binary"),
            Error::Unsupported(m) => write!(f, "unsupported Mach-O: {m}"),
            Error::Malformed(m) => write!(f, "malformed Mach-O: {m}"),
            Error::Zip(m) => write!(f, "zip error: {m}"),
            Error::NotFound(m) => write!(f, "not found: {m}"),
            Error::Limit(m) => write!(f, "limit exceeded: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn malformed<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Malformed(msg.into()))
}
