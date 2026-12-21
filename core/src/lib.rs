//! machoxide-core: fast, low-memory Mach-O and IPA indexing for iOS app analysis.
//!
//! Design (carried over from androxide):
//! - Rust owns all data and does all computation; bindings hand out per-query
//!   results, never long-lived object graphs.
//! - Build each per-binary index once, then answer every query from it. No
//!   whole-program emulation: references come from one linear sweep that records
//!   only addresses instructions actually compute.
//! - Hostile input is an error, never a panic, hang or unbounded allocation.

pub(crate) mod alloc;
pub mod binary;
pub mod codesign;
pub mod disasm;
pub mod error;
pub mod image;
pub mod ipa;
pub mod lcwalk;
pub mod macho;
pub mod objc;
pub mod rizin;
pub(crate) mod reader;
pub mod strings;
pub mod swift;
pub mod symbols;
pub mod xrefs;

pub use binary::{Function, ImportEntry, MachOBinary, Target, Xref};
pub use error::{Error, Result};
pub use ipa::Ipa;
pub use xrefs::{BasicBlock, RefKind};
