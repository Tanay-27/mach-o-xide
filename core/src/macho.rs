//! Fat/thin detection and the load-command walk.
//!
//! Everything here reads headers only. Offsets in [`LoadCommands`] are relative to
//! the start of the *slice*, never the fat file: a fat binary is reduced to one
//! slice's bytes before anything else looks at it.

use crate::error::{Error, Result, malformed};
use crate::reader::{cstr, fixed_name, u32be, u32le, u64be, u64le};

pub const MH_MAGIC_64: u32 = 0xfeed_facf;
pub const MH_MAGIC: u32 = 0xfeed_face;
pub const FAT_MAGIC: u32 = 0xcafe_babe;
pub const FAT_MAGIC_64: u32 = 0xcafe_babf;

pub const CPU_TYPE_ARM64: u32 = 0x0100_000c;
pub const CPU_TYPE_X86_64: u32 = 0x0100_0007;
pub const CPU_TYPE_ARM: u32 = 12;
pub const CPU_SUBTYPE_ARM64E: u32 = 2;

pub const MH_PIE: u32 = 0x0020_0000;
pub const MH_ALLOW_STACK_EXECUTION: u32 = 0x0002_0000;
pub const MH_NO_HEAP_EXECUTION: u32 = 0x0100_0000;

// Load-command numbers.
pub const LC_SEGMENT_64: u32 = 0x19;
pub const LC_SYMTAB: u32 = 0x2;
pub const LC_DYSYMTAB: u32 = 0xb;
pub const LC_LOAD_DYLIB: u32 = 0xc;
pub const LC_ID_DYLIB: u32 = 0xd;
pub const LC_LOAD_WEAK_DYLIB: u32 = 0x8000_0018;
pub const LC_REEXPORT_DYLIB: u32 = 0x8000_001f;
pub const LC_LAZY_LOAD_DYLIB: u32 = 0x20;
pub const LC_LOAD_UPWARD_DYLIB: u32 = 0x8000_0023;
pub const LC_RPATH: u32 = 0x8000_001c;
pub const LC_UUID: u32 = 0x1b;
pub const LC_CODE_SIGNATURE: u32 = 0x1d;
pub const LC_ENCRYPTION_INFO: u32 = 0x21;
pub const LC_ENCRYPTION_INFO_64: u32 = 0x2c;
pub const LC_FUNCTION_STARTS: u32 = 0x26;
pub const LC_DYLD_INFO: u32 = 0x22;
pub const LC_DYLD_INFO_ONLY: u32 = 0x8000_0022;
pub const LC_DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;
pub const LC_DYLD_EXPORTS_TRIE: u32 = 0x8000_0033;
pub const LC_MAIN: u32 = 0x8000_0028;
pub const LC_BUILD_VERSION: u32 = 0x32;
pub const LC_VERSION_MIN_IPHONEOS: u32 = 0x25;

// Section types (flags & SECTION_TYPE) and attributes.
pub const SECTION_TYPE: u32 = 0xff;
pub const S_CSTRING_LITERALS: u32 = 0x2;
pub const S_NON_LAZY_SYMBOL_POINTERS: u32 = 0x6;
pub const S_LAZY_SYMBOL_POINTERS: u32 = 0x7;
pub const S_SYMBOL_STUBS: u32 = 0x8;
pub const S_ZEROFILL: u32 = 0x1;
pub const S_GB_ZEROFILL: u32 = 0xc;
pub const S_THREAD_LOCAL_ZEROFILL: u32 = 0x12;
pub const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
pub const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;

/// Hard limits on hostile input.
pub const MAX_LOAD_COMMANDS: u32 = 1 << 16;
pub const MAX_SECTIONS: usize = 1 << 16;
pub const MAX_FAT_ARCHS: u32 = 64;

/// One architecture slice of a (possibly fat) file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceInfo {
    pub cputype: u32,
    pub cpusubtype: u32,
    pub offset: u64,
    pub size: u64,
}

impl SliceInfo {
    pub fn arch_name(&self) -> String {
        arch_name(self.cputype, self.cpusubtype)
    }
}

pub fn arch_name(cputype: u32, cpusubtype: u32) -> String {
    match (cputype, cpusubtype & 0x00ff_ffff) {
        (CPU_TYPE_ARM64, CPU_SUBTYPE_ARM64E) => "arm64e".into(),
        (CPU_TYPE_ARM64, _) => "arm64".into(),
        (0x0200_000c, _) => "arm64_32".into(),
        (CPU_TYPE_ARM, 9) => "armv7".into(),
        (CPU_TYPE_ARM, 11) => "armv7s".into(),
        (CPU_TYPE_ARM, _) => "arm".into(),
        (CPU_TYPE_X86_64, _) => "x86_64".into(),
        (7, _) => "i386".into(),
        (t, s) => format!("cpu_{t:#x}_{s:#x}"),
    }
}

pub fn looks_like_macho(data: &[u8]) -> bool {
    match data.get(..4) {
        Some(m) => {
            let le = u32::from_le_bytes(m.try_into().unwrap());
            let be = u32::from_be_bytes(m.try_into().unwrap());
            le == MH_MAGIC_64 || le == MH_MAGIC || be == FAT_MAGIC || be == FAT_MAGIC_64
        }
        None => false,
    }
}

/// Every slice in the file. A thin file is reported as one slice covering it all.
pub fn slices(data: &[u8]) -> Result<Vec<SliceInfo>> {
    let be = u32be(data, 0).ok_or(Error::NotMachO)?;
    if be == FAT_MAGIC || be == FAT_MAGIC_64 {
        let n = u32be(data, 4).ok_or(Error::NotMachO)?;
        if n == 0 || n > MAX_FAT_ARCHS {
            return malformed(format!("fat header lists {n} architectures"));
        }
        let wide = be == FAT_MAGIC_64;
        let stride = if wide { 32 } else { 20 };
        let mut out = Vec::with_capacity(n as usize);
        for i in 0..n as usize {
            let o = 8 + i * stride;
            let cputype = u32be(data, o).ok_or_else(|| Error::Malformed("truncated fat_arch".into()))?;
            let cpusubtype = u32be(data, o + 4).ok_or_else(|| Error::Malformed("truncated fat_arch".into()))?;
            let (offset, size) = if wide {
                (u64be(data, o + 8), u64be(data, o + 16))
            } else {
                (u32be(data, o + 8).map(u64::from), u32be(data, o + 12).map(u64::from))
            };
            let (offset, size) = match (offset, size) {
                (Some(a), Some(b)) => (a, b),
                _ => return malformed("truncated fat_arch"),
            };
            if offset.checked_add(size).is_none_or(|end| end > data.len() as u64) {
                return malformed(format!("fat slice {i} lies outside the file"));
            }
            out.push(SliceInfo { cputype, cpusubtype, offset, size });
        }
        return Ok(out);
    }
    let le = u32le(data, 0).ok_or(Error::NotMachO)?;
    if le == MH_MAGIC_64 || le == MH_MAGIC {
        let cputype = u32le(data, 4).ok_or(Error::NotMachO)?;
        let cpusubtype = u32le(data, 8).ok_or(Error::NotMachO)?;
        return Ok(vec![SliceInfo { cputype, cpusubtype, offset: 0, size: data.len() as u64 }]);
    }
    Err(Error::NotMachO)
}

/// The slice analysed by default: plain arm64 first, then arm64e, then any other
/// 64-bit slice. 32-bit slices are never selected.
pub fn preferred_slice(slices: &[SliceInfo]) -> Option<&SliceInfo> {
    let is64 = |s: &&SliceInfo| s.cputype & 0x0100_0000 != 0;
    slices
        .iter()
        .find(|s| s.cputype == CPU_TYPE_ARM64 && s.cpusubtype & 0x00ff_ffff != CPU_SUBTYPE_ARM64E)
        .or_else(|| slices.iter().find(|s| s.cputype == CPU_TYPE_ARM64))
        .or_else(|| slices.iter().find(is64))
}

#[derive(Debug, Clone)]
pub struct Header {
    pub cputype: u32,
    pub cpusubtype: u32,
    pub filetype: u32,
    pub ncmds: u32,
    pub sizeofcmds: u32,
    pub flags: u32,
}

impl Header {
    pub fn pie(&self) -> bool {
        self.flags & MH_PIE != 0
    }
    /// Header flag names, in the spelling macholib and `otool -hv` use.
    pub fn flag_names(&self) -> Vec<&'static str> {
        const NAMES: [(u32, &str); 26] = [
            (0x1, "MH_NOUNDEFS"),
            (0x2, "MH_INCRLINK"),
            (0x4, "MH_DYLDLINK"),
            (0x8, "MH_BINDATLOAD"),
            (0x10, "MH_PREBOUND"),
            (0x20, "MH_SPLIT_SEGS"),
            (0x40, "MH_LAZY_INIT"),
            (0x80, "MH_TWOLEVEL"),
            (0x100, "MH_FORCE_FLAT"),
            (0x200, "MH_NOMULTIDEFS"),
            (0x400, "MH_NOFIXPREBINDING"),
            (0x800, "MH_PREBINDABLE"),
            (0x1000, "MH_ALLMODSBOUND"),
            (0x2000, "MH_SUBSECTIONS_VIA_SYMBOLS"),
            (0x4000, "MH_CANONICAL"),
            (0x8000, "MH_WEAK_DEFINES"),
            (0x10000, "MH_BINDS_TO_WEAK"),
            (0x20000, "MH_ALLOW_STACK_EXECUTION"),
            (0x40000, "MH_ROOT_SAFE"),
            (0x80000, "MH_SETUID_SAFE"),
            (0x100000, "MH_NO_REEXPORTED_DYLIBS"),
            (0x200000, "MH_PIE"),
            (0x400000, "MH_DEAD_STRIPPABLE_DYLIB"),
            (0x800000, "MH_HAS_TLV_DESCRIPTORS"),
            (0x1000000, "MH_NO_HEAP_EXECUTION"),
            (0x2000000, "MH_APP_EXTENSION_SAFE"),
        ];
        NAMES.iter().filter(|(bit, _)| self.flags & bit != 0).map(|(_, n)| *n).collect()
    }
}

#[derive(Debug, Clone)]
pub struct Segment {
    pub name: String,
    pub vmaddr: u64,
    pub vmsize: u64,
    pub fileoff: u64,
    pub filesize: u64,
    pub maxprot: u32,
    pub initprot: u32,
    /// Index range into [`LoadCommands::sections`].
    pub first_section: usize,
    pub nsects: usize,
}

#[derive(Debug, Clone)]
pub struct Section {
    pub segname: String,
    pub sectname: String,
    pub addr: u64,
    pub size: u64,
    pub offset: u32,
    pub flags: u32,
    pub reserved1: u32,
    pub reserved2: u32,
    /// Index of the owning segment in [`LoadCommands::segments`].
    pub segment: usize,
}

impl Section {
    pub fn full_name(&self) -> String {
        format!("{}.{}", self.segname, self.sectname)
    }
    pub fn section_type(&self) -> u32 {
        self.flags & SECTION_TYPE
    }
    pub fn is_zerofill(&self) -> bool {
        matches!(self.section_type(), S_ZEROFILL | S_GB_ZEROFILL | S_THREAD_LOCAL_ZEROFILL)
    }
    pub fn has_code(&self) -> bool {
        self.flags & (S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS) != 0
    }
    pub fn contains(&self, addr: u64) -> bool {
        addr >= self.addr && addr - self.addr < self.size
    }
    /// Bytes of this section actually present in a file of `file_len` bytes.
    /// Every walk over a section is bounded by this, never by the declared size,
    /// which a hostile header can set to anything.
    pub fn backed_len(&self, file_len: usize) -> u64 {
        if self.is_zerofill() || self.offset == 0 {
            return 0;
        }
        (file_len as u64).saturating_sub(u64::from(self.offset)).min(self.size)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DylibKind {
    Load,
    Weak,
    Reexport,
    Lazy,
    Upward,
    /// LC_ID_DYLIB: this binary's own install name.
    Id,
}

impl DylibKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            DylibKind::Load => "load",
            DylibKind::Weak => "weak",
            DylibKind::Reexport => "reexport",
            DylibKind::Lazy => "lazy",
            DylibKind::Upward => "upward",
            DylibKind::Id => "id",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Dylib {
    pub kind: DylibKind,
    pub path: String,
    pub current_version: u32,
    pub compatibility_version: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct EncryptionInfo {
    pub cryptoff: u32,
    pub cryptsize: u32,
    pub cryptid: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LinkeditData {
    pub off: u32,
    pub size: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DyldInfo {
    pub rebase: LinkeditData,
    pub bind: LinkeditData,
    pub weak_bind: LinkeditData,
    pub lazy_bind: LinkeditData,
    pub export: LinkeditData,
}

#[derive(Debug, Clone, Copy)]
pub struct Symtab {
    pub symoff: u32,
    pub nsyms: u32,
    pub stroff: u32,
    pub strsize: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Dysymtab {
    pub ilocalsym: u32,
    pub nlocalsym: u32,
    pub iextdefsym: u32,
    pub nextdefsym: u32,
    pub iundefsym: u32,
    pub nundefsym: u32,
    pub indirectsymoff: u32,
    pub nindirectsyms: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct BuildVersion {
    pub platform: u32,
    pub minos: u32,
    pub sdk: u32,
}

/// Every load command we understand, plus the raw list of (cmd, cmdsize).
#[derive(Debug, Clone)]
pub struct LoadCommands {
    pub header: Header,
    pub segments: Vec<Segment>,
    pub sections: Vec<Section>,
    pub dylibs: Vec<Dylib>,
    pub rpaths: Vec<String>,
    pub encryption: Vec<EncryptionInfo>,
    pub uuid: Option<[u8; 16]>,
    pub function_starts: Option<LinkeditData>,
    pub symtab: Option<Symtab>,
    pub dysymtab: Option<Dysymtab>,
    pub chained_fixups: Option<LinkeditData>,
    pub exports_trie: Option<LinkeditData>,
    pub dyld_info: Option<DyldInfo>,
    pub code_signature: Option<LinkeditData>,
    pub entry_offset: Option<u64>,
    pub build_version: Option<BuildVersion>,
    pub raw: Vec<(u32, u32)>,
}

impl LoadCommands {
    /// Dylibs in dyld ordinal order (1-based ordinals index this list). LC_ID_DYLIB
    /// is not an import and is excluded.
    pub fn ordinal_dylibs(&self) -> impl Iterator<Item = &Dylib> {
        self.dylibs.iter().filter(|d| d.kind != DylibKind::Id)
    }

    pub fn ordinal_name(&self, ordinal: i64) -> String {
        match ordinal {
            0 => "self".into(),
            -1 => "main-executable".into(),
            -2 => "flat-lookup".into(),
            -3 => "weak-lookup".into(),
            n if n > 0 => self
                .ordinal_dylibs()
                .nth((n - 1) as usize)
                .map(|d| d.path.clone())
                .unwrap_or_else(|| format!("ordinal-{n}")),
            n => format!("ordinal{n}"),
        }
    }

    /// The image base: vmaddr of the segment mapping file offset 0 (__TEXT).
    pub fn image_base(&self) -> u64 {
        self.segments
            .iter()
            .find(|s| s.fileoff == 0 && s.filesize > 0)
            .or_else(|| self.segments.iter().find(|s| s.name == "__TEXT"))
            .map(|s| s.vmaddr)
            .unwrap_or(0)
    }

    pub fn text_vmaddr(&self) -> u64 {
        self.segments.iter().find(|s| s.name == "__TEXT").map(|s| s.vmaddr).unwrap_or(0)
    }

    /// File offset (slice-relative) for a virtual address, if it is file-backed.
    pub fn vm_to_off(&self, addr: u64) -> Option<u64> {
        self.segments.iter().find_map(|s| {
            let d = addr.checked_sub(s.vmaddr)?;
            (d < s.filesize).then(|| s.fileoff + d)
        })
    }

    pub fn off_to_vm(&self, off: u64) -> Option<u64> {
        self.segments.iter().find_map(|s| {
            let d = off.checked_sub(s.fileoff)?;
            (d < s.filesize && s.vmsize > 0).then(|| s.vmaddr + d)
        })
    }

    pub fn section_named(&self, seg: Option<&str>, sect: &str) -> Option<&Section> {
        self.sections.iter().find(|s| s.sectname == sect && seg.is_none_or(|g| s.segname == g))
    }

    pub fn sections_named<'a>(&'a self, sect: &'a str) -> impl Iterator<Item = &'a Section> + 'a {
        self.sections.iter().filter(move |s| s.sectname == sect)
    }

    pub fn section_at(&self, addr: u64) -> Option<&Section> {
        self.sections.iter().find(|s| s.contains(addr))
    }

    pub fn segment_index_at(&self, addr: u64) -> Option<usize> {
        self.segments.iter().position(|s| addr >= s.vmaddr && addr - s.vmaddr < s.vmsize)
    }

    /// Whether this file offset lies in a FairPlay-encrypted range.
    pub fn is_encrypted_offset(&self, off: u64) -> bool {
        self.encryption.iter().any(|e| {
            e.cryptid != 0 && off >= u64::from(e.cryptoff) && off - u64::from(e.cryptoff) < u64::from(e.cryptsize)
        })
    }

    pub fn encrypted(&self) -> bool {
        self.encryption.iter().any(|e| e.cryptid != 0)
    }
}

fn linkedit(b: &[u8], o: usize) -> Option<LinkeditData> {
    Some(LinkeditData { off: u32le(b, o + 8)?, size: u32le(b, o + 12)? })
}

/// Parse the header and load commands of one thin 64-bit little-endian slice.
pub fn parse_load_commands(b: &[u8]) -> Result<LoadCommands> {
    let magic = u32le(b, 0).ok_or(Error::NotMachO)?;
    if magic == MH_MAGIC {
        return Err(Error::Unsupported("32-bit Mach-O".into()));
    }
    if magic != MH_MAGIC_64 {
        return Err(Error::NotMachO);
    }
    let t = |what: &str| Error::Malformed(format!("truncated {what}"));
    let header = Header {
        cputype: u32le(b, 4).ok_or_else(|| t("header"))?,
        cpusubtype: u32le(b, 8).ok_or_else(|| t("header"))?,
        filetype: u32le(b, 12).ok_or_else(|| t("header"))?,
        ncmds: u32le(b, 16).ok_or_else(|| t("header"))?,
        sizeofcmds: u32le(b, 20).ok_or_else(|| t("header"))?,
        flags: u32le(b, 24).ok_or_else(|| t("header"))?,
    };
    if header.ncmds > MAX_LOAD_COMMANDS {
        return Err(Error::Limit(format!("{} load commands", header.ncmds)));
    }
    let cmds_end = 32usize
        .checked_add(header.sizeofcmds as usize)
        .filter(|&e| e <= b.len())
        .ok_or_else(|| t("load commands"))?;

    let mut lc = LoadCommands {
        header,
        segments: Vec::new(),
        sections: Vec::new(),
        dylibs: Vec::new(),
        rpaths: Vec::new(),
        encryption: Vec::new(),
        uuid: None,
        function_starts: None,
        symtab: None,
        dysymtab: None,
        chained_fixups: None,
        exports_trie: None,
        dyld_info: None,
        code_signature: None,
        entry_offset: None,
        build_version: None,
        raw: Vec::new(),
    };

    let mut off = 32usize;
    for i in 0..lc.header.ncmds {
        let cmd = u32le(b, off).ok_or_else(|| t("load command"))?;
        let size = u32le(b, off + 4).ok_or_else(|| t("load command"))? as usize;
        if size < 8 || off + size > cmds_end {
            return malformed(format!("load command {i} (cmd {cmd:#x}) has bad size {size}"));
        }
        let lcb = &b[off..off + size];
        lc.raw.push((cmd, size as u32));
        match cmd {
            LC_SEGMENT_64 => {
                let name = fixed_name(lcb, 8, 16).ok_or_else(|| t("segment"))?;
                let nsects = u32le(lcb, 64).ok_or_else(|| t("segment"))? as usize;
                if 72 + nsects.saturating_mul(80) > size {
                    return malformed(format!("segment {name} declares {nsects} sections past its command"));
                }
                if lc.sections.len() + nsects > MAX_SECTIONS {
                    return Err(Error::Limit("too many sections".into()));
                }
                let seg_index = lc.segments.len();
                let first = lc.sections.len();
                for s in 0..nsects {
                    let so = 72 + s * 80;
                    lc.sections.push(Section {
                        sectname: fixed_name(lcb, so, 16).unwrap_or_default(),
                        segname: fixed_name(lcb, so + 16, 16).unwrap_or_default(),
                        addr: u64le(lcb, so + 32).unwrap_or(0),
                        size: u64le(lcb, so + 40).unwrap_or(0),
                        offset: u32le(lcb, so + 48).unwrap_or(0),
                        flags: u32le(lcb, so + 64).unwrap_or(0),
                        reserved1: u32le(lcb, so + 68).unwrap_or(0),
                        reserved2: u32le(lcb, so + 72).unwrap_or(0),
                        segment: seg_index,
                    });
                }
                lc.segments.push(Segment {
                    name,
                    vmaddr: u64le(lcb, 24).unwrap_or(0),
                    vmsize: u64le(lcb, 32).unwrap_or(0),
                    fileoff: u64le(lcb, 40).unwrap_or(0),
                    filesize: u64le(lcb, 48).unwrap_or(0),
                    maxprot: u32le(lcb, 56).unwrap_or(0),
                    initprot: u32le(lcb, 60).unwrap_or(0),
                    first_section: first,
                    nsects,
                });
            }
            LC_LOAD_DYLIB | LC_LOAD_WEAK_DYLIB | LC_REEXPORT_DYLIB | LC_LAZY_LOAD_DYLIB
            | LC_LOAD_UPWARD_DYLIB | LC_ID_DYLIB => {
                let name_off = u32le(lcb, 8).ok_or_else(|| t("dylib"))? as usize;
                let path = cstr(lcb, name_off, size).map(|p| String::from_utf8_lossy(p).into_owned());
                let kind = match cmd {
                    LC_LOAD_DYLIB => DylibKind::Load,
                    LC_LOAD_WEAK_DYLIB => DylibKind::Weak,
                    LC_REEXPORT_DYLIB => DylibKind::Reexport,
                    LC_LAZY_LOAD_DYLIB => DylibKind::Lazy,
                    LC_LOAD_UPWARD_DYLIB => DylibKind::Upward,
                    _ => DylibKind::Id,
                };
                lc.dylibs.push(Dylib {
                    kind,
                    // A bad name offset keeps the ordinal slot so later ordinals stay right.
                    path: path.unwrap_or_default(),
                    current_version: u32le(lcb, 16).unwrap_or(0),
                    compatibility_version: u32le(lcb, 20).unwrap_or(0),
                });
            }
            LC_RPATH => {
                let p = u32le(lcb, 8).ok_or_else(|| t("rpath"))? as usize;
                if let Some(path) = cstr(lcb, p, size) {
                    lc.rpaths.push(String::from_utf8_lossy(path).into_owned());
                }
            }
            LC_ENCRYPTION_INFO | LC_ENCRYPTION_INFO_64 => lc.encryption.push(EncryptionInfo {
                cryptoff: u32le(lcb, 8).ok_or_else(|| t("encryption info"))?,
                cryptsize: u32le(lcb, 12).ok_or_else(|| t("encryption info"))?,
                cryptid: u32le(lcb, 16).ok_or_else(|| t("encryption info"))?,
            }),
            LC_UUID => lc.uuid = lcb.get(8..24).and_then(|u| u.try_into().ok()),
            LC_FUNCTION_STARTS => lc.function_starts = linkedit(lcb, 0),
            LC_DYLD_CHAINED_FIXUPS => lc.chained_fixups = linkedit(lcb, 0),
            LC_DYLD_EXPORTS_TRIE => lc.exports_trie = linkedit(lcb, 0),
            LC_CODE_SIGNATURE => lc.code_signature = linkedit(lcb, 0),
            LC_SYMTAB => {
                lc.symtab = Some(Symtab {
                    symoff: u32le(lcb, 8).ok_or_else(|| t("symtab"))?,
                    nsyms: u32le(lcb, 12).ok_or_else(|| t("symtab"))?,
                    stroff: u32le(lcb, 16).ok_or_else(|| t("symtab"))?,
                    strsize: u32le(lcb, 20).ok_or_else(|| t("symtab"))?,
                })
            }
            LC_DYSYMTAB => {
                lc.dysymtab = Some(Dysymtab {
                    ilocalsym: u32le(lcb, 8).ok_or_else(|| t("dysymtab"))?,
                    nlocalsym: u32le(lcb, 12).ok_or_else(|| t("dysymtab"))?,
                    iextdefsym: u32le(lcb, 16).ok_or_else(|| t("dysymtab"))?,
                    nextdefsym: u32le(lcb, 20).ok_or_else(|| t("dysymtab"))?,
                    iundefsym: u32le(lcb, 24).ok_or_else(|| t("dysymtab"))?,
                    nundefsym: u32le(lcb, 28).ok_or_else(|| t("dysymtab"))?,
                    indirectsymoff: u32le(lcb, 56).ok_or_else(|| t("dysymtab"))?,
                    nindirectsyms: u32le(lcb, 60).ok_or_else(|| t("dysymtab"))?,
                })
            }
            LC_DYLD_INFO | LC_DYLD_INFO_ONLY => {
                let ld = |o: usize| -> Option<LinkeditData> {
                    Some(LinkeditData { off: u32le(lcb, o)?, size: u32le(lcb, o + 4)? })
                };
                lc.dyld_info = Some(DyldInfo {
                    rebase: ld(8).ok_or_else(|| t("dyld info"))?,
                    bind: ld(16).ok_or_else(|| t("dyld info"))?,
                    weak_bind: ld(24).ok_or_else(|| t("dyld info"))?,
                    lazy_bind: ld(32).ok_or_else(|| t("dyld info"))?,
                    export: ld(40).ok_or_else(|| t("dyld info"))?,
                });
            }
            LC_MAIN => lc.entry_offset = u64le(lcb, 8),
            LC_BUILD_VERSION | LC_VERSION_MIN_IPHONEOS if lc.build_version.is_none() || cmd == LC_BUILD_VERSION => {
                lc.build_version = if cmd == LC_BUILD_VERSION {
                    Some(BuildVersion {
                        platform: u32le(lcb, 8).unwrap_or(0),
                        minos: u32le(lcb, 12).unwrap_or(0),
                        sdk: u32le(lcb, 16).unwrap_or(0),
                    })
                } else {
                    Some(BuildVersion { platform: 2, minos: u32le(lcb, 8).unwrap_or(0), sdk: u32le(lcb, 12).unwrap_or(0) })
                };
            }
            _ => {}
        }
        off += size;
    }
    Ok(lc)
}

/// Header of one slice, 32- or 64-bit (little-endian). Used for per-slice checks
/// such as PIE, which must look at every architecture, not just the analysed one.
pub fn parse_header(b: &[u8]) -> Result<Header> {
    let magic = u32le(b, 0).ok_or(Error::NotMachO)?;
    if magic != MH_MAGIC_64 && magic != MH_MAGIC {
        return Err(Error::NotMachO);
    }
    let f = |o| u32le(b, o).ok_or_else(|| Error::Malformed("truncated header".into()));
    Ok(Header { cputype: f(4)?, cpusubtype: f(8)?, filetype: f(12)?, ncmds: f(16)?, sizeofcmds: f(20)?, flags: f(24)? })
}

/// (slice, header) for every slice in the file.
pub fn slice_headers(data: &[u8]) -> Result<Vec<(SliceInfo, Header)>> {
    slices(data)?
        .into_iter()
        .map(|s| {
            let b = crate::reader::slice(data, s.offset, s.size).ok_or_else(|| Error::Malformed("slice outside file".into()))?;
            Ok((s, parse_header(b)?))
        })
        .collect()
}

/// Decode LC_FUNCTION_STARTS: ULEB deltas from the __TEXT vmaddr, zero-terminated.
pub fn function_starts(b: &[u8], lc: &LoadCommands) -> Result<Vec<u64>> {
    let Some(fs) = lc.function_starts else { return Ok(Vec::new()) };
    let data = crate::reader::slice(b, fs.off.into(), fs.size.into())
        .ok_or_else(|| Error::Malformed("LC_FUNCTION_STARTS outside the file".into()))?;
    let mut out = Vec::with_capacity(data.len() / 2);
    let mut addr = lc.text_vmaddr();
    let mut pos = 0usize;
    while pos < data.len() {
        let delta = crate::reader::uleb(data, &mut pos)
            .ok_or_else(|| Error::Malformed("truncated LC_FUNCTION_STARTS".into()))?;
        if delta == 0 {
            break;
        }
        addr = addr.checked_add(delta).ok_or_else(|| Error::Malformed("function start overflow".into()))?;
        out.push(addr);
    }
    Ok(out)
}

/// Human-readable dyld version (`xxxx.yy.zz` packed in 16.8.8 bits).
pub fn version_string(v: u32) -> String {
    format!("{}.{}.{}", v >> 16, (v >> 8) & 0xff, v & 0xff)
}
