//! LC_CODE_SIGNATURE: the embedded signature superblob (big-endian).
//!
//! Only what security checks read: the CodeDirectory's identifier, team id, flags
//! and hash type; the XML and DER entitlements; whether a CMS signature is present.

use crate::macho::LoadCommands;
use crate::reader::{cstr, slice, u32be};

const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xfade_0cc0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xfade_0c02;
const CSMAGIC_EMBEDDED_ENTITLEMENTS: u32 = 0xfade_7171;
const CSMAGIC_EMBEDDED_DER_ENTITLEMENTS: u32 = 0xfade_7172;
const CSMAGIC_BLOBWRAPPER: u32 = 0xfade_0b01;
const CSSLOT_CODEDIRECTORY: u32 = 0;
const CSSLOT_ALTERNATE_CODEDIRECTORIES: u32 = 0x1000;
const CSSLOT_SIGNATURESLOT: u32 = 0x10000;

#[derive(Debug, Clone, Default)]
pub struct CodeSignature {
    pub identifier: Option<String>,
    pub team_id: Option<String>,
    pub flags: u32,
    pub hash_type: u8,
    pub code_directory_version: u32,
    pub entitlements_xml: Option<String>,
    pub entitlements_der: Option<Vec<u8>>,
    /// A non-empty CMS blob (ad-hoc signatures have none or an empty one).
    pub has_cms_signature: bool,
    pub blob_types: Vec<u32>,
}

impl CodeSignature {
    pub fn hash_name(&self) -> &'static str {
        match self.hash_type {
            1 => "sha1",
            2 => "sha256",
            3 => "sha256-truncated",
            4 => "sha384",
            _ => "unknown",
        }
    }
    pub fn is_adhoc(&self) -> bool {
        self.flags & 0x2 != 0
    }
}

pub fn parse(b: &[u8], lc: &LoadCommands) -> Option<CodeSignature> {
    let cs = lc.code_signature?;
    let blob = slice(b, cs.off.into(), cs.size.into())?;
    if u32be(blob, 0)? != CSMAGIC_EMBEDDED_SIGNATURE {
        return None;
    }
    let length = (u32be(blob, 4)? as usize).min(blob.len());
    let blob = &blob[..length];
    let count = u32be(blob, 8)?.min(64);
    let mut out = CodeSignature::default();
    let mut primary_cd_seen = false;
    for i in 0..count as usize {
        let ty = u32be(blob, 12 + i * 8)?;
        let off = u32be(blob, 16 + i * 8)? as usize;
        out.blob_types.push(ty);
        let Some(magic) = u32be(blob, off) else { continue };
        let blen = (u32be(blob, off + 4).unwrap_or(0) as usize).min(blob.len().saturating_sub(off));
        let body = &blob[off..off + blen];
        match (ty, magic) {
            (CSSLOT_CODEDIRECTORY, CSMAGIC_CODEDIRECTORY) => {
                primary_cd_seen = true;
                parse_cd(body, &mut out);
            }
            (t, CSMAGIC_CODEDIRECTORY) if t >= CSSLOT_ALTERNATE_CODEDIRECTORIES && !primary_cd_seen => {
                parse_cd(body, &mut out);
            }
            (_, CSMAGIC_EMBEDDED_ENTITLEMENTS) => {
                out.entitlements_xml = body.get(8..).map(|x| String::from_utf8_lossy(x).into_owned());
            }
            (_, CSMAGIC_EMBEDDED_DER_ENTITLEMENTS) => out.entitlements_der = body.get(8..).map(<[u8]>::to_vec),
            (CSSLOT_SIGNATURESLOT, CSMAGIC_BLOBWRAPPER) => out.has_cms_signature = blen > 8,
            _ => {}
        }
    }
    Some(out)
}

fn parse_cd(cd: &[u8], out: &mut CodeSignature) {
    // CS_CodeDirectory: magic, length, version, flags, hashOffset, identOffset,
    // nSpecialSlots, nCodeSlots, codeLimit, hashSize(u8), hashType(u8), platform(u8),
    // pageSize(u8), spare2(u32), scatterOffset (>=0x20100), teamOffset (>=0x20200)
    out.code_directory_version = u32be(cd, 8).unwrap_or(0);
    out.flags = u32be(cd, 12).unwrap_or(0);
    let ident = u32be(cd, 20).unwrap_or(0) as usize;
    out.identifier = cstr(cd, ident, 4096).map(|s| String::from_utf8_lossy(s).into_owned());
    out.hash_type = cd.get(37).copied().unwrap_or(0);
    if out.code_directory_version >= 0x20200 {
        let team = u32be(cd, 48).unwrap_or(0) as usize;
        if team != 0 {
            out.team_id = cstr(cd, team, 256).map(|s| String::from_utf8_lossy(s).into_owned());
        }
    }
}
