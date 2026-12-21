//! Instruction text for one function or address range (yaxpeax-arm), annotated
//! with what each recorded reference points at.

use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::InstDecoder;

use crate::binary::MachOBinary;

#[derive(Debug, Clone)]
pub struct Insn {
    pub addr: u64,
    pub bytes: u32,
    pub text: String,
    /// Targets this instruction references: (kind, address, description).
    pub refs: Vec<(String, u64, Option<String>)>,
}

pub const MAX_INSNS: usize = 1 << 16;

pub fn disassemble(bin: &MachOBinary, addr: u64, count: usize) -> Vec<Insn> {
    let count = count.min(MAX_INSNS);
    let Some(off) = bin.lc.vm_to_off(addr) else { return Vec::new() };
    if bin.lc.is_encrypted_offset(off) {
        return Vec::new();
    }
    let Some(sect) = bin.lc.section_at(addr) else { return Vec::new() };
    let avail = ((sect.addr + sect.size).saturating_sub(addr) / 4) as usize;
    let n = count.min(avail);
    let Some(code) = crate::reader::slice(bin.data(), off, (n * 4) as u64) else { return Vec::new() };
    let refs = bin.refs().from_range(addr, addr + (n as u64) * 4);
    let decoder = InstDecoder::default();
    let mut out = Vec::with_capacity(n);
    let mut ri = 0usize;
    for k in 0..n {
        let pc = addr + (k as u64) * 4;
        let word = &code[k * 4..k * 4 + 4];
        let mut reader = U8Reader::new(word);
        let text = match decoder.decode(&mut reader) {
            Ok(inst) => inst.to_string(),
            Err(_) => format!(".word {:#010x}", u32::from_le_bytes(word.try_into().unwrap())),
        };
        let mut these = Vec::new();
        while ri < refs.len() && refs[ri].from < pc {
            ri += 1;
        }
        while ri < refs.len() && refs[ri].from == pc {
            let r = refs[ri];
            these.push((r.kind.as_str().to_string(), r.to, bin.describe(r.to).label()));
            ri += 1;
        }
        out.push(Insn { addr: pc, bytes: u32::from_le_bytes(word.try_into().unwrap()), text, refs: these });
    }
    out
}

/// Plain-text listing, one instruction per line, with `; ->` annotations.
pub fn render(insns: &[Insn]) -> String {
    let mut s = String::new();
    for i in insns {
        s.push_str(&format!("0x{:08x}  {}", i.addr, i.text));
        for (kind, to, label) in &i.refs {
            match label {
                Some(l) => {
                    let l: String = l.chars().take(80).collect();
                    s.push_str(&format!("  ; {kind} 0x{to:x} {l:?}"));
                }
                None => s.push_str(&format!("  ; {kind} 0x{to:x}")),
            }
        }
        s.push('\n');
    }
    s
}
