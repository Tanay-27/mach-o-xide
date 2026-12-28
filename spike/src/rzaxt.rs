//! Our `axtj` for scripts/axt_compare.py.
//!
//!   spike rzaxt <macho> [out.json]  hex addresses on stdin (none: every
//!       import stub and function start); writes
//!       `{"axtj": {addr: [{from,to,type}]}, "build_s", "query_us", "refs",
//!         "memory_bytes", "instructions"}`
//!   spike rzaxtinsn <macho>         hex addresses on stdin; prints
//!       `addr<TAB>section (`*` = code)<TAB>word<TAB>text<TAB>regs` where `regs` lists the
//!       register values our analysis knows before that instruction
//!       (`x8=0x…,x19=0x…`, or `-` outside analysed code)

use std::io::Read;
use std::time::Instant;

use machoxide_core::MachOBinary;
use machoxide_core::rizin::axt;
use serde_json::{Value, json};
use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::InstDecoder;

fn addrs_from_stdin() -> Result<Vec<u64>, String> {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).map_err(|e| e.to_string())?;
    Ok(s.split_whitespace().filter_map(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok()).collect())
}

pub fn run(path: &str, out: Option<&str>) -> Result<(), String> {
    let mut addrs = addrs_from_stdin()?;
    let b = MachOBinary::open(path).map_err(|e| e.to_string())?;
    if addrs.is_empty() {
        // No addresses given: every import stub and function start (timing).
        addrs = b.imports.iter().filter_map(|i| i.stub).chain(b.functions.iter().map(|f| f.addr)).collect();
    }
    let t = Instant::now();
    let table = b.rz_xrefs();
    let build_s = t.elapsed().as_secs_f64();
    // The computed branches' references come from the function analysis.
    let t = Instant::now();
    let _ = b.rz_functions();
    let functions_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut map = serde_json::Map::new();
    for &a in &addrs {
        let v: Vec<Value> = axt::axtj(&b, a).iter().map(|x| json!({"from": x.from, "to": x.to, "type": x.kind})).collect();
        map.insert(format!("{a:#x}"), Value::Array(v));
    }
    let query_s = t.elapsed().as_secs_f64();
    let doc = json!({
        "binary": path,
        "axtj": map,
        "build_s": build_s,
        "functions_s": functions_s,
        "query_us": if addrs.is_empty() { 0.0 } else { query_s * 1e6 / addrs.len() as f64 },
        "refs": table.len(),
        "instructions": table.instructions,
        "memory_bytes": table.memory_bytes(),
        "sections": b.lc.sections.iter().map(|s| json!({
            "name": s.full_name(), "addr": s.addr, "size": s.size, "zerofill": s.is_zerofill(), "code": s.has_code(),
        })).collect::<Vec<_>>(),
    });
    let text = doc.to_string();
    match out {
        Some(p) => std::fs::write(p, text).map_err(|e| e.to_string()),
        None => {
            println!("{text}");
            Ok(())
        }
    }
}

pub fn insn(path: &str) -> Result<(), String> {
    let addrs = addrs_from_stdin()?;
    let b = MachOBinary::open(path).map_err(|e| e.to_string())?;
    let img = b.image();
    let dec = InstDecoder::default();
    let regs = axt::registers_at(&b, &addrs);
    for (&a, regs) in addrs.iter().zip(regs) {
        let sect = b
            .lc
            .section_at(a)
            .map(|s| if s.has_code() { format!("{}*", s.full_name()) } else { s.full_name() })
            .unwrap_or_else(|| "-".into());
        let (word, text) = match img.u32_at(a) {
            Some(w) => {
                let bytes = w.to_le_bytes();
                let mut r = U8Reader::new(&bytes);
                let t = dec.decode(&mut r).map(|i| i.to_string()).unwrap_or_else(|_| "invalid".into());
                (format!("{w:08x}"), t)
            }
            None => ("-".into(), "-".into()),
        };
        let regs = match regs {
            Some(rs) => rs
                .iter()
                .enumerate()
                .filter_map(|(i, v)| v.map(|v| format!("x{i}={v:#x}")))
                .collect::<Vec<_>>()
                .join(","),
            None => "-".into(),
        };
        println!("{a:#x}\t{sect}\t{word}\t{text}\t{regs}");
    }
    Ok(())
}

/// `spike rzaxtptr <macho>`: hex addresses on stdin; prints
/// `addr<TAB>pointer<TAB>u32` (the slot decoded as a pointer, and its first
/// four bytes; `-` where unreadable).
pub fn ptr(path: &str) -> Result<(), String> {
    let addrs = addrs_from_stdin()?;
    let b = MachOBinary::open(path).map_err(|e| e.to_string())?;
    let img = b.image();
    for a in addrs {
        let p = match img.ptr_at(a) {
            Some(machoxide_core::symbols::PtrTarget::Addr(v)) => format!("{:#x}", v & 0x00ff_ffff_ffff_ffff),
            _ => "-".into(),
        };
        let w = img.u32_at(a).map(|w| format!("{w:#x}")).unwrap_or_else(|| "-".into());
        println!("{a:#x}\t{p}\t{w}");
    }
    Ok(())
}
