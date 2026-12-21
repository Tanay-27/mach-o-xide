//! `spike rzpdf <macho> [out.json] [xrefs]`: hex addresses on stdin; our
//! `pdfj` at each (`{"pdfj": {"0x…": {...} | null}, "query_us": {...}}`) for
//! scripts/pdf_compare.py. `xrefs` also fills `xrefs_to` (builds the
//! cross-reference table first).
//!
//! `spike rzpdf-words <words.bin> <base hex> <out.jsonl>`: one op per
//! little-endian word, the i-th at `base + 4*i`, as JSON lines (for diffing
//! against Rizin's `pDj` over the same bytes).

use std::io::{Read, Write};
use std::time::Instant;

use machoxide_core::MachOBinary;

use machoxide_core::rizin::pdf::{self, RzPdf, RzPdfOp};
use serde_json::{Map, Value, json};

pub fn op_json(o: &RzPdfOp) -> Value {
    if o.invalid {
        return json!({"offset": o.offset, "size": 1, "bytes": o.bytes, "opcode": "invalid"});
    }
    let mut m = Map::new();
    m.insert("offset".into(), json!(o.offset));
    if let Some(p) = o.ptr {
        m.insert("ptr".into(), json!(p));
    }
    if let Some(v) = o.val {
        m.insert("val".into(), json!(v));
    }
    m.insert("refptr".into(), json!(o.refptr));
    m.insert("fcn_addr".into(), json!(o.fcn_addr));
    m.insert("fcn_last".into(), json!(o.fcn_last));
    m.insert("size".into(), json!(o.size));
    m.insert("opcode".into(), json!(o.opcode));
    m.insert("disasm".into(), json!(o.opcode));
    m.insert("bytes".into(), json!(o.bytes));
    m.insert("family".into(), json!(o.family));
    m.insert("type".into(), json!(o.kind));
    m.insert("reloc".into(), json!(false));
    m.insert("type_num".into(), json!(o.type_num));
    m.insert("type2_num".into(), json!(0));
    if let Some(j) = o.jump {
        m.insert("jump".into(), json!(j));
        if let Some(f) = o.fail {
            m.insert("fail".into(), json!(f));
        }
    }
    if !o.xrefs_to.is_empty() {
        let v: Vec<Value> = o.xrefs_to.iter().map(|x| json!({"addr": x.from, "type": x.kind})).collect();
        m.insert("xrefs_to".into(), Value::Array(v));
    }
    Value::Object(m)
}

pub fn pdf_json(p: &RzPdf) -> Value {
    json!({"name": p.name, "size": p.size, "addr": p.addr, "ops": p.ops.iter().map(op_json).collect::<Vec<_>>()})
}

pub fn run(path: &str, out: Option<&str>, xrefs: bool) -> Result<(), String> {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).map_err(|e| e.to_string())?;
    let addrs: Vec<u64> = s.split_whitespace().filter_map(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok()).collect();
    let b = MachOBinary::open(path).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let _ = b.rz_functions();
    if xrefs {
        let _ = b.rz_xrefs();
    }
    let build_s = t.elapsed().as_secs_f64();
    let mut map = Map::new();
    let mut times = Map::new();
    for &a in &addrs {
        let t = Instant::now();
        let p = pdf::pdfj(&b, a, xrefs);
        times.insert(format!("{a:#x}"), json!(t.elapsed().as_secs_f64() * 1e6));
        map.insert(format!("{a:#x}"), p.as_ref().map_or(Value::Null, pdf_json));
    }
    let doc = json!({"binary": path, "pdfj": map, "build_s": build_s, "query_us": times});
    let text = doc.to_string();
    match out {
        Some(p) => std::fs::write(p, text).map_err(|e| e.to_string()),
        None => {
            println!("{text}");
            Ok(())
        }
    }
}

pub fn words(path: &str, base: &str, out: &str) -> Result<(), String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let base = u64::from_str_radix(base.trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).map_err(|e| e.to_string())?);
    for (i, w) in data.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        let o = pdf::op_for_word(word, base + 4 * i as u64);
        writeln!(f, "{}", op_json(&o)).map_err(|e| e.to_string())?;
    }
    Ok(())
}
