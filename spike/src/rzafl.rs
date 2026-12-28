//! `spike rzafl <macho> [<out.json>] [<hex addr>,…]`: our `aflj` as JSON
//! (`{"aflj": [...], "afij": {addr: [...]}, "sections": [...], "seconds": s}`)
//! for scripts/afl_compare.py. The optional address list asks for `afij`
//! at each address (comma-separated, or `-` for whitespace-separated on
//! stdin), timed per address in `afij_us`.

use std::time::Instant;

use machoxide_core::MachOBinary;
use machoxide_core::rizin::functions::{self, RzFunction};
use serde_json::{Value, json};

fn record(f: &RzFunction) -> Value {
    json!({
        "offset": f.offset,
        "name": f.name,
        "size": f.size,
        "realsz": f.realsz,
        "noreturn": f.noreturn,
        "cc": f.cc,
        "loops": f.loops,
        "bits": f.bits,
        "type": f.type_,
        "nbbs": f.nbbs,
        "edges": f.edges,
        "ebbs": f.ebbs,
        "nargs": f.nargs,
        "signature": f.signature,
        "minbound": f.minbound,
        "maxbound": f.maxbound,
    })
}

pub fn run(path: &str, out: Option<&str>, addrs: Option<&str>) -> Result<(), String> {
    let b = MachOBinary::open(path).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let table = b.rz_functions();
    let seconds = t.elapsed().as_secs_f64();
    let list: Vec<Value> = (0..table.len()).map(|i| record(&table.get(i))).collect();
    let mut afij = serde_json::Map::new();
    let mut afij_us = serde_json::Map::new();
    // `-` reads the addresses from stdin instead (whitespace-separated).
    let listed = match addrs {
        Some("-") => {
            let mut s = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).map_err(|e| e.to_string())?;
            s
        }
        a => a.unwrap_or("").replace(',', " "),
    };
    for a in listed.split_whitespace() {
        let addr = u64::from_str_radix(a.trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
        let t = Instant::now();
        let found = functions::afij(&b, addr);
        afij_us.insert(format!("{addr:#x}"), json!(t.elapsed().as_secs_f64() * 1e6));
        let v: Vec<Value> = found.iter().map(record).collect();
        afij.insert(format!("{addr:#x}"), Value::Array(v));
    }
    let sections: Vec<Value> = b
        .lc
        .sections
        .iter()
        .map(|s| json!({"name": s.full_name(), "addr": s.addr, "size": s.size, "code": s.has_code()}))
        .collect();
    let doc = json!({
        "binary": path,
        "aflj": list,
        "afij": afij,
        "afij_us": afij_us,
        "sections": sections,
        "seconds": seconds,
        "memory_bytes": table.memory_bytes(),
    });
    let text = doc.to_string();
    match out {
        Some(p) => std::fs::write(p, text).map_err(|e| e.to_string())?,
        None => println!("{text}"),
    }
    eprintln!("{} functions in {seconds:.3}s", table.len());
    Ok(())
}

/// `spike rzafb <macho> <hex addr>`: the blocks of the function there.
pub fn blocks(path: &str, addr: &str) -> Result<(), String> {
    let b = MachOBinary::open(path).map_err(|e| e.to_string())?;
    let addr = u64::from_str_radix(addr.trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
    let hex = |v: u64| if v == u64::MAX { "-".to_string() } else { format!("{v:#x}") };
    for (a, size, jump, fail) in functions::afbj(&b, addr) {
        println!("{a:#x} {size} jump {} fail {}", hex(jump), hex(fail));
    }
    Ok(())
}

/// `spike rzafltime <macho>`: build the table, materialise `aflj` and run a
/// few lookups, printing the timings (no JSON, for memory measurements).
pub fn time(path: &str) -> Result<(), String> {
    let b = MachOBinary::open(path).map_err(|e| e.to_string())?;
    let opened = footprint();
    let t = Instant::now();
    let table = b.rz_functions();
    let build = t.elapsed().as_secs_f64();
    let built = footprint();
    eprintln!(
        "footprint: open {} MB, after build {} MB, peak {} MB, table keeps {} MB",
        opened.0 >> 20,
        built.0 >> 20,
        built.1 >> 20,
        table.memory_bytes() >> 20
    );
    let t = Instant::now();
    let list = functions::aflj(&b);
    let materialise = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mid = list.get(list.len() / 2).map_or(0, |f| f.offset + 4);
    let covering = table.covering(mid);
    let named = table.named("entry0").len();
    let found = table.search_ci("init").len();
    let afij = functions::afij(&b, mid).len();
    let queries = t.elapsed().as_secs_f64();
    println!(
        "{} functions: build {build:.3}s, aflj {materialise:.3}s, queries {queries:.3}s \
         (covering {covering:?}, entry0 x{named}, 'init' x{found}, afij x{afij}), table {} MB",
        table.len(),
        table.memory_bytes() >> 20
    );
    Ok(())
}

/// This process's physical footprint and its peak so far, in bytes, as
/// `vmmap --summary` reports them (macOS; zeros elsewhere).
fn footprint() -> (u64, u64) {
    let out = std::process::Command::new("/usr/bin/vmmap")
        .arg("--summary")
        .arg(std::process::id().to_string())
        .output();
    let Ok(out) = out else { return (0, 0) };
    let text = String::from_utf8_lossy(&out.stdout);
    let value = |key: &str| {
        text.lines().find_map(|l| l.strip_prefix(key)).map_or(0, |v| {
            let v = v.trim();
            let (num, unit) = v.split_at(v.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(v.len()));
            let n: f64 = num.trim().parse().unwrap_or(0.0);
            let scale = match unit.trim() {
                "K" => 1u64 << 10,
                "M" => 1 << 20,
                "G" => 1 << 30,
                _ => 1,
            };
            (n * scale as f64) as u64
        })
    };
    (value("Physical footprint:"), value("Physical footprint (peak):"))
}

/// `spike rzdem <cxx|objc>`: demangle the names on stdin, one per line, as
/// Rizin would for that language (`\x01` when it leaves a name alone).
pub fn demangle(lang: &str) -> Result<(), String> {
    use machoxide_core::rizin::demangle::Language;
    use std::io::{BufRead, Write};
    let lang = match lang {
        "cxx" => Language::Cxx,
        "objc" => Language::ObjC,
        _ => return Err(format!("unknown language {lang}")),
    };
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let d = lang.demangle(&line).unwrap_or_else(|| "\u{1}".into());
        writeln!(out, "{d}").map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// `spike rzaa <macho> [<out.json> | -] [<hex addr>,… | -]`: the `aa`-only
/// profile's `aflj`, and `afbj` at each listed address, as JSON
/// (`{"aflj": [...], "afbj": {addr: [...]}, "seconds": s}`) for
/// scripts/aa_compare.py.
pub fn aa(path: &str, out: Option<&str>, addrs: Option<&str>) -> Result<(), String> {
    use functions::Profile;
    let b = MachOBinary::open(path).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let table = b.rz_functions_profile(Profile::Aa);
    let seconds = t.elapsed().as_secs_f64();
    let list: Vec<Value> = (0..table.len()).map(|i| record(&table.get(i))).collect();
    let listed = match addrs {
        Some("-") => {
            let mut s = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).map_err(|e| e.to_string())?;
            s
        }
        a => a.unwrap_or("").replace(',', " "),
    };
    let mut afbj = serde_json::Map::new();
    for a in listed.split_whitespace() {
        let addr = u64::from_str_radix(a.trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
        let v: Vec<Value> = functions::afbj_profile(&b, Profile::Aa, addr).iter().map(block_record).collect();
        afbj.insert(format!("{addr:#x}"), Value::Array(v));
    }
    let sections: Vec<Value> = b
        .lc
        .sections
        .iter()
        .map(|s| json!({"name": s.full_name(), "addr": s.addr, "size": s.size, "code": s.has_code()}))
        .collect();
    let doc = json!({"binary": path, "aflj": list, "afbj": afbj, "sections": sections, "seconds": seconds});
    let text = doc.to_string();
    match out.filter(|&p| p != "-") {
        Some(p) => std::fs::write(p, text).map_err(|e| e.to_string())?,
        None => println!("{text}"),
    }
    eprintln!("{} functions in {seconds:.3}s", table.len());
    Ok(())
}

/// One `afbj` record, keys as Rizin prints them.
pub fn block_record(b: &functions::RzBlock) -> Value {
    let mut m = serde_json::Map::new();
    if let Some(j) = b.jump {
        m.insert("jump".into(), json!(j));
    }
    if let Some(f) = b.fail {
        m.insert("fail".into(), json!(f));
    }
    m.insert("opaddr".into(), json!(b.addr));
    m.insert("addr".into(), json!(b.addr));
    m.insert("size".into(), json!(b.size));
    m.insert("inputs".into(), json!(b.inputs));
    m.insert("outputs".into(), json!(b.outputs));
    m.insert("ninstr".into(), json!(b.ninstr));
    m.insert("traced".into(), json!(false));
    Value::Object(m)
}
