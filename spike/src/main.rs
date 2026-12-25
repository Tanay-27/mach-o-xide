//! spike: development CLI for stats, timing and spot queries.
//!
//!   spike stats <macho>                 index one binary and print counts/timings
//!   spike ipa <ipa> [threads]           index every Mach-O target in an IPA
//!   spike strx <macho> <substring>      code references to matching strings
//!   spike dis <macho> <hex addr> [n]    annotated disassembly
//!   spike rzafl <macho> [out.json] [a,b] Rizin-style aflj (+ afij at hex addrs) as JSON
//!   spike rzaxt <macho> [out.json]      Rizin-style axtj at hex addrs on stdin (rzaxt.rs)
//!   spike rzaa <macho> [out] [a,b]      the aa-only profile's aflj (+ afbj at hex addrs) as JSON

mod rzafl;
mod rzaxt;
mod rzpdf;

use std::time::Instant;

use machoxide_core::{Ipa, MachOBinary, disasm};

fn usage() -> ! {
    eprintln!("usage: spike stats <macho> | ipa <ipa> [threads] | strx <macho> <substring> | icj <macho> | dis <macho> <addr> [n] | rzaa <macho> [out] [addrs] | fuzz <macho> <iterations> [seed]");
    std::process::exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("stats") if args.len() == 2 => stats(&args[1]),
        Some("ipa") if args.len() >= 2 => ipa(&args[1], args.get(2).and_then(|t| t.parse().ok())),
        Some("strx") if args.len() == 3 => strx(&args[1], &args[2]),
        Some("izz") if args.len() == 2 => {
            let data = std::fs::read(&args[1]).unwrap_or_else(|e| die(e));
            let b = MachOBinary::from_bytes(data).unwrap_or_else(|e| die(e));
            let t = Instant::now();
            let par = machoxide_core::rizin::izz::scan(b.data(), None);
            let tp = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let seq = machoxide_core::rizin::izz::scan_sequential(b.data());
            let ts = t.elapsed().as_secs_f64();
            println!("strings {} parallel {tp:.2}s sequential {ts:.2}s identical {}", par.len(), par == seq);
        }
        Some("icj") if args.len() == 2 => {
            let b = MachOBinary::open(&args[1]).unwrap_or_else(|e| die(e));
            let t = Instant::now();
            let classes = machoxide_core::rizin::classes::icj(&b);
            let methods: usize = classes.iter().map(|c| c.methods.len()).sum();
            let fields: usize = classes.iter().map(|c| c.fields.len()).sum();
            println!(
                "classes {} methods {methods} fields {fields} in {:.3}s",
                classes.len(),
                t.elapsed().as_secs_f64()
            );
        }
        Some("rzafl") if (2..=4).contains(&args.len()) => {
            rzafl::run(&args[1], args.get(2).map(String::as_str), args.get(3).map(String::as_str)).unwrap_or_else(|e| die(e))
        }
        Some("rzaa") if (2..=4).contains(&args.len()) => {
            rzafl::aa(&args[1], args.get(2).map(String::as_str), args.get(3).map(String::as_str)).unwrap_or_else(|e| die(e))
        }
        Some("rzafb") if args.len() == 3 => rzafl::blocks(&args[1], &args[2]).unwrap_or_else(|e| die(e)),
        Some("rzaxt") if (2..=3).contains(&args.len()) => rzaxt::run(&args[1], args.get(2).map(String::as_str)).unwrap_or_else(|e| die(e)),
        Some("rzaxtptr") if args.len() == 2 => rzaxt::ptr(&args[1]).unwrap_or_else(|e| die(e)),
        Some("rzaxtinsn") if args.len() == 2 => rzaxt::insn(&args[1]).unwrap_or_else(|e| die(e)),
        Some("rzpdf") if (2..=4).contains(&args.len()) => {
            rzpdf::run(&args[1], args.get(2).map(String::as_str), args.get(3).is_some_and(|a| a == "xrefs")).unwrap_or_else(|e| die(e))
        }
        Some("rzpdf-words") if args.len() == 4 => rzpdf::words(&args[1], &args[2], &args[3]).unwrap_or_else(|e| die(e)),
        Some("rzemudeps") if args.len() == 2 => {
            let b = MachOBinary::open(&args[1]).unwrap_or_else(|e| die(e));
            for (f, p, t, m) in machoxide_core::rizin::functions::emulated_deps(&b) {
                println!("{f:#x} {p:#x} {t:#x} {m:#x}");
            }
        }
        Some("rzemu") if args.len() == 2 => {
            let b = MachOBinary::open(&args[1]).unwrap_or_else(|e| die(e));
            for (f, p, t) in machoxide_core::rizin::functions::emulated_jumps(&b) {
                println!("{f:#x} {p:#x} {t:#x}");
            }
        }
        Some("rzemutrace") if args.len() == 3 => {
            let b = MachOBinary::open(&args[1]).unwrap_or_else(|e| die(e));
            for a in args[2].split(',') {
                let addr = u64::from_str_radix(a.trim_start_matches("0x"), 16).unwrap_or_else(|_| usage());
                for (p, x) in machoxide_core::rizin::functions::emulated_accesses(&b, addr) {
                    println!("{addr:#x} {p:#x} {x:#x}");
                }
            }
        }
        Some("rzafltime") if args.len() == 2 => rzafl::time(&args[1]).unwrap_or_else(|e| die(e)),
        Some("rzdem") if args.len() == 2 => rzafl::demangle(&args[1]).unwrap_or_else(|e| die(e)),
        Some("check") if args.len() == 2 => {
            let data = std::fs::read(&args[1]).unwrap_or_else(|e| die(e));
            match exercise(data, true) {
                Ok(()) => println!("ok"),
                Err(e) => println!("err: {e}"),
            }
        }
        Some("fuzz") if args.len() >= 3 => fuzz(&args[1], args[2].parse().unwrap_or_else(|_| usage()), args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1)),
        Some("dis") if args.len() >= 3 => {
            let addr = u64::from_str_radix(args[2].trim_start_matches("0x"), 16).unwrap_or_else(|_| usage());
            let n = args.get(3).and_then(|n| n.parse().ok()).unwrap_or(32);
            let b = MachOBinary::open(&args[1]).unwrap_or_else(|e| die(e));
            print!("{}", disasm::render(&disasm::disassemble(&b, addr, n)));
        }
        _ => usage(),
    }
}

fn die(e: impl std::fmt::Display) -> ! {
    eprintln!("error: {e}");
    std::process::exit(1)
}

fn stats(path: &str) {
    let t = Instant::now();
    let b = MachOBinary::open(path).unwrap_or_else(|e| die(e));
    let t_open = t.elapsed();
    let refs = b.refs().len();
    let t_refs = t.elapsed();
    let cc = b.complexities();
    let t_cc = t.elapsed();
    let methods: usize = b.objc.iter().map(|c| c.instance_methods.len() + c.class_methods.len()).sum();
    let named = b.functions.iter().filter(|f| f.name.is_some()).count();
    println!("slices        {:?}", b.slices.iter().map(|s| s.arch_name()).collect::<Vec<_>>());
    println!("pie           {}  encrypted {}  chained_fixups {}", b.lc.header.pie(), b.lc.encrypted(), b.uses_chained_fixups());
    println!("dylibs        {}", b.lc.dylibs.len());
    println!("symbols       {}", b.symbols.len());
    println!("imports       {}", b.imports.len());
    println!("objc classes  {}  methods {}", b.objc.len(), methods);
    println!("strings       {}", b.strings.len());
    println!("functions     {}  named {}", b.functions.len(), named);
    println!("instructions  {}", b.refs().instructions);
    println!("refs          {}", refs);
    println!("max cc        {}", cc.iter().max().copied().unwrap_or(0));
    if let Some(cs) = &b.code_signature {
        println!("codesign      id={:?} team={:?} hash={} entitlements={}", cs.identifier, cs.team_id, cs.hash_name(), cs.entitlements_xml.is_some());
    }
    println!("index memory  {:.1} MB (excl. file bytes)", b.memory_estimate() as f64 / 1e6);
    println!(
        "timing        open {:.3}s  refs {:.3}s  cc {:.3}s",
        t_open.as_secs_f64(),
        (t_refs - t_open).as_secs_f64(),
        (t_cc - t_refs).as_secs_f64()
    );
}

fn ipa(path: &str, threads: Option<usize>) {
    if let Some(n) = threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().ok();
    }
    let t = Instant::now();
    let ipa = Ipa::open(path).unwrap_or_else(|e| die(e));
    let targets = ipa.macho_targets();
    let t_targets = t.elapsed();
    let results = ipa.index_all(Some(targets.clone()));
    let total = t.elapsed();
    let failed: Vec<_> = results.iter().filter(|r| !r.ok).collect();
    let mut slowest: Vec<_> = results.iter().collect();
    slowest.sort_by(|a, b| b.elapsed_s.total_cmp(&a.elapsed_s));
    println!("bundle        {}", ipa.bundle_root);
    println!("targets       {} (listed in {:.3}s)", targets.len(), t_targets.as_secs_f64());
    println!("indexed       {} ok, {} failed, total {:.2}s", results.len() - failed.len(), failed.len(), total.as_secs_f64());
    for r in slowest.iter().take(5) {
        println!("  {:7.3}s  {}", r.elapsed_s, r.relpath);
    }
    for r in failed.iter().take(10) {
        println!("  FAILED {}: {}", r.relpath, r.error.as_deref().unwrap_or(""));
    }
}

fn strx(path: &str, needle: &str) {
    let b = MachOBinary::open(path).unwrap_or_else(|e| die(e));
    let lower = needle.to_lowercase();
    let mut shown = 0;
    for s in &b.strings {
        let text = b.string_text(s);
        if !text.to_lowercase().contains(&lower) {
            continue;
        }
        let xs = b.string_xrefs(s);
        println!("{:#x} [{}] {:?}: {} refs", s.vaddr, b.section_name(s.section), text.chars().take(80).collect::<String>(), xs.len());
        for x in xs.iter().take(8) {
            let f = x.function.and_then(|a| b.function_at(a)).map(|f| b.function_name(f)).unwrap_or_default();
            println!("    from {:#x} {:8} in {}", x.from, x.kind.as_str(), f);
        }
        shown += 1;
        if shown >= 30 {
            break;
        }
    }
}

/// Mutation fuzzing: flip bytes (biased toward headers, load commands and
/// __LINKEDIT), truncate, and splice; then build, prewarm and query. Any panic is
/// a bug: hostile input must only ever produce `Err`.
fn fuzz(path: &str, iterations: u64, seed: u64) {
    let original = std::fs::read(path).unwrap_or_else(|e| die(e));
    let base = MachOBinary::from_bytes(original.clone()).unwrap_or_else(|e| die(e));
    let linkedit = base.lc.segments.iter().find(|s| s.name == "__LINKEDIT").map(|s| (s.fileoff as usize, s.filesize as usize));
    let cmds_end = 32 + base.lc.header.sizeofcmds as usize;
    drop(base);
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    std::panic::set_hook(Box::new(|_| {}));
    let (mut ok, mut errs, mut panics, mut slowest) = (0u64, 0u64, 0u64, 0.0f64);
    for it in 0..iterations {
        let mut data = original.clone();
        let flips = 1 + rnd() % 16;
        for _ in 0..flips {
            let region = rnd() % 4;
            let pos = match (region, linkedit) {
                (0, _) => (rnd() as usize) % cmds_end.min(data.len()),
                (1, Some((o, l))) if l > 0 => o + (rnd() as usize) % l,
                _ => (rnd() as usize) % data.len(),
            };
            if pos < data.len() {
                data[pos] = match rnd() % 4 {
                    0 => 0xff,
                    1 => 0,
                    _ => rnd() as u8,
                };
            }
        }
        if rnd() % 10 == 0 {
            let cut = (rnd() as usize) % data.len();
            data.truncate(cut);
        }
        if let Some(dump) = std::env::var("FUZZ_DUMP").ok().and_then(|v| v.parse::<u64>().ok()) {
            if dump == it {
                std::fs::write(format!("fuzz-{seed}-{it}.bin"), &data).unwrap_or_else(|e| die(e));
                println!("wrote fuzz-{seed}-{it}.bin");
                return;
            }
            continue;
        }
        if std::env::var_os("FUZZ_TRACE").is_some() {
            eprintln!("start {it}");
        }
        let t = Instant::now();
        let r = std::panic::catch_unwind(move || exercise(data, false));
        let el = t.elapsed().as_secs_f64();
        if el > 2.0 {
            eprintln!("SLOW iteration {it} seed {seed}: {el:.1}s");
        }
        slowest = slowest.max(el);
        match r {
            Ok(Ok(())) => ok += 1,
            Ok(Err(_)) => errs += 1,
            Err(p) => {
                panics += 1;
                let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                eprintln!("PANIC iteration {it} seed {seed}: {}", msg.unwrap_or_default());
            }
        }
    }
    println!("fuzz {iterations} iterations: ok {ok}, err {errs}, panics {panics}, slowest {slowest:.3}s");
    if panics > 0 {
        std::process::exit(1);
    }
}

/// Build, prewarm and query one input (the fuzz harness body).
fn exercise(data: Vec<u8>, verbose: bool) -> Result<(), machoxide_core::Error> {
    let t = Instant::now();
    let step = |name: &str| {
        if verbose {
            eprintln!("{:8.3}s {name}", t.elapsed().as_secs_f64());
        }
    };
    let b = MachOBinary::from_bytes(data)?;
    step("open");
    let _ = b.refs();
    step("refs");
    let _ = b.complexities();
    step("complexities");
    b.prewarm();
    step("prewarm");
    if let Some(f) = b.functions.first() {
        let _ = disasm::disassemble(&b, f.addr, 64);
        step("disassemble");
        let _ = b.callers(f.addr);
        step("callers");
    }
    if let Some(s) = b.strings.first() {
        let _ = b.string_xrefs(s);
        step("string_xrefs");
    }
    for imp in b.imports.iter().take(5) {
        let _ = b.import_xrefs(&imp.name);
    }
    step("import_xrefs");
    let _ = b.describe(b.lc.image_base() + 0x4000);
    step("describe");
    let _ = machoxide_core::rizin::classes::icj(&b);
    step("icj");
    let _ = machoxide_core::rizin::imports::iij(&b);
    step("rz_iij");
    let t2 = b.rz_strings();
    if !t2.is_empty() {
        let _ = t2.get(t2.len() - 1);
    }
    step("rz_strings");
    let _ = machoxide_core::rizin::functions::aflj(&b);
    let _ = machoxide_core::rizin::functions::afij(&b, b.lc.image_base() + 0x4000);
    step("rz_aflj");
    {
        use machoxide_core::rizin::functions::{Profile, afbj_profile, aflj_profile};
        let fns = aflj_profile(&b, Profile::Aa);
        for f in fns.iter().take(3) {
            let _ = afbj_profile(&b, Profile::Aa, f.offset);
        }
    }
    step("rz_aflj_aa");
    let _ = machoxide_core::rizin::axt::axtj(&b, b.lc.image_base() + 0x4000);
    if let Some(f) = b.functions.first() {
        let _ = machoxide_core::rizin::axt::axtj(&b, f.addr);
    }
    step("rz_axtj");
    for a in [b.lc.image_base() + 0x4000].into_iter().chain(b.functions.iter().take(3).map(|f| f.addr)) {
        let _ = machoxide_core::rizin::pdf::pdfj(&b, a, true);
    }
    step("rz_pdfj");
    Ok(())
}
