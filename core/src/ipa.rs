//! IPA (zip) access without extracting: bundle discovery, path resolution, the
//! main executable, Mach-O target discovery, and parallel indexing of every
//! target. Follows the usual IPA bundle rules (Payload/<name>.app).

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rayon::prelude::*;

use crate::binary::MachOBinary;
use crate::error::{Error, Result};
use crate::macho::looks_like_macho;

pub const MAX_ENTRIES: usize = 1 << 20;
pub const MAX_ENTRY_BYTES: u64 = 2 << 30;
/// Never preallocate more than this from a size the archive merely declares.
const MAX_PREALLOC: u64 = 64 << 20;

#[derive(Clone)]
struct SharedBytes(Arc<memmap2::Mmap>);

impl AsRef<[u8]> for SharedBytes {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

type Archive = zip::ZipArchive<Cursor<SharedBytes>>;

pub struct IndexResult {
    pub relpath: String,
    pub ok: bool,
    pub error: Option<String>,
    pub elapsed_s: f64,
}

pub struct Ipa {
    archive: Archive,
    names: Vec<String>,
    name_set: HashSet<String>,
    pub bundle_root: String,
    pub alternate_roots: Vec<String>,
    // Locked with `unwrap_or_else(PoisonError::into_inner)`: every update is one
    // insert of a finished value, so a panic elsewhere cannot leave a map half
    // written, and it must not make every later lookup panic too.
    binaries: Mutex<HashMap<String, Arc<MachOBinary>>>,
    failures: Mutex<HashMap<String, String>>,
}

impl Ipa {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: read-only private map; see MachOBinary::open.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let archive = zip::ZipArchive::new(Cursor::new(SharedBytes(Arc::new(map))))
            .map_err(|e| Error::Zip(e.to_string()))?;
        if archive.len() > MAX_ENTRIES {
            return Err(Error::Limit(format!("{} zip entries", archive.len())));
        }
        let names: Vec<String> = archive
            .file_names()
            .map(|n| n.map(|n| n.into_owned()))
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| Error::Zip(e.to_string()))?;
        let name_set: HashSet<String> = names.iter().cloned().collect();
        // Duplicate entry names: different tools pick different copies, so the
        // archive's content is ambiguous. Refuse it.
        if name_set.len() != names.len() {
            return Err(Error::Zip("IPA contains duplicate zip entries".into()));
        }
        let mut roots: Vec<String> = names
            .iter()
            .filter_map(|n| {
                let rest = n.strip_prefix("Payload/")?;
                let first = rest.split('/').next()?;
                first.ends_with(".app").then(|| format!("Payload/{first}"))
            })
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        if roots.is_empty() {
            return Err(Error::NotFound("no app bundle (Payload/*.app) in IPA".into()));
        }
        roots.sort_by(|a, b| (a.matches('/').count(), a).cmp(&(b.matches('/').count(), b)));
        let bundle_root = roots.remove(0);
        Ok(Ipa {
            archive,
            names,
            name_set,
            bundle_root,
            alternate_roots: roots,
            binaries: Mutex::new(HashMap::new()),
            failures: Mutex::new(HashMap::new()),
        })
    }

    /// Resolve a bundle-relative, bundle-prefixed or IPA-root path to its zip name.
    pub fn zip_name(&self, rel: &str) -> Result<String> {
        let rel = rel.trim().trim_start_matches('/').replace('\\', "/");
        if rel.split('/').any(|seg| seg == "..") {
            return Err(Error::NotFound(format!("invalid path (no '..'): {rel:?}")));
        }
        if self.name_set.contains(&rel) {
            return Ok(rel);
        }
        let prefixed = format!("{}/{}", self.bundle_root, rel);
        if self.name_set.contains(&prefixed) {
            return Ok(prefixed);
        }
        Err(Error::NotFound(format!("{rel:?} is not in the IPA")))
    }

    /// Bundle-relative paths of every file (IPA-root files keep their zip name).
    pub fn files(&self) -> Vec<String> {
        let prefix = format!("{}/", self.bundle_root);
        self.names
            .iter()
            .filter(|n| !n.ends_with('/'))
            .filter_map(|n| match n.strip_prefix(&prefix) {
                Some(r) => Some(r.to_string()),
                None if !n.starts_with("Payload/") => Some(n.clone()),
                None => None,
            })
            .collect()
    }

    fn read_limited(&self, name: &str, limit: Option<u64>) -> Result<Vec<u8>> {
        let mut archive = self.archive.clone();
        let mut f = archive.by_name(name).map_err(|e| Error::Zip(format!("{name}: {e}")))?;
        let declared = f.size();
        if declared > MAX_ENTRY_BYTES {
            return Err(Error::Limit(format!("{name} declares {declared} bytes")));
        }
        let want = limit.map_or(declared, |l| l.min(declared));
        let mut buf = Vec::with_capacity(want.min(MAX_PREALLOC) as usize);
        (&mut f).take(want.clamp(1, MAX_ENTRY_BYTES)).read_to_end(&mut buf)?;
        if limit.is_none() && buf.len() as u64 != declared {
            return Err(Error::Zip(format!("{name}: size mismatch ({} != {declared})", buf.len())));
        }
        Ok(buf)
    }

    pub fn read(&self, rel: &str) -> Result<Vec<u8>> {
        let name = self.zip_name(rel)?;
        self.read_limited(&name, None)
    }

    fn is_macho(&self, rel: &str) -> bool {
        self.zip_name(rel)
            .and_then(|n| self.read_limited(&n, Some(4)))
            .is_ok_and(|h| looks_like_macho(&h))
    }

    pub fn plist(&self, rel: &str) -> Result<plist::Value> {
        let raw = self.read(rel)?;
        plist::Value::from_reader(Cursor::new(raw)).map_err(|e| Error::Malformed(format!("plist {rel}: {e}")))
    }

    pub fn main_executable(&self) -> Result<String> {
        let info = self.plist("Info.plist")?;
        let exe = info
            .as_dictionary()
            .and_then(|d| d.get("CFBundleExecutable"))
            .and_then(|v| v.as_string())
            .map(|s| s.trim().trim_start_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| Error::NotFound("Info.plist has no CFBundleExecutable".into()))?;
        if self.zip_name(&exe).is_ok() {
            return Ok(exe);
        }
        let bundle_name = self.bundle_root.rsplit('/').next().unwrap_or("").trim_end_matches(".app");
        let fallback = if exe.contains('/') { exe.clone() } else { format!("{bundle_name}/{exe}") };
        self.zip_name(&fallback)?;
        Ok(fallback)
    }

    /// Main executable, then Frameworks (*.dylib and framework binaries), then
    /// app-extension executables — in a fixed, documented order.
    pub fn macho_targets(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut add = |rel: String, out: &mut Vec<String>| {
            if !seen.contains(&rel) && self.is_macho(&rel) {
                seen.insert(rel.clone());
                out.push(rel);
            }
        };
        if let Ok(main) = self.main_executable() {
            add(main, &mut out);
        }
        let files = self.files();
        for rel in files.iter().filter(|r| r.starts_with("Frameworks/")) {
            let name = rel.rsplit('/').next().unwrap_or("");
            if rel.ends_with(".dylib") || (rel.contains(".framework/") && !name.contains('.')) {
                add(rel.clone(), &mut out);
            }
        }
        for rel in files.iter().filter(|r| r.starts_with("PlugIns/") && r.ends_with("/Info.plist") && r.contains(".appex/")) {
            let Ok(info) = self.plist(rel) else { continue };
            let Some(exe) = info.as_dictionary().and_then(|d| d.get("CFBundleExecutable")).and_then(|v| v.as_string()) else {
                continue;
            };
            let root = &rel[..rel.len() - "/Info.plist".len()];
            add(format!("{root}/{}", exe.trim().trim_start_matches('/')), &mut out);
        }
        out
    }

    /// The analysed binary at `rel`, built once and shared.
    pub fn binary(&self, rel: &str) -> Result<Arc<MachOBinary>> {
        let key = self.zip_name(rel)?;
        if let Some(b) = self.binaries.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key) {
            return Ok(b.clone());
        }
        if let Some(e) = self.failures.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key) {
            return Err(Error::Malformed(e.clone()));
        }
        let built = self.read_limited(&key, None).and_then(MachOBinary::from_bytes);
        match built {
            Ok(b) => {
                let b = Arc::new(b);
                // Another thread may have won the race; keep one copy.
                let mut map = self.binaries.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                Ok(map.entry(key).or_insert(b).clone())
            }
            Err(e) => {
                self.failures.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(key, e.to_string());
                Err(e)
            }
        }
    }

    /// Build and prewarm every listed target in parallel (all Mach-O targets when
    /// `targets` is None). Failures are reported per target, never raised.
    pub fn index_all(&self, targets: Option<Vec<String>>) -> Vec<IndexResult> {
        let targets = targets.unwrap_or_else(|| self.macho_targets());
        targets
            .par_iter()
            .map(|rel| {
                let t = Instant::now();
                let r = self.binary(rel).map(|b| b.prewarm());
                IndexResult {
                    relpath: rel.clone(),
                    ok: r.is_ok(),
                    error: r.err().map(|e| e.to_string()),
                    elapsed_s: t.elapsed().as_secs_f64(),
                }
            })
            .collect()
    }

    pub fn cached_binaries(&self) -> Vec<String> {
        let prefix = format!("{}/", self.bundle_root);
        let mut v: Vec<String> = self
            .binaries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .map(|k| k.strip_prefix(&prefix).unwrap_or(k).to_string())
            .collect();
        v.sort();
        v
    }
}
