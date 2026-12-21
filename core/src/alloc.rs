//! Returning freed build memory to the OS.
//!
//! Each index build allocates scratch space (scan arenas, sort buffers, per-thread
//! partial results) about as large as the index it keeps, then frees it. On Linux
//! with glibc, freed memory stays in malloc's arenas: rayon workers each get their
//! own arena, and arenas give memory back only from the top, so after a build most
//! of the scratch stays resident. `malloc_trim(0)` hands the free pages of every
//! arena back (`madvise(MADV_DONTNEED)`), which is what keeps resident memory close
//! to what the indexes actually hold. Elsewhere (macOS, musl) this is a no-op.

/// Give memory freed by a finished build back to the OS (glibc only).
#[inline]
pub(crate) fn release_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: malloc_trim takes no pointers and only touches allocator-internal
    // state under each arena's own lock, so it is safe to call from any thread at
    // any time, concurrently with other allocations. A pad of 0 keeps nothing
    // extra at the top of the heap. The return value (whether memory was
    // released) needs no handling.
    unsafe {
        libc::malloc_trim(0);
    }
}
