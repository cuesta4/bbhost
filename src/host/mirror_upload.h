#pragma once

// Sparse-mirror residency and upload consumer for geometry (vertex and
// index data), implemented in buffer_shadow.cpp on top of the sparse
// backend (host/sparse_mirror.h) and the dirty tracker
// (host/mirror_tracking.h). It replaces the buffer shadow's per-chunk
// mirrors for eligible ranges - dynamic (repeatedly rewritten) ranges
// included, which the tracker hash-compares instead of sending to host
// memory for good - and leaves every other range to the shadow and the
// imports exactly as before. Off unless the sparse mirror is active
// (BBHOST_SPARSE_MIRROR=1 on a capable device) and the tracker is enabled
// (BBHOST_MIRROR_TRACK != 0); BBHOST_SPARSE_MIRROR_UPLOAD=0 turns this
// consumer off alone, whatever the backend and tracker do.
//
// All three functions run under the renderer lock (g.mu), like the rest
// of the shadow: mirror_read_locked records upload copies into the
// shadow's upload command buffer (submitted ahead of the recording's
// draws by the usual path), and the tracker serializes its own work.
//
// mirror_read_locked(va, bytes, out) makes [va, va+bytes) safe to read
// from device memory: the guest bytes are current in the sparse mirror
// (changed blocks uploaded through staging, baselines committed only
// for the copies that were recorded), every sparse page of the range
// is resident, and out is sparse_mirror::buffer() at the range's guest
// offset with avail = bytes. `va` may be the CPU direct view
// (0x100000000 + phys) or its GPU alias (0xff00000000 + phys); both
// canonicalize to the CPU address, which is what the mirror covers and
// what the tracker arms (plus the alias). It returns false - the
// caller serves the range its usual way - for anything it cannot
// serve safely: no sparse mirror or tracker, a range outside one
// readable direct-memory mapping or outside the mirror, a view that
// is neither the canonical CPU view nor its alias (the tracker would
// not watch it), a GX twin holding the range (its guest bytes are
// stale), a GPU write still to land on it or recorded over it in this
// recording, a GPU-owned page (see mirror_written_locked), a failed
// residency bind or staging allocation, or a run part (uploads are
// recorded in order only; a part's draw stops for the shadow instead).
//
// mirror_written_locked(va, bytes, by_gpu) is called from
// shadow_written_locked before its early exits, so it lands even when
// the buffer shadow itself is off. A CPU write invalidates the
// overlapping tracked pages (they replan whole at the next read); a
// GPU write marks them GPU-owned: the mirror never uploads over them
// and never serves them, so GPU-written data is neither overwritten
// nor read back stale through the mirror. GPU-owned is for good until
// mirror_forget_locked drops the track. Writes over ranges with no
// track cost one map lookup and nothing else (a later track starts
// unsynced and plans whole regardless).
//
// mirror_forget_locked(va, bytes) discards tracking and residency for
// the range (untrack, then sparse_mirror::retire): call it when the
// mapping at `va` changes - remapped, unmapped or replaced - so no
// baseline hash, watch or resident page survives onto new contents.
// bytes == UINT64_MAX forgets everything (all tracks untracked, the
// whole mirror retired); reserve it for teardown and load boundaries.
// Ranges are canonicalized as in mirror_read_locked, with the same
// CPU-canonical arithmetic as a fallback when the snapshot no longer
// maps `va` at all.
//
// Residency is managed here and nowhere else: evictions are detected
// lazily as !resident at the next read (hashes invalidated before
// ensure rebinds), which assumes sparse pages are bound and dropped
// through mirror_read_locked and mirror_forget_locked - a consumer
// that ensures or retires sparse pages directly can rebind a page
// with fresh contents under a still-clean baseline, unseen here.
// Within one recording an already-ensured subrange is served without
// re-collecting (the shadow's checked-once-per-recording semantics);
// mirror_written_locked between draws clears that memo.

#include <cstdint>

#include "host/gpu_internal.h"

namespace gpu {

bool mirror_read_locked(std::uint64_t va, std::uint64_t bytes, Located& out);
void mirror_written_locked(std::uint64_t va, std::uint64_t bytes, bool by_gpu);
void mirror_forget_locked(std::uint64_t va, std::uint64_t bytes);

}  // namespace gpu
