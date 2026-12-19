#pragma once

// CPU guest dirty tracking and incremental mirror-upload planning for
// device-local mirrors of guest data (the buffer shadow's pages and their
// successors). This is the planning half only: it decides which 512-byte
// blocks of a tracked guest range changed since the mirror was last known
// to hold them, stages those blocks into a caller-owned staging buffer,
// and records the new contents as the mirror's baseline only when the
// caller reports the upload of a span succeeded. Nothing here touches
// Vulkan; the caller uploads Plan::staging_bytes from the staging buffer
// it handed to stage().
//
// How a change is found, cheapest first:
//
//   - a 4 KiB page that is write-watch armed (core/write_watch, over the
//     CPU view and, when the range has one, its GPU alias) and synced is
//     skipped unless a fault or release stamped it since the last stage -
//     the common case, and the one that costs no reads of guest memory;
//   - a synced page that is dirty (or unarmed, or classified dynamic -
//     below) is narrowed by comparing a 64-bit hash of each of its eight
//     512-byte blocks against the baseline taken when the mirror last
//     held those bytes; only changed blocks are planned, and neighbouring
//     changed blocks - and unchanged gaps up to Options::coalesce_gap_bytes
//     - coalesce into one span;
//   - a page that is not synced (never staged, invalidated, its last stage
//     or upload failed, or GPU-owned stretches taken back) is planned
//     whole: the mirror does not hold its bytes, so an unchanged guest
//     page must still be copied.
//
// A page committed kDynamicUploads times within kDynamicWindowMs is data
// the game keeps rewriting (a ring of dynamic geometry): it is classified
// dynamic, its watches are disarmed, and collecting it from then on goes
// by hash comparison alone - no more write faults on it, and no more
// re-arming at stage. That is the buffer shadow's kMaxUploads window,
// applied per 4 KiB page. rearm() hands such pages back to the watches
// (a load's second chance). A page whose ranges cannot be armed at all is
// unarmed and hash-compared the same way: the hashes are the backstop the
// watch cannot be, as in the texture cache.
//
// Soundness under concurrent guest writes (guest threads never take this
// tracker's lock):
//
//   - collect() re-arms before hashing, stage() before a full initial copy, in
//     the write watch's own order, so a write during the copy faults and
//     stamps the page past the arming and the next collect rechecks it;
//   - the baseline hash is taken over the staged bytes (the copy and the
//     hash are fused), never over a separate read of guest memory, so a
//     copy torn by a racing write becomes the baseline for exactly the
//     bytes uploaded, and the settled guest bytes mismatch it at the next
//     collect and are uploaded again - never the reverse;
//   - a span whose stage or upload fails commits nothing: its blocks'
//     baseline hashes are discarded and its pages go unsynced, so the
//     next collect plans them whole however clean their watches look;
//   - invalidate(), remap(), mark_gpu_owned() and rearm() bump the track
//     generation, and stage()/commit() reject a plan from an older
//     generation (kStaleGeneration), so a plan made before a remap or a
//     GPU write over the range can never be staged or committed onto the
//     new contents. GPU-owned pages are never collected or staged at all.
//
// Synchronization: every method serializes on the tracker's mutex, which
// is held across the hash and copy work of collect()/stage(); host threads
// calling the tracker therefore exclude each other, while guest writes
// proceed throughout (see above). Keep at most one outstanding plan per
// track: collect() supersedes the previous plan, which then fails with
// kStaleGeneration at stage()/commit(). A Plan is not thread-safe to share
// between host threads; hand it over only between synchronized calls.
//
// Bounds (all compile-time, all enforced with a Status, never silently):
// kMaxTracks tracks, kMaxTrackBytes per track, kMaxTotalTrackedBytes in
// all, kMaxSpansPerPlan spans in one plan. Metadata is compact and
// per-track: one 64-bit baseline hash per 512-byte block (1.25% of the
// tracked bytes in hashes), one watch pair and state byte per 4 KiB page.
// Hashes are process-local (one CPU tier per process publishes them):
// never persisted, never compared across runs.
//
// The caller's contract: `host` is a readable view of the guest bytes at
// `va` for the track's whole life (the CPU direct view, or an import's
// mirror view); the tracker reads it in collect()/stage() and the caller
// must invalidate() or remap() before that view stops being readable or
// stops holding `va`'s bytes. `va` must be 4 KiB aligned. Call
// invalidate() for every range whose mapping changed, GPU DMA or copy
// wrote the mirror's copy, or the guest wrote through a view this tracker
// does not watch, and mark_gpu_owned() for pages the GPU owns (the mirror
// must never be read there). BBHOST_MIRROR_TRACK=0 disables the tracker
// (track_range returns kDisabled; bind from host memory, as the shadow
// does with BBHOST_BUFFER_SHADOW=0).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace mirror_tracking {

inline constexpr std::size_t kBlockBytes = 512;
inline constexpr std::size_t kPageBytes = 4096;
inline constexpr std::uint32_t kBlocksPerPage = 8;
inline constexpr std::size_t kMaxTrackBytes = 64ull << 20;
inline constexpr std::size_t kMaxTotalTrackedBytes = 512ull << 20;
inline constexpr std::uint32_t kMaxTracks = kMaxTotalTrackedBytes / (64u << 10);
inline constexpr std::uint32_t kMaxSpansPerPlan = 2048;
// Changed blocks closer than this upload as one span (the gap blocks are
// staged and hashed too): one upload call instead of two, at the price of
// copying at most this many unchanged bytes.
inline constexpr std::uint32_t kDefaultCoalesceGapBytes = 4096;
// Dynamic classification, the buffer shadow's window: this many committed
// uploads of one 4 KiB page within the window goes dynamic.
inline constexpr std::uint32_t kDynamicUploads = 4;
inline constexpr std::uint64_t kDynamicWindowMs = 8000;
// Parallel collect hashing / stage copying only pays above these sizes;
// below them the work runs inline on the caller's thread.
inline constexpr std::uint32_t kParallelMinBlocks = 8192;
inline constexpr std::size_t kParallelMinStageBytes = 4ull << 20;
inline constexpr unsigned kMaxWorkers = 8;

enum class Status : int {
    kOk = 0,
    kTruncated,         // collect: plan holds the first max_spans spans; commit it and collect again
    kPartialFailure,    // stage/commit: some spans carry staged_ok false / were not committed
    kDisabled,          // BBHOST_MIRROR_TRACK=0
    kBadTrack,
    kBadPlan,           // wrong state (stage before collect, double commit, ...)
    kStaleGeneration,   // the track changed (invalidate/remap/gpu-owned/rearm) since the plan
    kMappingChanged,    // Options::check_maps_generation and the kernel's map list moved
    kTooLarge,
    kMisaligned,        // va is not 4 KiB aligned
    kBadArgument,
    kNoFreeTrack,
};
const char* status_name(Status s);

using TrackId = std::uint32_t;
inline constexpr TrackId kInvalidTrack = ~std::uint32_t{0};

// How a page's changes are found: watch faults (armed), hashes only
// because it kept being rewritten (dynamic), or hashes only because it
// could not be armed (unwatched).
enum class PageClass : std::uint8_t { kArmed, kUnwatched, kDynamic };

struct Span {
    std::uint32_t offset = 0;          // in the guest range
    std::uint32_t length = 0;          // multiple of kBlockBytes except at a track's tail
    std::uint32_t staging_offset = 0;  // in the caller's staging buffer
    std::uint32_t pending_block0 = 0;  // this span's first hash in Plan::pending_hashes
    bool staged_ok = false;            // copied by stage() (it fits the staging buffer)
};

// One collect -> stage -> commit cycle. Reuse the object across cycles;
// collect() clears it. Move-only, like the staging it describes.
struct Plan {
    Plan() = default;
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    Plan(Plan&&) = default;
    Plan& operator=(Plan&&) = default;

    TrackId track = kInvalidTrack;
    std::vector<Span> spans;
    // One hash per 512-byte block in spans order, over the staged bytes:
    // commit() installs these as the baseline for the spans it accepts.
    std::vector<std::uint64_t> pending_hashes;
    std::size_t staging_bytes = 0;  // sum of span lengths, in staging order
    std::uint32_t failed_spans = 0;
    bool truncated = false;  // more spans existed than max_spans held

private:
    enum class State : std::uint8_t { kEmpty, kCollected, kStaged, kDone };
    State state_ = State::kEmpty;
    std::uint64_t generation_ = 0;
    std::uint64_t serial_ = 0;
    std::uint64_t slot_epoch_ = 0;
    friend class MirrorTracker;
};

struct Options {
    // 0: the tracker's default (BBHOST_MIRROR_TRACK_WORKERS, else inline).
    // 1: always inline. Above the parallel thresholds, chunks run on a
    // fresh thread each (joined before the call returns); when `executor`
    // is set it runs the chunks instead - the buffer shadow's staged-copy
    // threads or the run-commit workers can be adapted to it, and it must
    // run the function exactly once (its chunks are disjoint) before it
    // returns.
    unsigned workers = 0;
    std::function<void(const std::function<void(std::size_t begin, std::size_t end)>&)> executor;
    std::uint32_t max_spans = kMaxSpansPerPlan;  // clamped to [1, kMaxSpansPerPlan]
    std::uint32_t coalesce_gap_bytes = kDefaultCoalesceGapBytes;
    // True: collect() fails kMappingChanged when the kernel's map list
    // changed since the track was made or remapped, so the caller can
    // invalidate/remap instead of trusting `host`. Off by default: any map
    // anywhere moves the generation, and invalidate() at the events that
    // matter (load, remap) is the caller's cheaper contract.
    bool check_maps_generation = false;
};

struct TrackInfo {
    std::uint64_t va = 0;
    const std::uint8_t* host = nullptr;
    std::size_t len = 0;
    std::uint64_t generation = 0;
    std::uint64_t maps_generation = 0;
    std::uint32_t pages = 0;
    std::uint32_t dynamic_pages = 0;
    std::uint32_t unwatched_pages = 0;
    std::uint32_t unsynced_pages = 0;
    std::uint32_t gpu_owned_pages = 0;
};

struct PageInfo {
    PageClass cls = PageClass::kUnwatched;
    bool synced = false;       // the mirror is known to hold the baseline bytes
    bool gpu_owned = false;
    std::uint64_t alias_va = 0;  // the armed alias view of this page, or 0
    std::uint32_t window_uploads = 0;  // committed uploads in the dynamic window
};

struct Stats {
    std::uint32_t tracks_active = 0;
    std::size_t tracked_bytes = 0;
    std::uint64_t collects = 0, plans_truncated = 0;
    std::uint64_t spans_planned = 0, spans_staged = 0, spans_committed = 0, spans_failed = 0;
    std::uint64_t staging_bytes = 0;
    std::uint64_t blocks_hashed_collect = 0, blocks_copied_stage = 0;
    std::uint64_t pages_classified_dynamic = 0, pages_gpu_owned_skipped = 0;
    std::uint64_t stale_plans_rejected = 0;
};

class MirrorTracker {
public:
    MirrorTracker();
    explicit MirrorTracker(unsigned default_workers);
    MirrorTracker(const MirrorTracker&) = delete;
    MirrorTracker& operator=(const MirrorTracker&) = delete;
    ~MirrorTracker();

    static bool enabled_by_env();  // BBHOST_MIRROR_TRACK != 0
    bool enabled() const { return enabled_; }

    // Starts tracking [va, va+len), read through `host`. Arms the CPU view
    // (and the GPU alias, when the range has one) where the kernel allows;
    // pages it cannot arm are unarmed and hash-compared (PageClass). The
    // first collect() plans the whole range.
    Status track_range(std::uint64_t va, const std::uint8_t* host, std::size_t len, TrackId& out);
    // Stops tracking and disarms both views (their pages go dirty for any
    // other watcher sharing them). The id may be reused afterwards; plans
    // from the old track fail kStaleGeneration.
    Status untrack(TrackId id);
    // The mirror's copy of [offset, offset+len) is no longer trusted (its
    // mapping changed, the GPU wrote over it, an unwatched view wrote the
    // guest data): those pages go unsynced and replan whole, and any
    // outstanding plan goes stale. len 0 means to the end of the track.
    Status invalidate(TrackId id, std::uint32_t offset, std::uint32_t len);
    // Rebases the track onto a new guest range (and view), possibly a new
    // length: disarms the old range, discards every baseline hash, arms
    // the new one. Outstanding plans go stale.
    Status remap(TrackId id, std::uint64_t va, const std::uint8_t* host, std::size_t len);
    // Pages the GPU owns are never collected or staged (the mirror must
    // not be read there) and count unsynced; taking a page back unsyncs
    // it until it is uploaded again. Outstanding plans go stale.
    Status mark_gpu_owned(TrackId id, std::uint32_t offset, std::uint32_t len, bool owned);
    // Hands dynamic/unarmed pages back to the write watches and resets
    // their dynamic windows (a load's second chance). Outstanding plans
    // go stale.
    Status rearm(TrackId id, std::uint32_t offset, std::uint32_t len);
    // Arms the GPU alias over the whole track where it has one and the
    // alias can be armed now (it may not have existed at track_range);
    // returns the track's alias address, or 0. Stage() also retries the
    // alias per span run.
    std::uint64_t refresh_alias(TrackId id);
    std::uint64_t alias_va(TrackId id) const;  // page 0's armed alias, or 0

    // Plans the changed blocks. Pure against the baseline: it installs
    // nothing, so collecting again re-plans the same spans (truncated
    // aside) until a commit lands. Supersedes any outstanding plan.
    Status collect(TrackId id, Plan& plan, const Options& opts = {});
    // (Re)arms every armed span page, then copies its blocks fused with
    // their hashes into staging[span.staging_offset ...]. A span that
    // does not fit staging_cap, or whose pages cannot be armed, keeps
    // staged_ok false; stage still copies the others. kPartialFailure
    // when any failed.
    Status stage(Plan& plan, std::uint8_t* staging, std::size_t staging_cap, const Options& opts = {});
    // Installs the staged hashes as the baseline for the spans the caller
    // uploaded (uploaded_ok, or every staged span when null), and only
    // those: a failed span's blocks go unknown and its pages unsynced, so
    // the next collect re-plans them whole. Successful commits also feed
    // the dynamic windows.
    Status commit(Plan& plan, const bool* uploaded_ok);
    // Gives a collected/staged plan up: every span takes the failed path
    // above (nothing is installed, nothing uploaded is trusted).
    Status abort(Plan& plan);

    bool track_info(TrackId id, TrackInfo& out) const;
    bool page_info(TrackId id, std::uint32_t offset, PageInfo& out) const;
    Stats stats() const;

private:
    struct Impl;
    Impl* impl_;
    bool enabled_;
};

}  // namespace mirror_tracking
