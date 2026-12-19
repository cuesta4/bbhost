// The planner declared in mirror_tracking.h. Hashes are one tier per
// process (AVX2, else SSE2, else portable, picked at first use): the copy
// path and the compare path run the same accumulation over the same
// bytes, so a baseline taken by one is comparable by the other. On the
// vector tiers the copy path hashes the loaded registers it stores - the
// bytes as staged, which is the baseline's whole point (see the header).

#include "host/mirror_tracking.h"

#include "core/write_watch.h"
#include "hle/modules.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_IX86)
#define MIRROR_TRACK_X86 1
#include <immintrin.h>
#ifdef _WIN32
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace mirror_tracking {
namespace {

std::uint64_t now_ms() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

unsigned env_workers() {
    const char* e = std::getenv("BBHOST_MIRROR_TRACK_WORKERS");
    if (!e || !*e) return 0;
    const unsigned long v = std::strtoul(e, nullptr, 10);
    return v > kMaxWorkers ? kMaxWorkers : static_cast<unsigned>(v);
}

// MurmurHash3's finalizer, the scalar mix every tier ends in.
inline std::uint64_t mix64(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

// Fold one 64-bit lane into a running hash (the portable tier's step, and
// every tier's scalar tail).
inline std::uint64_t fold64(std::uint64_t h, std::uint64_t x) {
    return h ^ (x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

template <bool Copy>
std::uint64_t hash_portable(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
    if constexpr (Copy) std::memcpy(dst, src, n);
    const std::uint8_t* p = Copy ? dst : src;  // the staged bytes, when copying
    std::uint64_t h = 0x9e3779b97f4a7c15ull ^ n;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        std::uint64_t x;
        std::memcpy(&x, p + i, 8);
        h = fold64(h, x);
    }
    if (i < n) {
        std::uint64_t x = 0;
        std::memcpy(&x, p + i, n - i);
        h = fold64(h, x);
    }
    return mix64(h) | 1;  // 0 stays the unknown-baseline sentinel
}

#if defined(MIRROR_TRACK_X86)
// Vector tiers: two independent xorshift-add accumulators over the block
// (deliberately not an AES round - any mixer that folds in every byte and
// is avalanched scalar-side separates changed blocks), then the scalar
// tail by fold64. The copy path hashes the registers it stores, so its
// hash is over the staged bytes by construction.

template <bool Copy>
__attribute__((target("sse2"))) std::uint64_t hash_sse2(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
    __m128i a0 = _mm_set_epi64x(0x243f6a8885a308d3ll, 0x13198a2e03707344ll);
    __m128i a1 = _mm_set_epi64x(0x452821e638d01377ll, 0xa4093822299f31d0ll);
    std::size_t i = 0;
    int turn = 0;
    for (; i + 16 <= n; i += 16, turn ^= 1) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        if constexpr (Copy) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
        if (!turn) {
            a0 = _mm_xor_si128(a0, v);
            a0 = _mm_add_epi64(a0, _mm_slli_epi64(a0, 13));
            a0 = _mm_xor_si128(a0, _mm_srli_epi64(a0, 7));
            a0 = _mm_xor_si128(a0, _mm_slli_epi64(a0, 17));
        } else {
            a1 = _mm_xor_si128(a1, v);
            a1 = _mm_add_epi64(a1, _mm_slli_epi64(a1, 13));
            a1 = _mm_xor_si128(a1, _mm_srli_epi64(a1, 7));
            a1 = _mm_xor_si128(a1, _mm_slli_epi64(a1, 17));
        }
    }
    alignas(16) std::uint64_t lanes[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes), a0);
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes + 2), a1);
    std::uint64_t h = fold64(fold64(fold64(fold64(0x9e3779b97f4a7c15ull ^ n, lanes[0]), lanes[1]), lanes[2]), lanes[3]);
    if constexpr (Copy) std::memcpy(dst + i, src + i, n - i);
    const std::uint8_t* p = (Copy ? dst : src) + i;
    for (std::size_t j = 0; i + j < n;) {
        std::uint64_t x = 0;
        const std::size_t take = std::min<std::size_t>(8, n - i - j);
        std::memcpy(&x, p + j, take);
        h = fold64(h, x);
        j += take;
    }
    return mix64(h) | 1;
}

template <bool Copy>
__attribute__((target("avx2"))) std::uint64_t hash_avx2(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
    __m256i a0 = _mm256_set_epi64x(0x243f6a8885a308d3ll, 0x13198a2e03707344ll, 0x452821e638d01377ll, 0xa4093822299f31d0ll);
    __m256i a1 = _mm256_set_epi64x(0xbe5466cf34e90c6cll, 0x2d358dccaa6c78a5ll, 0x8bb84b93962eacc9ll, 0x4b33a62ed433d4a3ll);
    const __m256i mul = _mm256_set1_epi32(static_cast<int>(0x9e3779b9u));
    std::size_t i = 0;
    int turn = 0;
    for (; i + 32 <= n; i += 32, turn ^= 1) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        if constexpr (Copy) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
        if (!turn) {
            a0 = _mm256_xor_si256(a0, v);
            a0 = _mm256_add_epi64(a0, _mm256_slli_epi64(a0, 13));
            a0 = _mm256_xor_si256(a0, _mm256_srli_epi64(a0, 7));
            a0 = _mm256_mullo_epi32(a0, mul);
        } else {
            a1 = _mm256_xor_si256(a1, v);
            a1 = _mm256_add_epi64(a1, _mm256_slli_epi64(a1, 13));
            a1 = _mm256_xor_si256(a1, _mm256_srli_epi64(a1, 7));
            a1 = _mm256_mullo_epi32(a1, mul);
        }
    }
    alignas(32) std::uint64_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), a0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 4), a1);
    std::uint64_t h = 0x9e3779b97f4a7c15ull ^ n;
    for (int k = 0; k < 8; ++k) h = fold64(h, lanes[k]);
    if constexpr (Copy) std::memcpy(dst + i, src + i, n - i);
    const std::uint8_t* p = (Copy ? dst : src) + i;
    for (std::size_t j = 0; i + j < n;) {
        std::uint64_t x = 0;
        const std::size_t take = std::min<std::size_t>(8, n - i - j);
        std::memcpy(&x, p + j, take);
        h = fold64(h, x);
        j += take;
    }
    return mix64(h) | 1;
}

int detect_tier() {
    if (__builtin_cpu_supports("avx2")) return 2;
    if (__builtin_cpu_supports("sse2")) return 1;
    return 0;
}
#endif  // MIRROR_TRACK_X86

int hash_tier() {
    static const int tier = [] {
#if defined(MIRROR_TRACK_X86)
        return detect_tier();
#else
        return 0;
#endif
    }();
    return tier;
}

std::uint64_t block_hash(const std::uint8_t* p, std::size_t n) {
#if defined(MIRROR_TRACK_X86)
    switch (hash_tier()) {
        case 2: return hash_avx2<false>(nullptr, p, n);
        case 1: return hash_sse2<false>(nullptr, p, n);
        default: break;
    }
#endif
    return hash_portable<false>(nullptr, p, n);
}

// Fused copy+hash: the value is over the staged bytes in dst, identical
// to block_hash over those bytes.
std::uint64_t block_copy_hash(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
#if defined(MIRROR_TRACK_X86)
    switch (hash_tier()) {
        case 2: return hash_avx2<true>(dst, src, n);
        case 1: return hash_sse2<true>(dst, src, n);
        default: break;
    }
#endif
    return hash_portable<true>(dst, src, n);
}

// Runs fn(begin, end) over disjoint chunks of [0, items): inline below
// min_items or at one worker; by fresh joined threads under the caller's
// worker count above it; through Options::executor (synchronous, once
// per chunk) when one is set, which the shadow's staged-copy threads can
// own later. fn must touch only its chunk (disjoint spans/blocks and
// their staging/hash slots) and nothing shared.
template <typename F>
void run_chunks(std::size_t items, unsigned workers, const Options& opts, std::size_t min_items, F fn) {
    if (!items) return;
    unsigned w = workers;
    if (opts.executor && !w) {
        w = std::thread::hardware_concurrency();
        if (!w) w = 4;
    }
    if (w > kMaxWorkers) w = kMaxWorkers;
    if (w <= 1 || items < min_items) {
        fn(0, items);
        return;
    }
    const auto chunk = [&fn, items, w](unsigned c) {
        const std::size_t b = items * c / w, e = items * (c + 1) / w;
        if (b < e) fn(b, e);
    };
    if (opts.executor) {
        for (unsigned c = 0; c < w; ++c) {
            const unsigned cc = c;
            opts.executor(std::function<void(std::size_t, std::size_t)>([&chunk, cc](std::size_t, std::size_t) { chunk(cc); }));
        }
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(w - 1);
    for (unsigned c = 1; c < w; ++c) threads.emplace_back([&chunk, c] { chunk(c); });
    chunk(0);
    for (std::thread& t : threads) t.join();
}

unsigned resolve_workers(unsigned opt_workers, unsigned tracker_default, const Options&) {
    return opt_workers ? opt_workers : tracker_default;
}

struct PageMeta {
    WriteWatch watch;
    WriteWatch alias_watch;
    std::uint64_t alias_va = 0;
    std::uint64_t window_ms = 0;
    std::uint32_t window_uploads = 0;
    PageClass cls = PageClass::kUnwatched;
    bool synced = false;
};

struct Track {
    std::uint64_t va = 0;
    const std::uint8_t* host = nullptr;
    std::size_t len = 0;
    std::uint64_t generation = 1;
    std::uint64_t plan_serial = 0;
    std::uint64_t maps_generation = 0;
    std::uint64_t slot_epoch = 0;
    std::vector<PageMeta> pages;
    std::vector<std::uint64_t> hashes;     // per 512-byte block; 0 = unknown
    std::vector<std::uint64_t> gpu_bits;   // one bit per page
};

std::uint32_t track_pages(const Track& t) { return static_cast<std::uint32_t>(t.pages.size()); }
std::uint32_t track_blocks(const Track& t) { return static_cast<std::uint32_t>(t.hashes.size()); }
std::size_t page_len(const Track& t, std::uint32_t p) {
    const std::size_t off = static_cast<std::size_t>(p) * kPageBytes;
    return std::min(kPageBytes, t.len - off);
}
std::uint32_t page_first_block(std::uint32_t p) { return p * kBlocksPerPage; }
std::uint32_t page_block_count(const Track& t, std::uint32_t p) {
    const std::uint32_t rest = track_blocks(t) - page_first_block(p);
    return std::min(kBlocksPerPage, rest);
}
std::size_t block_len(const Track& t, std::uint32_t b) {
    const std::size_t off = static_cast<std::size_t>(b) * kBlockBytes;
    return std::min(kBlockBytes, t.len - off);
}
bool gpu_owned(const Track& t, std::uint32_t p) { return (t.gpu_bits[p >> 6] >> (p & 63)) & 1ull; }
void set_gpu_owned(Track& t, std::uint32_t p, bool owned) {
    if (owned)
        t.gpu_bits[p >> 6] |= 1ull << (p & 63);
    else
        t.gpu_bits[p >> 6] &= ~(1ull << (p & 63));
}

// A page is synced when every block's baseline is known; the caller sets
// synced false explicitly where the mirror lost the bytes (invalidate,
// GPU-owned), and this restores it once a commit knows every block.
void refresh_synced(Track& t, std::uint32_t p) {
    const std::uint32_t b0 = page_first_block(p), bn = page_block_count(t, p);
    for (std::uint32_t b = b0; b < b0 + bn; ++b)
        if (!t.hashes[b]) {
            t.pages[p].synced = false;
            return;
        }
    t.pages[p].synced = true;
}

void clear_watch(WriteWatch& w) {
    const std::uint8_t owner = w.owner;
    w = WriteWatch{};
    w.owner = owner;
}

// Arms pages [p0, p1) in one call (the watch copy shared, as the shadow's
// arming runs do) and retries their GPU alias. Failure leaves the pages
// unarmed: staging still copies them, and collect hash-compares them
// every time - an arm that cannot be taken (watch off, range not direct
// CPU read/write) must not refuse the upload, only the cheap path.
bool arm_run(Track& t, std::uint32_t p0, std::uint32_t p1) {
    const std::uint64_t run_va = t.va + static_cast<std::uint64_t>(p0) * kPageBytes;
    const std::size_t run_len = std::min<std::size_t>(t.len - static_cast<std::size_t>(p0) * kPageBytes,
                                                      static_cast<std::size_t>(p1 - p0) * kPageBytes);
    WriteWatch w;
    w.owner = kWatchOwnerMirror;
    const bool ok = hle_kernel_write_watch(run_va, run_len, w);
    WriteWatch aw;
    aw.owner = kWatchOwnerMirror;
    const std::uint64_t alias = ok ? hle_kernel_write_watch_alias(run_va, run_len, aw) : 0;
    for (std::uint32_t p = p0; p < p1; ++p) {
        PageMeta& pg = t.pages[p];
        if (ok) {
            pg.watch = w;
            pg.cls = PageClass::kArmed;
            pg.alias_watch = aw;
            pg.alias_va = alias ? alias + static_cast<std::uint64_t>(p - p0) * kPageBytes : 0;
        } else {
            clear_watch(pg.watch);
            clear_watch(pg.alias_watch);
            pg.alias_va = 0;
            pg.cls = PageClass::kUnwatched;
        }
    }
    return ok;
}

// Disarms pages [p0, p1) over both views. The CPU range goes in one call;
// the alias in one call over the span its pages cover (a run's alias is
// contiguous where armed). The stamp goes with it (write_watch_disarm):
// other watchers of these pages see them dirty once, as they should.
void disarm_range(Track& t, std::uint32_t p0, std::uint32_t p1) {
    if (p0 >= p1) return;
    const std::size_t bytes = std::min<std::size_t>(t.len - static_cast<std::size_t>(p0) * kPageBytes,
                                                    static_cast<std::size_t>(p1 - p0) * kPageBytes);
    WriteWatch tmp = t.pages[p0].watch;
    write_watch_disarm(t.va + static_cast<std::uint64_t>(p0) * kPageBytes, bytes, tmp);
    std::uint64_t alo = ~0ull, ahi = 0;
    WriteWatch atmp{};
    for (std::uint32_t p = p0; p < p1; ++p) {
        const std::uint64_t av = t.pages[p].alias_va;
        if (!av) continue;
        if (alo == ~0ull) atmp = t.pages[p].alias_watch;
        alo = std::min(alo, av);
        ahi = std::max(ahi, av + page_len(t, p));
    }
    if (alo != ~0ull) write_watch_disarm(alo, static_cast<std::size_t>(ahi - alo), atmp);
    for (std::uint32_t p = p0; p < p1; ++p) {
        PageMeta& pg = t.pages[p];
        clear_watch(pg.watch);
        clear_watch(pg.alias_watch);
        pg.alias_va = 0;
    }
}

void arm_all(Track& t) { arm_run(t, 0, track_pages(t)); }

// [offset, offset+len) clamped to the track, in pages; len 0 = to the end.
// False when the range starts outside the track.
bool page_range(const Track& t, std::uint32_t offset, std::uint32_t len, std::uint32_t& p0, std::uint32_t& p1) {
    if (offset > t.len) return false;
    const std::size_t end = len ? std::min<std::size_t>(t.len, static_cast<std::size_t>(offset) + len) : t.len;
    p0 = offset / static_cast<std::uint32_t>(kPageBytes);
    p1 = static_cast<std::uint32_t>((end + kPageBytes - 1) / kPageBytes);
    return true;
}

}  // namespace

struct MirrorTracker::Impl {
    mutable std::mutex mu;
    std::vector<std::unique_ptr<Track>> slots;
    std::vector<std::uint64_t> slot_epochs;
    TrackId next_slot = 0;
    // All planner operations hold mu until their workers finish.
    std::vector<std::uint8_t> masks;
    std::vector<std::uint32_t> hash_pages;
    std::vector<char> touched, failed_pages, new_pages;
    std::size_t total_bytes = 0;
    unsigned default_workers = 0;
    Stats stats;
    explicit Impl(unsigned dw) : default_workers(dw > kMaxWorkers ? kMaxWorkers : dw) {
        slots.resize(kMaxTracks);
        slot_epochs.assign(kMaxTracks, 1);
    }
    Track* get(TrackId id) { return id < kMaxTracks ? slots[id].get() : nullptr; }
};

bool MirrorTracker::enabled_by_env() {
    const char* e = std::getenv("BBHOST_MIRROR_TRACK");
    return !(e && e[0] == '0');
}

MirrorTracker::MirrorTracker() : MirrorTracker(env_workers()) {}

MirrorTracker::MirrorTracker(unsigned default_workers) : impl_(new Impl(default_workers)), enabled_(enabled_by_env()) {}

MirrorTracker::~MirrorTracker() {
    if (impl_) {
        std::lock_guard<std::mutex> lock(impl_->mu);
        for (std::unique_ptr<Track>& slot : impl_->slots)
            if (slot) disarm_range(*slot, 0, track_pages(*slot));
    }
    delete impl_;
}

namespace {

// Sizes and fills a fresh track's per-page/block vectors, no arming.
void init_track_vectors(Track& t, std::size_t len) {
    const std::size_t npages = (len + kPageBytes - 1) / kPageBytes;
    const std::size_t nblocks = (len + kBlockBytes - 1) / kBlockBytes;
    t.pages.assign(npages, PageMeta{});
    t.hashes.assign(nblocks, 0);
    t.gpu_bits.assign((npages + 63) / 64, 0);
}

Status validate_track_args(std::uint64_t va, const std::uint8_t* host, std::size_t len) {
    if (!len || !host) return Status::kBadArgument;
    if (va & (kPageBytes - 1)) return Status::kMisaligned;
    if (len > kMaxTrackBytes) return Status::kTooLarge;
    return Status::kOk;
}

}  // namespace

Status MirrorTracker::track_range(std::uint64_t va, const std::uint8_t* host, std::size_t len, TrackId& out) {
    out = kInvalidTrack;
    if (!enabled_) return Status::kDisabled;
    if (const Status s = validate_track_args(va, host, len); s != Status::kOk) return s;
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->total_bytes + len > kMaxTotalTrackedBytes) return Status::kTooLarge;
    TrackId id = kInvalidTrack;
    for (TrackId n = 0; n < kMaxTracks; ++n) {
        const TrackId i = (impl_->next_slot + n) % kMaxTracks;
        if (!impl_->slots[i]) {
            id = i;
            impl_->next_slot = (i + 1) % kMaxTracks;
            break;
        }
    }
    if (id == kInvalidTrack) return Status::kNoFreeTrack;
    auto t = std::make_unique<Track>();
    t->va = va;
    t->host = host;
    t->len = len;
    t->slot_epoch = impl_->slot_epochs[id];
    t->maps_generation = hle_kernel_maps_generation();
    init_track_vectors(*t, len);
    arm_all(*t);
    impl_->slots[id] = std::move(t);
    impl_->total_bytes += len;
    out = id;
    return Status::kOk;
}

Status MirrorTracker::untrack(TrackId id) {
    if (!enabled_) return Status::kDisabled;
    std::lock_guard<std::mutex> lock(impl_->mu);
    Track* t = impl_->get(id);
    if (!t) return Status::kBadTrack;
    disarm_range(*t, 0, track_pages(*t));
    impl_->total_bytes -= t->len;
    impl_->slots[id].reset();
    impl_->next_slot = id;
    ++impl_->slot_epochs[id];
    return Status::kOk;
}

Status MirrorTracker::invalidate(TrackId id, std::uint32_t offset, std::uint32_t len) {
    if (!enabled_) return Status::kDisabled;
    std::lock_guard<std::mutex> lock(impl_->mu);
    Track* t = impl_->get(id);
    if (!t) return Status::kBadTrack;
    std::uint32_t p0, p1;
    if (!page_range(*t, offset, len, p0, p1)) return Status::kBadArgument;
    for (std::uint32_t p = p0; p < p1; ++p) t->pages[p].synced = false;
    ++t->generation;
    return Status::kOk;
}

Status MirrorTracker::remap(TrackId id, std::uint64_t va, const std::uint8_t* host, std::size_t len) {
    if (!enabled_) return Status::kDisabled;
    if (const Status s = validate_track_args(va, host, len); s != Status::kOk) return s;
    std::lock_guard<std::mutex> lock(impl_->mu);
    Track* t = impl_->get(id);
    if (!t) return Status::kBadTrack;
    if (impl_->total_bytes - t->len + len > kMaxTotalTrackedBytes) return Status::kTooLarge;
    disarm_range(*t, 0, track_pages(*t));
    impl_->total_bytes -= t->len;
    t->va = va;
    t->host = host;
    t->len = len;
    t->plan_serial = 0;
    ++t->generation;
    t->maps_generation = hle_kernel_maps_generation();
    init_track_vectors(*t, len);
    arm_all(*t);
    impl_->total_bytes += len;
    return Status::kOk;
}

Status MirrorTracker::mark_gpu_owned(TrackId id, std::uint32_t offset, std::uint32_t len, bool owned) {
    if (!enabled_) return Status::kDisabled;
    std::lock_guard<std::mutex> lock(impl_->mu);
    Track* t = impl_->get(id);
    if (!t) return Status::kBadTrack;
    std::uint32_t p0, p1;
    if (!page_range(*t, offset, len, p0, p1)) return Status::kBadArgument;
    for (std::uint32_t p = p0; p < p1; ++p) {
        set_gpu_owned(*t, p, owned);
        t->pages[p].synced = false;
    }
    ++t->generation;
    return Status::kOk;
}

Status MirrorTracker::rearm(TrackId id, std::uint32_t offset, std::uint32_t len) {
    if (!enabled_) return Status::kDisabled;
    std::lock_guard<std::mutex> lock(impl_->mu);
    Track* t = impl_->get(id);
    if (!t) return Status::kBadTrack;
    std::uint32_t p0, p1;
    if (!page_range(*t, offset, len, p0, p1)) return Status::kBadArgument;
    for (std::uint32_t p = p0; p < p1; ++p) {
        PageMeta& pg = t->pages[p];
        pg.window_uploads = 0;
        pg.window_ms = 0;
        if (pg.cls == PageClass::kArmed) pg.cls = PageClass::kUnwatched;  // eligible run below; arm_run sets the rest
    }
    bool any = false;
    for (std::uint32_t p = p0; p < p1;) {
        if (t->pages[p].cls == PageClass::kArmed) {
            ++p;
            continue;
        }
        std::uint32_t q = p + 1;
        while (q < p1 && t->pages[q].cls != PageClass::kArmed) ++q;
        // GPU-owned pages are split out of the run: their bytes are not
        // ours to write-protect.
        std::uint32_t r = p;
        while (r < q) {
            if (gpu_owned(*t, r)) {
                ++r;
                continue;
            }
            std::uint32_t e = r + 1;
            while (e < q && !gpu_owned(*t, e)) ++e;
            arm_run(*t, r, e);
            any = true;
            r = e;
        }
        p = q;
    }
    if (any) ++t->generation;
    return Status::kOk;
}

std::uint64_t MirrorTracker::refresh_alias(TrackId id) {
    if (!enabled_) return 0;
    std::lock_guard<std::mutex> lock(impl_->mu);
    Track* t = impl_->get(id);
    if (!t) return 0;
    for (std::uint32_t p = 0; p < track_pages(*t); ++p)
        if (t->pages[p].alias_va) return t->pages[p].alias_va - static_cast<std::uint64_t>(p) * kPageBytes;
    WriteWatch aw;
    aw.owner = kWatchOwnerMirror;
    const std::uint64_t alias = hle_kernel_write_watch_alias(t->va, t->len, aw);
    if (!alias) return 0;
    const std::uint32_t np = track_pages(*t);
    for (std::uint32_t p = 0; p < np; ++p) {
        PageMeta& pg = t->pages[p];
        if (pg.cls != PageClass::kArmed) continue;
        pg.alias_watch = aw;
        pg.alias_va = alias + static_cast<std::uint64_t>(p) * kPageBytes;
    }
    return alias;
}

std::uint64_t MirrorTracker::alias_va(TrackId id) const {
    if (!enabled_) return 0;
    std::lock_guard<std::mutex> lock(impl_->mu);
    const Track* t = id < kMaxTracks ? impl_->slots[id].get() : nullptr;
    return t && !t->pages.empty() ? t->pages[0].alias_va : 0;
}

const char* status_name(Status s) {
    switch (s) {
        case Status::kOk: return "ok";
        case Status::kTruncated: return "truncated";
        case Status::kPartialFailure: return "partial-failure";
        case Status::kDisabled: return "disabled";
        case Status::kBadTrack: return "bad-track";
        case Status::kBadPlan: return "bad-plan";
        case Status::kStaleGeneration: return "stale-generation";
        case Status::kMappingChanged: return "mapping-changed";
        case Status::kTooLarge: return "too-large";
        case Status::kMisaligned: return "misaligned";
        case Status::kBadArgument: return "bad-argument";
        case Status::kNoFreeTrack: return "no-free-track";
    }
    return "unknown";
}

Status MirrorTracker::collect(TrackId id, Plan& plan, const Options& opts) {
    if (!enabled_) return Status::kDisabled;
    std::lock_guard<std::mutex> lock(impl_->mu);
    Track* t = impl_->get(id);
    if (!t) return Status::kBadTrack;
    plan.spans.clear();
    plan.pending_hashes.clear();
    plan.staging_bytes = 0;
    plan.failed_spans = 0;
    plan.truncated = false;
    plan.state_ = Plan::State::kEmpty;
    if (opts.check_maps_generation && hle_kernel_maps_generation() != t->maps_generation) return Status::kMappingChanged;

    const std::uint32_t np = track_pages(*t), nb = track_blocks(*t);
    auto& masks = impl_->masks;
    masks.assign(np, 0);
    auto& hash_pages = impl_->hash_pages;
    hash_pages.clear();
    hash_pages.reserve(np);
    for (std::uint32_t p = 0; p < np; ++p) {
        if (gpu_owned(*t, p)) {
            ++impl_->stats.pages_gpu_owned_skipped;
            continue;
        }
        PageMeta& pg = t->pages[p];
        if (!pg.synced) {
            const std::uint32_t bn = page_block_count(*t, p);
            masks[p] = bn >= 8 ? std::uint8_t{0xff} : static_cast<std::uint8_t>((1u << bn) - 1);
            continue;
        }
        bool candidate = pg.cls != PageClass::kArmed;
        if (!candidate) {
            const std::size_t plen = page_len(*t, p);
            const std::uint64_t pva = t->va + static_cast<std::uint64_t>(p) * kPageBytes;
            candidate = write_watch_dirty(pva, plen, pg.watch) != 0;
            if (!candidate && pg.alias_va) candidate = write_watch_dirty(pg.alias_va, plen, pg.alias_watch) != 0;
        }
        if (candidate) hash_pages.push_back(p);
    }

    // Arm before deciding which blocks to skip. Re-arming at stage could
    // erase a write to a skipped block between the comparison and the copy.
    for (std::size_t i = 0; i < hash_pages.size();) {
        const auto p = hash_pages[i++];
        if (t->pages[p].cls == PageClass::kDynamic) continue;
        auto q = p + 1;
        while (i < hash_pages.size() && hash_pages[i] == q && t->pages[q].cls != PageClass::kDynamic) {
            ++i;
            ++q;
        }
        arm_run(*t, p, q);
    }
    std::uint64_t hashed_blocks = 0;
    for (std::uint32_t p : hash_pages) hashed_blocks += page_block_count(*t, p);
    impl_->stats.blocks_hashed_collect += hashed_blocks;
    const unsigned workers = resolve_workers(opts.workers, impl_->default_workers, opts);
    run_chunks(hash_pages.size(), workers, opts, std::max<std::size_t>(1, kParallelMinBlocks / kBlocksPerPage),
               [&t, &hash_pages, &masks](std::size_t begin, std::size_t end) {
                   for (std::size_t i = begin; i < end; ++i) {
                       const std::uint32_t p = hash_pages[i];
                       std::uint8_t mask = 0;
                       const std::uint32_t b0 = page_first_block(p), bn = page_block_count(*t, p);
                       for (std::uint32_t b = b0; b < b0 + bn; ++b) {
                           const std::uint64_t want = t->hashes[b];
                           if (!want || block_hash(t->host + static_cast<std::size_t>(b) * kBlockBytes, block_len(*t, b)) != want)
                               mask |= static_cast<std::uint8_t>(1u << (b - b0));
                       }
                       masks[p] = mask;
                   }
               });

    // Changed blocks -> runs -> spans, bridging unchanged gaps up to the
    // coalesce gap (never across a GPU-owned page).
    const std::uint32_t max_spans = std::clamp<std::uint32_t>(opts.max_spans, 1, kMaxSpansPerPlan);
    std::uint32_t staging_off = 0, pending_blocks = 0;
    bool truncated = false;
    const auto gap_has_gpu_page = [&t](std::uint32_t b0, std::uint32_t b1) {
        for (std::uint32_t p = b0 / kBlocksPerPage; p * kBlocksPerPage < b1 && p < track_pages(*t); ++p)
            if (gpu_owned(*t, p)) return true;
        return false;
    };
    const auto flush_span = [&](std::uint32_t first_block, std::uint32_t last_block_excl, bool& stop) {
        Span sp;
        sp.offset = first_block * static_cast<std::uint32_t>(kBlockBytes);
        const std::size_t end_off = std::min<std::size_t>(t->len, static_cast<std::size_t>(last_block_excl) * kBlockBytes);
        sp.length = static_cast<std::uint32_t>(end_off - sp.offset);
        sp.staging_offset = staging_off;
        sp.pending_block0 = pending_blocks;
        plan.spans.push_back(sp);
        staging_off += sp.length;
        pending_blocks += static_cast<std::uint32_t>((sp.length + kBlockBytes - 1) / kBlockBytes);
        stop = plan.spans.size() >= max_spans;
    };
    std::uint32_t cur_first = 0, cur_last = 0;  // the open span's block range
    bool have_span = false, stop = false;
    for (std::uint32_t b = 0; b < nb && !stop; ++b) {
        if (!((masks[b / kBlocksPerPage] >> (b % kBlocksPerPage)) & 1u)) continue;
        if (!have_span) {
            cur_first = cur_last = b;
            have_span = true;
            continue;
        }
        const std::uint32_t gap_blocks = b - cur_last - 1;
        const bool bridge = static_cast<std::uint64_t>(gap_blocks) * kBlockBytes <= opts.coalesce_gap_bytes &&
                            !gap_has_gpu_page(cur_last + 1, b);
        if (b == cur_last + 1 || bridge) {
            cur_last = b;
        } else {
            flush_span(cur_first, cur_last + 1, stop);
            if (stop) {
                // Truncated only if a changed block actually remains past
                // the spans held: filling max_spans exactly at the last
                // change is a complete plan.
                for (std::uint32_t rest = b; rest < nb && !truncated; ++rest)
                    truncated = (masks[rest / kBlocksPerPage] >> (rest % kBlocksPerPage)) & 1u;
                break;
            }
            cur_first = cur_last = b;
        }
    }
    if (have_span && !stop) flush_span(cur_first, cur_last + 1, stop);

    plan.pending_hashes.assign(pending_blocks, 0);
    plan.staging_bytes = staging_off;
    plan.truncated = truncated;
    plan.track = id;
    plan.generation_ = t->generation;
    plan.serial_ = ++t->plan_serial;
    plan.slot_epoch_ = t->slot_epoch;
    plan.state_ = Plan::State::kCollected;
    ++impl_->stats.collects;
    impl_->stats.spans_planned += plan.spans.size();
    if (truncated) ++impl_->stats.plans_truncated;
    return truncated ? Status::kTruncated : Status::kOk;
}

Status MirrorTracker::stage(Plan& plan, std::uint8_t* staging, std::size_t staging_cap, const Options& opts) {
    if (!enabled_) return Status::kDisabled;
    std::lock_guard<std::mutex> lock(impl_->mu);
    Track* t = impl_->get(plan.track);
    if (!t || t->slot_epoch != plan.slot_epoch_ || t->generation != plan.generation_ || t->plan_serial != plan.serial_) {
        ++impl_->stats.stale_plans_rejected;
        return Status::kStaleGeneration;
    }
    if (plan.state_ != Plan::State::kCollected) return Status::kBadPlan;

    const std::uint32_t np = track_pages(*t);
    auto& touched = impl_->touched;
    touched.assign(np, 0);
    for (const Span& sp : plan.spans) {
        const std::uint32_t p0 = sp.offset / static_cast<std::uint32_t>(kPageBytes);
        const std::uint32_t p1 = static_cast<std::uint32_t>((sp.offset + sp.length + kPageBytes - 1) / kPageBytes);
        for (std::uint32_t p = p0; p < p1 && p < np; ++p) touched[p] = 1;
    }
    // Unsynced pages are copied in full and did not need a hash comparison.
    for (std::uint32_t p = 0; p < np;) {
        if (!touched[p] || t->pages[p].synced || t->pages[p].cls == PageClass::kDynamic || gpu_owned(*t, p)) {
            ++p;
            continue;
        }
        std::uint32_t q = p + 1;
        while (q < np && touched[q] && !t->pages[q].synced && t->pages[q].cls != PageClass::kDynamic && !gpu_owned(*t, q)) ++q;
        arm_run(*t, p, q);
        p = q;
    }

    plan.failed_spans = 0;
    std::uint64_t copied_blocks = 0, copied_bytes = 0;
    for (Span& sp : plan.spans) {
        sp.staged_ok = staging && static_cast<std::size_t>(sp.staging_offset) + sp.length <= staging_cap;
        if (!sp.staged_ok) {
            ++plan.failed_spans;
            continue;
        }
        copied_bytes += sp.length;
        copied_blocks += (sp.length + kBlockBytes - 1) / kBlockBytes;
    }
    const unsigned workers = resolve_workers(opts.workers, impl_->default_workers, opts);
    const std::size_t min_items = plan.staging_bytes >= kParallelMinStageBytes ? 1 : plan.spans.size() + 1;
    run_chunks(plan.spans.size(), workers, opts, min_items, [&t, &plan, staging](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const Span& sp = plan.spans[i];
            if (!sp.staged_ok) continue;
            const std::uint32_t b0 = sp.offset / static_cast<std::uint32_t>(kBlockBytes);
            const std::uint32_t bn = static_cast<std::uint32_t>((sp.length + kBlockBytes - 1) / kBlockBytes);
            for (std::uint32_t j = 0; j < bn; ++j) {
                const std::uint32_t b = b0 + j;
                const std::size_t off = static_cast<std::size_t>(b) * kBlockBytes;
                plan.pending_hashes[sp.pending_block0 + j] =
                    block_copy_hash(staging + sp.staging_offset + off - sp.offset, t->host + off, block_len(*t, b));
            }
        }
    });
    impl_->stats.blocks_copied_stage += copied_blocks;
    impl_->stats.staging_bytes += copied_bytes;
    impl_->stats.spans_staged += plan.spans.size() - plan.failed_spans;
    plan.state_ = Plan::State::kStaged;
    return plan.failed_spans ? Status::kPartialFailure : Status::kOk;
}

Status MirrorTracker::commit(Plan& plan, const bool* uploaded_ok) {
    if (!enabled_) return Status::kDisabled;
    std::lock_guard<std::mutex> lock(impl_->mu);
    Track* t = impl_->get(plan.track);
    if (!t || t->slot_epoch != plan.slot_epoch_ || t->generation != plan.generation_ || t->plan_serial != plan.serial_) {
        ++impl_->stats.stale_plans_rejected;
        return Status::kStaleGeneration;
    }
    if (plan.state_ != Plan::State::kStaged) return Status::kBadPlan;

    const std::uint32_t np = track_pages(*t);
    auto& touched_ok = impl_->touched;
    auto& touched_failed = impl_->failed_pages;
    touched_ok.assign(np, 0);
    touched_failed.assign(np, 0);
    std::uint32_t failed = 0;
    for (std::size_t i = 0; i < plan.spans.size(); ++i) {
        const Span& sp = plan.spans[i];
        const bool ok = sp.staged_ok && (!uploaded_ok || uploaded_ok[i]);
        const std::uint32_t b0 = sp.offset / static_cast<std::uint32_t>(kBlockBytes);
        const std::uint32_t bn = static_cast<std::uint32_t>((sp.length + kBlockBytes - 1) / kBlockBytes);
        const std::uint32_t p0 = b0 / kBlocksPerPage, p1 = (b0 + bn + kBlocksPerPage - 1) / kBlocksPerPage;
        for (std::uint32_t j = 0; j < bn; ++j) t->hashes[b0 + j] = ok ? plan.pending_hashes[sp.pending_block0 + j] : 0;
        for (std::uint32_t p = p0; p < p1 && p < np; ++p) (ok ? touched_ok[p] : touched_failed[p]) = 1;
        if (ok)
            ++impl_->stats.spans_committed;
        else {
            ++failed;
            ++impl_->stats.spans_failed;
        }
    }
    for (std::uint32_t p = 0; p < np; ++p)
        if (touched_ok[p] || touched_failed[p]) refresh_synced(*t, p);

    // Dynamic classification on the committed pages (the header's
    // window), over whole clean pages only: a page whose upload partly
    // failed is not counted as uploaded.
    const std::uint64_t now = now_ms();
    auto& newly = impl_->new_pages;
    newly.assign(np, 0);
    for (std::uint32_t p = 0; p < np; ++p) {
        if (!touched_ok[p] || touched_failed[p]) continue;
        PageMeta& pg = t->pages[p];
        if (pg.cls != PageClass::kArmed) continue;
        if (now - pg.window_ms > kDynamicWindowMs || !pg.window_ms) {
            pg.window_ms = now;
            pg.window_uploads = 0;
        }
        if (++pg.window_uploads >= kDynamicUploads) newly[p] = 1;
    }
    for (std::uint32_t p = 0; p < np;) {
        if (!newly[p]) {
            ++p;
            continue;
        }
        std::uint32_t q = p + 1;
        while (q < np && newly[q]) ++q;
        disarm_range(*t, p, q);
        for (std::uint32_t r = p; r < q; ++r) {
            t->pages[r].cls = PageClass::kDynamic;
            ++impl_->stats.pages_classified_dynamic;
        }
        p = q;
    }

    plan.failed_spans = failed;
    plan.state_ = Plan::State::kDone;
    return failed ? Status::kPartialFailure : Status::kOk;
}

Status MirrorTracker::abort(Plan& plan) {
    if (!enabled_) return Status::kDisabled;
    std::lock_guard<std::mutex> lock(impl_->mu);
    Track* t = impl_->get(plan.track);
    if (!t || t->slot_epoch != plan.slot_epoch_ || t->generation != plan.generation_ || t->plan_serial != plan.serial_) {
        ++impl_->stats.stale_plans_rejected;
        return Status::kStaleGeneration;
    }
    if (plan.state_ != Plan::State::kCollected && plan.state_ != Plan::State::kStaged) return Status::kBadPlan;
    const std::uint32_t np = track_pages(*t);
    auto& touched = impl_->touched;
    touched.assign(np, 0);
    for (const Span& sp : plan.spans) {
        const std::uint32_t b0 = sp.offset / static_cast<std::uint32_t>(kBlockBytes);
        const std::uint32_t bn = static_cast<std::uint32_t>((sp.length + kBlockBytes - 1) / kBlockBytes);
        for (std::uint32_t j = 0; j < bn; ++j) t->hashes[b0 + j] = 0;
        for (std::uint32_t p = b0 / kBlocksPerPage; p < (b0 + bn + kBlocksPerPage - 1) / kBlocksPerPage && p < np; ++p) touched[p] = 1;
    }
    for (std::uint32_t p = 0; p < np; ++p)
        if (touched[p]) refresh_synced(*t, p);
    plan.failed_spans = static_cast<std::uint32_t>(plan.spans.size());
    impl_->stats.spans_failed += plan.spans.size();
    plan.state_ = Plan::State::kDone;
    return Status::kOk;
}

bool MirrorTracker::track_info(TrackId id, TrackInfo& out) const {
    if (!enabled_) return false;
    std::lock_guard<std::mutex> lock(impl_->mu);
    const Track* t = id < kMaxTracks ? impl_->slots[id].get() : nullptr;
    if (!t) return false;
    out = TrackInfo{};
    out.va = t->va;
    out.host = t->host;
    out.len = t->len;
    out.generation = t->generation;
    out.maps_generation = t->maps_generation;
    out.pages = track_pages(*t);
    for (const PageMeta& pg : t->pages) {
        out.dynamic_pages += pg.cls == PageClass::kDynamic;
        out.unwatched_pages += pg.cls == PageClass::kUnwatched;
        out.unsynced_pages += !pg.synced;
    }
    for (std::uint32_t p = 0; p < out.pages; ++p) out.gpu_owned_pages += gpu_owned(*t, p);
    return true;
}

bool MirrorTracker::page_info(TrackId id, std::uint32_t offset, PageInfo& out) const {
    if (!enabled_) return false;
    std::lock_guard<std::mutex> lock(impl_->mu);
    const Track* t = id < kMaxTracks ? impl_->slots[id].get() : nullptr;
    if (!t || offset >= t->len) return false;
    const std::uint32_t p = offset / static_cast<std::uint32_t>(kPageBytes);
    const PageMeta& pg = t->pages[p];
    out.cls = pg.cls;
    out.synced = pg.synced;
    out.gpu_owned = gpu_owned(*t, p);
    out.alias_va = pg.alias_va;
    out.window_uploads = pg.window_uploads;
    return true;
}

Stats MirrorTracker::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    Stats s = impl_->stats;
    s.tracked_bytes = impl_->total_bytes;
    for (const std::unique_ptr<Track>& slot : impl_->slots) s.tracks_active += slot != nullptr;
    return s;
}

}  // namespace mirror_tracking
