// The sparse guest mirror's backend: one sparse buffer over guest addresses
// (host/sparse_mirror.h has the contract, the covered windows, the pinning
// rules and the budget). Pages are bound on demand from reusable chunks
// under a device-memory budget (the memory policy's, trimmed live by the
// video memory free), evicted least-frequently-used first when the budget
// is full, and unbound only once no submission that could read them is
// still in flight or recording.

#include "host/sparse_mirror.h"

#include "host/gpu_internal.h"
#include "host/memory_policy.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace sparse_mirror {

namespace {

constexpr std::uint64_t kDefaultMirrorBytes = 16ull << 30;
constexpr std::uint64_t kMinMirrorBytes = 256ull << 20;
constexpr std::uint64_t kMinPageBytes = 64ull << 10;  // the GCN page (gcn::kPageShift)
constexpr std::uint64_t kWaitNs = 250000000ull;  // one bounded completion wait, when evicting

const bool g_wanted = [] {
    const char* e = std::getenv("BBHOST_SPARSE_MIRROR");
    return e && e[0] == '1';
}();

std::uint64_t env_u64(const char* name, std::uint64_t fallback) {
    const char* e = std::getenv(name);
    if (!e || !*e) return fallback;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(e, &end, 10);
    return end == e ? fallback : static_cast<std::uint64_t>(v);
}

// For the slow-call registry (host/slow_calls.h), as the buffer shadow's
// binds are: the queue taken first (every submission handed over before it
// drained), then the bind itself.
constexpr slow_calls::Site kQueueSite{slow_calls::kQueueLock, "the sparse mirror's binds"};
constexpr slow_calls::Site kBindSite{slow_calls::kBindSparse, "the sparse guest mirror"};

enum class PageState : std::uint8_t { kFree, kResident, kZombie };
struct Page {
    std::int32_t chunk = -1;   // index into State::chunks, or -1
    std::uint32_t slot = 0;    // page index within its chunk
    PageState state = PageState::kFree;
    std::uint64_t gen = 0;     // binding generation while resident (generation()), else 0
};
struct Chunk {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;                 // its allocation, pages * page_bytes
    std::uint32_t pages = 0;
    std::vector<std::uint32_t> free_slots; // chunk pages bound to no guest page
    std::vector<std::uint32_t> residents;  // guest pages bound here since the last eviction (stale ones filtered at use)
    std::vector<std::uint32_t> zombies;    // guest pages retired, awaiting a safe unbind
    std::uint32_t bound = 0;               // resident + zombie pages
    std::uint32_t zombie = 0;
    std::uint32_t pending = 0;             // pages an ensure() assigned here whose bind is not yet committed
    std::uint64_t touch = 0;               // last recording serial (Gpu::flushes) that used it: its pin (host/sparse_mirror.h)
    std::uint64_t heat = 0;                // ensure() touches: the eviction's frequency (the least used goes first)
};
// One page assignment of an ensure() in flight: pending in its chunk until
// the batched bind lands (then committed) or the ensure fails (rolled back).
struct Assign {
    std::uint32_t page, slot;
    int chunk;
};
struct State {
    bool inited = false;
    bool dead = false;  // a bind failed on a lost device: ensure() fails, shutdown still frees
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    std::uint64_t lo = 0, hi = 0, page = 0;
    std::uint32_t mem_type = UINT32_MAX;
    std::uint64_t budget = 0, chunk_bytes = 0;
    std::vector<Page> pages;
    std::vector<std::uint64_t> bitmap;  // one resident bit per page
    std::vector<Chunk> chunks;
    std::uint64_t chunk_bytes_held = 0;
    std::uint64_t effective_budget = 0; // the budget as last trimmed by live pressure (refresh_effective)
    std::uint64_t next_gen = 0;         // binding generations handed out (0 never handed out: nonresident reads 0)
    int cur_chunk = -1;                 // fill hint: chunk the last allocation came from
    std::uint64_t retry_serial = 0;     // no new chunk allocation before this recording serial
    VkFence fence = VK_NULL_HANDLE;
    bool fence_signaled = false;        // the fence was waited on and may be reset now
    // ensure()'s working lists, kept between calls so a resident ensure
    // allocates nothing (their capacity is the largest range yet ensured).
    std::vector<VkSparseMemoryBind> scratch;
    std::vector<std::uint32_t> missing;
    std::vector<int> excl;              // chunks owning resident pages of the range being ensured
    std::vector<Assign> assigns;
};
State s;

// Published for the lock-free queries; written before active() goes true.
std::atomic<bool> g_active{false};
std::atomic<std::uintptr_t> g_buffer{0};
std::atomic<std::uint64_t> g_base{0}, g_lo{0}, g_hi{0}, g_page{0};
std::atomic<std::uint64_t> c_resident_pages{0}, c_binds{0}, c_unbinds{0}, c_evicted{0}, c_chunk_failures{0},
    c_ensure_calls{0}, c_ensure_failures{0}, c_freed{0};

bool lock_held() {
    if (gpu::g.mu.holder()) return true;
    static std::atomic<int> said{0};
    if (said.fetch_add(1, std::memory_order_relaxed) == 0)
        host_log("sparse mirror: called without the renderer's lock (Gpu::mu held by the recording thread); continuing, but the contract requires it");
    return false;
}

std::uint64_t done_count() {
    if (gpu::g.timeline) {
        std::uint64_t v = 0;
        if (vkGetSemaphoreCounterValue(gpu::g.device, gpu::g.timeline, &v) == VK_SUCCESS) return v;
    }
    return gpu::g.completed_submits;
}
// One sample per pass (the pin checks below read it per chunk).
std::uint64_t done_snapshot() { return done_count(); }

// The pin (host/sparse_mirror.h): a chunk touched in recording serial R
// (touch == R, Gpu::flushes while R records, its submission signalling
// R + 1) is pinned while R records (touch == flushes) and while R's
// submission is in flight (touch >= done, the timeline's count or the
// retired-submissions count, both one past the last completed serial).
// `done` is sampled once per call pass (done_count) and passed in: the
// timeline read is a driver call and the passes below run per ensure.
bool chunk_pinned(const Chunk& c, std::uint64_t done) {
    return c.pending != 0 || c.touch >= gpu::g.flushes || c.touch >= done;
}
// Unbinding its retired pages (and evicting it) is safe exactly when it is
// not pinned; pending assignments pin it too (a bind in flight over it).
bool chunk_reapable(const Chunk& c, std::uint64_t done) { return !chunk_pinned(c, done); }

// The effective budget, re-read on the cold paths only (a chunk is needed,
// or pressure is showing): the configured cap trimmed by the video memory
// this process may still take less the reserve (memory_policy.h). Live
// pressure also shows as Gpu::vram_short, which get_chunk peeks at (the
// submit path owns clearing it, for the buffer shadow's give-back).
void refresh_effective() {
    s.effective_budget =
        memory_policy::sparse_mirror_effective_budget(s.budget, s.chunk_bytes_held, vram_headroom(), vram_reserve_bytes());
}

bool bit_set(std::uint32_t p) { return (s.bitmap[p >> 6] >> (p & 63)) & 1ull; }
void bit_set_at(std::uint32_t p) { s.bitmap[p >> 6] |= 1ull << (p & 63); }
void bit_clear_at(std::uint32_t p) { s.bitmap[p >> 6] &= ~(1ull << (p & 63)); }

bool range_covers(std::uint64_t va, std::uint64_t bytes) {
    return va >= s.lo && va <= s.hi && bytes <= s.hi - va;
}
void page_range(std::uint64_t va, std::uint64_t bytes, std::uint32_t& p0, std::uint32_t& p1) {
    p0 = static_cast<std::uint32_t>((va - s.lo) / s.page);
    p1 = static_cast<std::uint32_t>((va - s.lo + bytes + s.page - 1) / s.page);
}
// Pins each distinct chunk once per ensure and counts the touch for the
// eviction's frequency: `chunks` is the caller's deduped list (the range's
// resident chunks and, on the binding path, the assignment chunks).
void touch_chunks(const std::vector<int>& chunks) {
    for (const int ci : chunks) {
        Chunk& c = s.chunks[static_cast<std::size_t>(ci)];
        c.touch = gpu::g.flushes;
        if (c.heat != ~0ull) ++c.heat;
    }
}
void add_once(std::vector<int>& list, int ci) {
    for (const int e : list)
        if (e == ci) return;
    list.push_back(ci);
}

// One batched sparse bind (or unbind, memory VK_NULL_HANDLE per entry),
// submitted behind everything the submit thread was handed and waited on
// before returning, so the caller can rely on the binding from here on
// whatever queue path later work takes. False: nothing was applied as far
// as the caller may assume (a lost device may have applied part; callers
// then poison the mirror instead of trusting the bitmap).
bool queue_binds(const std::vector<VkSparseMemoryBind>& binds) {
    if (binds.empty()) return true;
    if (!s.buffer || !s.fence || host_gpu_device_lost()) return false;
    VkSparseBufferMemoryBindInfo bi{};
    bi.buffer = s.buffer;
    bi.bindCount = static_cast<std::uint32_t>(binds.size());
    bi.pBinds = binds.data();
    VkBindSparseInfo bsi{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    bsi.bufferBindCount = 1;
    bsi.pBufferBinds = &bi;
    VkResult r = VK_SUCCESS;
    {
        gpu::QueueGuard guard(kQueueSite);  // drains the submit thread, then holds the queue's lock
        slow_calls::Scope timed(kBindSite);
        if (s.fence_signaled) {
            if (vkResetFences(gpu::g.device, 1, &s.fence) != VK_SUCCESS) return false;
            s.fence_signaled = false;
        }
        r = vkQueueBindSparse(gpu::g.queue, 1, &bsi, s.fence);
    }
    if (r != VK_SUCCESS) return false;
    for (;;) {
        r = vkWaitForFences(gpu::g.device, 1, &s.fence, VK_TRUE, 100000000ull);
        if (r == VK_SUCCESS) {
            s.fence_signaled = true;
            return true;
        }
        if (r != VK_TIMEOUT || host_gpu_device_lost()) return false;
    }
}

// Unbinds one chunk's retired pages (coalesced; the caller gates on the
// chunk not being pinned, shutdown does not use this) and gives their slots back.
// False leaves the zombies in place for a later try.
bool reap_chunk(std::int32_t ci) {
    Chunk& c = s.chunks[ci];
    if (c.zombies.empty()) return true;
    // A zombie whose guest page was rebound elsewhere was detached at that
    // bind (its new binding replaced the old), so it must never reach an
    // unbind here: that would unbind the live page. Drop any leftovers.
    const std::size_t before = c.zombies.size();
    c.zombies.erase(std::remove_if(c.zombies.begin(), c.zombies.end(), [&](std::uint32_t gp) {
                        const Page& pg = s.pages[gp];
                        return pg.state != PageState::kZombie || pg.chunk != ci;
                    }),
                    c.zombies.end());
    c.zombie -= static_cast<std::uint32_t>(before - c.zombies.size());
    if (c.zombies.empty()) return true;
    std::sort(c.zombies.begin(), c.zombies.end());
    c.zombies.erase(std::unique(c.zombies.begin(), c.zombies.end()), c.zombies.end());
    s.scratch.clear();
    for (std::size_t i = 0; i < c.zombies.size();) {
        std::size_t j = i + 1;
        while (j < c.zombies.size() && c.zombies[j] == c.zombies[j - 1] + 1) ++j;
        VkSparseMemoryBind b{};
        b.resourceOffset = static_cast<VkDeviceSize>(c.zombies[i]) * s.page;
        b.memoryOffset = 0;
        b.memory = VK_NULL_HANDLE;
        b.size = static_cast<VkDeviceSize>(j - i) * s.page;
        b.flags = 0;
        s.scratch.push_back(b);
        i = j;
    }
    if (!queue_binds(s.scratch)) return false;
    c_unbinds.fetch_add(s.scratch.size(), std::memory_order_relaxed);
    for (const std::uint32_t gp : c.zombies) {
        Page& pg = s.pages[gp];
        if (pg.state != PageState::kZombie || pg.chunk != ci) continue;
        c.free_slots.push_back(pg.slot);
        pg.chunk = -1;
        pg.slot = 0;
        pg.state = PageState::kFree;
        pg.gen = 0;
        --c.bound;
    }
    c.zombie = 0;
    c.zombies.clear();
    // The residents list only ever grows between evictions; prune its stale
    // entries (pages reaped elsewhere since) once it dwarfs what is bound.
    if (c.residents.size() > 2 * static_cast<std::size_t>(c.bound) + 64) {
        c.residents.erase(std::remove_if(c.residents.begin(), c.residents.end(),
                                         [&](std::uint32_t gp) { return s.pages[gp].chunk != ci; }),
                          c.residents.end());
    }
    s.cur_chunk = ci;
    return true;
}

// Unbinds every chunk whose retired pages are safe to drop now (`done`
// sampled once by the caller). Only the cold paths call this (a chunk or a
// slot is needed, or retire() runs): a resident ensure never reaps.
void reap_locked(std::uint64_t done) {
    for (std::size_t ci = 0; ci < s.chunks.size(); ++ci) {
        Chunk& c = s.chunks[ci];
        if (c.zombie && chunk_reapable(c, done)) reap_chunk(static_cast<std::int32_t>(ci));
    }
}

// A chunk with nothing bound in it and nothing pending: reusable at once
// (pick_chunk's job) and freeable whole (reclaim_spares' job). A chunk an
// ensure is filling right now is pending, never a spare.
bool is_spare(const Chunk& c) { return c.memory && c.bound == 0 && c.zombie == 0 && c.pending == 0 && !c.free_slots.empty(); }

int spare_chunk() {
    for (std::size_t ci = 0; ci < s.chunks.size(); ++ci) {
        if (is_spare(s.chunks[ci])) {
            s.cur_chunk = static_cast<int>(ci);
            return static_cast<int>(ci);
        }
    }
    return -1;
}

// Frees spare chunk `ci` back to the driver and closes the gap with the last
// chunk: its pages' chunk indices follow it (the residents and zombies lists
// name every page that can point at it), and so do the fill hint, the
// in-flight ensure's assignments and exclusions and the caller's exclusion
// list (`remap`, when it is not s.excl itself) - a moved chunk keeps its
// identity everywhere, only its index changes. The caller has checked
// is_spare and that every slot's unbind completed when it was submitted
// (queue_binds waits), so nothing queued can still read the memory.
void free_spare_at(int ci, std::vector<int>* remap = nullptr) {
    const int last = static_cast<int>(s.chunks.size()) - 1;
    s.chunk_bytes_held -= s.chunks[ci].size;
    vkFreeMemory(gpu::g.device, s.chunks[ci].memory, nullptr);
    c_freed.fetch_add(1, std::memory_order_relaxed);
    if (ci != last) {
        for (const std::uint32_t gp : s.chunks[last].residents)
            if (s.pages[gp].chunk == last) s.pages[gp].chunk = ci;
        for (const std::uint32_t gp : s.chunks[last].zombies)
            if (s.pages[gp].chunk == last) s.pages[gp].chunk = ci;
        for (Assign& a : s.assigns)
            if (a.chunk == last) a.chunk = ci;
        for (int& e : s.excl)
            if (e == last) e = ci;
        if (remap)
            for (int& e : *remap)
                if (e == last) e = ci;
        s.chunks[ci] = std::move(s.chunks[last]);
        if (s.cur_chunk == last) s.cur_chunk = ci;
    }
    s.chunks.pop_back();
}

// Gives spare chunks back to the driver past the `keep` kept for reuse (the
// first ones found), never one the caller excludes (the range being ensured)
// or one with pending assignments (is_spare already refuses those). Returns
// how many were freed. Cold path only: the kept list allocates once here.
int reclaim_spares(std::uint32_t keep, std::vector<int>& excl) {
    const auto excluded = [&](int ci) {
        for (const int e : excl)
            if (e == ci) return true;
        return false;
    };
    std::vector<int> keeps;
    for (std::size_t ci = 0; ci < s.chunks.size() && keeps.size() < keep; ++ci)
        if (is_spare(s.chunks[ci]) && !excluded(static_cast<int>(ci))) keeps.push_back(static_cast<int>(ci));
    int freed = 0;
    // Back to front: freeing swap-removes the last chunk into the hole, and
    // indices before the scan point never move.
    for (int ci = static_cast<int>(s.chunks.size()) - 1; ci >= 0; --ci) {
        if (!is_spare(s.chunks[ci]) || excluded(ci)) continue;
        bool kept = false;
        for (const int k : keeps) kept |= k == ci;
        if (kept) continue;
        free_spare_at(ci, &excl);
        ++freed;
    }
    return freed;
}

// Evicts the least frequently used safe chunk that holds no page of the
// caller's current range (and no pending assignment): the fewest ensure
// touches first, the least recently touched among equals; chunks the
// recording in progress or an in-flight submission still pins are never
// candidates. Its resident pages become zombies and are unbound at once
// (the chunk is reapable, so the reap inside reap_chunk runs).
bool evict_locked(const std::vector<int>& excl, std::uint64_t done) {
    int victim = -1;
    std::uint64_t coldest_heat = ~0ull, oldest_touch = ~0ull;
    for (std::size_t ci = 0; ci < s.chunks.size(); ++ci) {
        const Chunk& c = s.chunks[ci];
        if (!c.bound || c.zombie == c.bound || chunk_pinned(c, done)) continue;
        bool excluded = false;
        for (const int e : excl) excluded |= e == static_cast<int>(ci);
        if (excluded) continue;
        if (c.heat < coldest_heat || (c.heat == coldest_heat && c.touch < oldest_touch)) {
            coldest_heat = c.heat;
            oldest_touch = c.touch;
            victim = static_cast<int>(ci);
        }
    }
    if (victim < 0) return false;
    Chunk& c = s.chunks[victim];
    std::vector<std::uint32_t> residents;
    residents.swap(c.residents);  // the victim starts its next life with an empty list
    for (const std::uint32_t p : residents) {
        Page& pg = s.pages[p];
        if (pg.chunk == victim && pg.state == PageState::kResident) {
            pg.state = PageState::kZombie;
            pg.gen = 0;
            bit_clear_at(p);
            c.zombies.push_back(p);
            ++c.zombie;
            c_resident_pages.fetch_sub(1, std::memory_order_relaxed);
        }
    }
    if (!reap_chunk(victim)) return false;
    c_evicted.fetch_add(1, std::memory_order_relaxed);
    return s.chunks[victim].bound == 0;
}

int new_chunk() {
    if (gpu::g.flushes < s.retry_serial) return -1;  // a failed allocation backs off a few recordings
    VkMemoryAllocateFlagsInfo fl{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &fl;
    mai.allocationSize = s.chunk_bytes;
    mai.memoryTypeIndex = s.mem_type;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkResult r;
    {
        MemOwner own("sparse mirror");
        r = vkAllocateMemory(gpu::g.device, &mai, nullptr, &mem);
    }
    if (r != VK_SUCCESS) {
        s.retry_serial = gpu::g.flushes + 16;
        c_chunk_failures.fetch_add(1, std::memory_order_relaxed);
        static std::atomic<int> said{0};
        if (said.fetch_add(1, std::memory_order_relaxed) < 6)
            host_log("sparse mirror: chunk allocation of %llu MiB failed (%d); ensure() will fail until a later recording retries",
                     static_cast<unsigned long long>(s.chunk_bytes >> 20), static_cast<int>(r));
        return -1;
    }
    Chunk c;
    c.memory = mem;
    c.size = s.chunk_bytes;
    c.pages = static_cast<std::uint32_t>(s.chunk_bytes / s.page);
    c.free_slots.reserve(c.pages);
    for (std::uint32_t i = c.pages; i-- > 0;) c.free_slots.push_back(i);
    s.chunks.push_back(std::move(c));
    s.chunk_bytes_held += s.chunk_bytes;
    const int ci = static_cast<int>(s.chunks.size()) - 1;
    s.cur_chunk = ci;
    return ci;
}

// A chunk to allocate pages from: a spare (kept for reuse; under pressure
// the spares past one kept are freed back to the driver first, so the
// mirror yields its room to the memory that ran short), a new one within
// the effective budget, or one freed by evicting the coldest safe chunk.
// One bounded wait for in-flight submissions when nothing is safe yet.
// `excl` is remapped if reclaiming moves a chunk (free_spare_at).
int get_chunk(std::vector<int>& excl) {
    refresh_effective();
    const bool pressure = gpu::g.vram_short.load(std::memory_order_relaxed) || s.chunk_bytes_held >= s.effective_budget;
    if (pressure) reclaim_spares(1, excl);
    int ci = spare_chunk();
    if (ci >= 0) return ci;
    if (s.chunk_bytes_held + s.chunk_bytes <= s.effective_budget) {
        ci = new_chunk();
        if (ci >= 0) return ci;
    }
    std::uint64_t done = done_snapshot();
    if (evict_locked(excl, done) && (ci = spare_chunk()) >= 0) return ci;
    reap_locked(done);
    if ((ci = spare_chunk()) >= 0) return ci;
    if (gpu::g.timeline && gpu::g.flushes && host_gpu_wait_completed(gpu::g.flushes, kWaitNs)) {
        done = done_snapshot();
        reap_locked(done);
        if ((ci = spare_chunk()) >= 0) return ci;
        if (evict_locked(excl, done) && (ci = spare_chunk()) >= 0) return ci;
    }
    return -1;
}

int pick_chunk() {
    const int n = static_cast<int>(s.chunks.size());
    if (!n) return -1;
    const int cur = s.cur_chunk >= 0 && s.cur_chunk < n ? s.cur_chunk : 0;
    for (int k = 0; k < n; ++k) {
        const int ci = (cur + k) % n;
        if (!s.chunks[ci].free_slots.empty()) {
            s.cur_chunk = ci;
            return ci;
        }
    }
    return -1;
}

}  // namespace

bool wanted() { return g_wanted; }

bool capable(VkPhysicalDevice phys, std::uint32_t family) {
    if (phys == VK_NULL_HANDLE) return false;
    VkPhysicalDeviceFeatures f{};
    vkGetPhysicalDeviceFeatures(phys, &f);
    if (!f.sparseBinding || !f.sparseResidencyBuffer) return false;
    std::uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
    if (family >= n) return false;
    std::vector<VkQueueFamilyProperties> props(n);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, props.data());
    if (!(props[family].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT)) return false;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    q.pNext = &f12;
    vkGetPhysicalDeviceFeatures2(phys, &q);
    return f12.bufferDeviceAddress == VK_TRUE;
}

bool init_locked() {
    if (s.inited) return active();
    s.inited = true;
    if (!g_wanted) return false;
    if (!gpu::g.sparse_mirror) {
        host_log("sparse mirror: BBHOST_SPARSE_MIRROR=1 but the sparse features stayed off at device creation (gpu: line above); mirror inactive");
        return false;
    }
    if (!gpu::g.device || !gpu::g.queue) {
        host_log("sparse mirror: no device/queue; mirror inactive");
        return false;
    }
    if (!capable(gpu::g.phys, gpu::g.family)) {
        host_log("sparse mirror: the device or its queue family lacks sparseBinding/sparseResidencyBuffer, bufferDeviceAddress or a SPARSE_BINDING queue; mirror inactive");
        return false;
    }
    if (host_gpu_device_lost()) return false;

    std::uint64_t want = kDefaultMirrorBytes;
    if (const std::uint64_t gib = env_u64("BBHOST_SPARSE_MIRROR_GIB", 0)) want = std::clamp(gib, 1ull, 64ull) << 30;
    // The budget and chunk size from the memory policy for this device
    // (host/memory_policy.h: the switches win on any device; unset, by the
    // device kind over the video memory free at the start - the driver's
    // budget for the heap now, `local_budget`, is that same figure made
    // exact, with the policy's start free behind it when it is unknown).
    const memory_policy::Policy& mp = host_gpu_memory_policy();
    const std::uint64_t local = gpu::g.local_budget ? gpu::g.local_budget : mp.free_at_start;
    const char* budget_env = std::getenv("BBHOST_SPARSE_MIRROR_MB");
    const char* chunk_env = std::getenv("BBHOST_SPARSE_MIRROR_CHUNK_MB");
    std::uint64_t budget = memory_policy::sparse_mirror_budget_bytes(mp.device, local, budget_env);
    budget = std::max<std::uint64_t>(budget, 16ull << 20);
    if (gpu::g.local_heap < gpu::g.mem_props.memoryHeapCount) {
        const std::uint64_t heap = gpu::g.mem_props.memoryHeaps[gpu::g.local_heap].size;
        if (heap) budget = std::min(budget, heap);
    }
    const std::uint64_t chunk_want = memory_policy::sparse_mirror_chunk_bytes(budget, chunk_env);

    // The covered guest range falls back whole when a driver cannot reserve
    // the asked size at once; covers() then reports the shorter end.
    std::vector<std::uint64_t> ladder;
    for (std::uint64_t size = want; size >= kMinMirrorBytes; size = size >= 2 * kMinMirrorBytes ? size / 2 : 0) {
        if (ladder.empty() || ladder.back() != size) ladder.push_back(size);
        if (size == kMinMirrorBytes) break;
    }
    if (ladder.empty() || ladder.back() != kMinMirrorBytes) ladder.push_back(kMinMirrorBytes);

    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    for (const std::uint64_t size : ladder) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
        bci.size = size;
        bci.usage = usage;
        VkBuffer buf = VK_NULL_HANDLE;
        if (vkCreateBuffer(gpu::g.device, &bci, nullptr, &buf) != VK_SUCCESS) continue;
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(gpu::g.device, buf, &req);
        std::uint64_t page = req.alignment;
        while (page && page < kMinPageBytes) page *= 2;
        const std::uint32_t type = page && page <= (64ull << 20) ? gpu::find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                                                                 : UINT32_MAX;
        const std::uint64_t usable = page ? size / page * page : 0;
        if (type == UINT32_MAX) {  // the same at every ladder size: no device-local type for the chunks
            vkDestroyBuffer(gpu::g.device, buf, nullptr);
            host_log("sparse mirror: no device-local memory type for its chunks (bits 0x%x, page %llu); mirror inactive",
                     req.memoryTypeBits, static_cast<unsigned long long>(page));
            return false;
        }
        if (!usable) {
            vkDestroyBuffer(gpu::g.device, buf, nullptr);
            continue;
        }
        s.buffer = buf;
        s.page = page;
        s.hi = usable;
        s.mem_type = type;
        break;
    }
    if (!s.buffer) {
        host_log("sparse mirror: the sparse buffer could not be made at any size from %llu GiB down to %llu MiB; mirror inactive",
                 static_cast<unsigned long long>(want >> 30), static_cast<unsigned long long>(kMinMirrorBytes >> 20));
        return false;
    }
    VkBufferDeviceAddressInfo bai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bai.buffer = s.buffer;
    s.address = vkGetBufferDeviceAddress(gpu::g.device, &bai);
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    const VkResult fr = s.address ? vkCreateFence(gpu::g.device, &fci, nullptr, &s.fence) : VK_ERROR_UNKNOWN;
    if (!s.address || fr != VK_SUCCESS) {
        host_log("sparse mirror: no device address (0x%llx) or bind fence (%d) for the buffer; mirror inactive",
                 static_cast<unsigned long long>(s.address), static_cast<int>(fr));
        vkDestroyBuffer(gpu::g.device, s.buffer, nullptr);
        s.buffer = VK_NULL_HANDLE;
        s.fence = VK_NULL_HANDLE;
        return false;
    }
    const std::uint32_t npages = static_cast<std::uint32_t>(s.hi / s.page);
    s.pages.assign(npages, Page{});
    s.bitmap.assign((npages + 63) / 64, 0);
    s.budget = std::max(budget, s.page);  // at least one page of budget, and a chunk that fits it
    s.chunk_bytes = (chunk_want + s.page - 1) / s.page * s.page;
    if (s.chunk_bytes > s.budget) s.chunk_bytes = s.budget / s.page * s.page;
    if (!s.chunk_bytes) s.chunk_bytes = s.page;
    refresh_effective();
    g_buffer.store(reinterpret_cast<std::uintptr_t>(s.buffer), std::memory_order_relaxed);
    g_base.store(s.address - s.lo, std::memory_order_relaxed);
    g_lo.store(s.lo, std::memory_order_relaxed);
    g_hi.store(s.hi, std::memory_order_relaxed);
    g_page.store(s.page, std::memory_order_relaxed);
    g_active.store(true, std::memory_order_release);
    host_log("sparse mirror: %llu GiB of guest addresses [0x%llx, 0x%llx), device page %llu KiB, buffer device address 0x%llx; "
             "chunks of %llu MiB, at most %llu MiB held (BBHOST_SPARSE_MIRROR_MB, else the memory policy for this device; "
             "trimmed live by the video memory free less the reserve)",
             static_cast<unsigned long long>(s.hi >> 30), static_cast<unsigned long long>(s.lo), static_cast<unsigned long long>(s.hi),
             static_cast<unsigned long long>(s.page >> 10), static_cast<unsigned long long>(s.address),
             static_cast<unsigned long long>(s.chunk_bytes >> 20), static_cast<unsigned long long>(s.budget >> 20));
    return true;
}

void shutdown_locked() {
    if (!s.inited || !g_active.exchange(false, std::memory_order_acq_rel)) return;
    if (gpu::g.device) {
        if (!host_gpu_device_lost()) {
            gpu::QueueGuard guard(kQueueSite);  // drains the submit thread, then holds the queue's lock
            vkDeviceWaitIdle(gpu::g.device);
        }
        for (Chunk& c : s.chunks) {
            if (c.memory) vkFreeMemory(gpu::g.device, c.memory, nullptr);
            c.memory = VK_NULL_HANDLE;
        }
        if (s.fence) vkDestroyFence(gpu::g.device, s.fence, nullptr);
        if (s.buffer) vkDestroyBuffer(gpu::g.device, s.buffer, nullptr);
    }
    host_log("sparse mirror: shut down (%llu chunks, %llu MiB held, %llu binds, %llu unbinds, %llu evictions, %llu failed ensures)",
             static_cast<unsigned long long>(s.chunks.size()), static_cast<unsigned long long>(s.chunk_bytes_held >> 20),
             static_cast<unsigned long long>(c_binds.load(std::memory_order_relaxed)),
             static_cast<unsigned long long>(c_unbinds.load(std::memory_order_relaxed)),
             static_cast<unsigned long long>(c_evicted.load(std::memory_order_relaxed)),
             static_cast<unsigned long long>(c_ensure_failures.load(std::memory_order_relaxed)));
    s.chunks.clear();
    s.pages.clear();
    s.bitmap.clear();
    s.scratch.clear();
    s.missing.clear();
    s.excl.clear();
    s.assigns.clear();
    s.buffer = VK_NULL_HANDLE;
    s.fence = VK_NULL_HANDLE;
    s.fence_signaled = false;
    s.dead = false;
    s.inited = false;
    s.chunk_bytes_held = 0;
    s.effective_budget = 0;
    s.next_gen = 0;
    s.cur_chunk = -1;
    s.address = 0;
    s.hi = 0;
    s.page = 0;
    s.budget = 0;
    s.chunk_bytes = 0;
    s.mem_type = UINT32_MAX;
    c_resident_pages.store(0, std::memory_order_relaxed);
    g_buffer.store(0, std::memory_order_relaxed);
    g_base.store(0, std::memory_order_relaxed);
    g_hi.store(0, std::memory_order_relaxed);
    g_page.store(0, std::memory_order_relaxed);
}

bool active() { return g_active.load(std::memory_order_acquire); }
VkBuffer buffer() { return reinterpret_cast<VkBuffer>(g_buffer.load(std::memory_order_relaxed)); }
VkDeviceAddress base() { return g_base.load(std::memory_order_relaxed); }
std::uint64_t guest_lo() { return g_lo.load(std::memory_order_relaxed); }
std::uint64_t guest_hi() { return g_hi.load(std::memory_order_relaxed); }
std::uint64_t page_bytes() { return g_page.load(std::memory_order_relaxed); }

bool covers(std::uint64_t va, std::uint64_t bytes) {
    if (!active()) return false;
    const std::uint64_t lo = g_lo.load(std::memory_order_relaxed), hi = g_hi.load(std::memory_order_relaxed);
    return va >= lo && va <= hi && bytes <= hi - va;
}

bool resident(std::uint64_t va, std::uint64_t bytes) {
    lock_held();
    if (!active() || s.dead) return false;
    if (bytes == 0) return range_covers(va, 0);
    if (!range_covers(va, bytes)) return false;
    std::uint32_t p0 = 0, p1 = 0;
    page_range(va, bytes, p0, p1);
    for (std::uint32_t p = p0; p < p1; ++p)
        if (!bit_set(p)) return false;
    return true;
}

bool ensure(std::uint64_t va, std::uint64_t bytes) {
    c_ensure_calls.fetch_add(1, std::memory_order_relaxed);
    lock_held();
    if (!active()) return false;
    if (bytes == 0) return range_covers(va, 0);
    if (!range_covers(va, bytes) || s.dead) {
        c_ensure_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (host_gpu_device_lost()) {
        s.dead = true;
        c_ensure_failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    std::uint32_t p0 = 0, p1 = 0;
    page_range(va, bytes, p0, p1);
    // One pass classifies the range into resident chunks (s.excl: never
    // evicted under this ensure), missing pages (s.missing) and the first
    // retired-but-unbound page's chunk, if any. The lists are the mirror's
    // (cleared here, capacity kept), so this pass allocates nothing.
    const auto classify = [&]() -> int {
        s.missing.clear();
        s.excl.clear();
        int zombie_chunk = -1;
        for (std::uint32_t p = p0; p < p1; ++p) {
            const Page& pg = s.pages[p];
            if (pg.state == PageState::kResident) {
                add_once(s.excl, pg.chunk);
            } else if (pg.state == PageState::kZombie) {
                if (zombie_chunk < 0) zombie_chunk = pg.chunk;
            } else {
                s.missing.push_back(p);
            }
        }
        return zombie_chunk;
    };
    int zombie_chunk = classify();
    if (s.missing.empty() && zombie_chunk < 0) {  // fully resident: pin and go (no reap, bind or wait)
        touch_chunks(s.excl);
        return true;
    }
    if (zombie_chunk >= 0) {
        // A retired page may still be referenced by an earlier submission:
        // it is rebound only once unbound at a safe point, never while in
        // flight. Reap what is already safe; if the retiring submission has
        // been handed over but not completed, wait once (bounded) for it.
        reap_locked(done_snapshot());
        zombie_chunk = classify();
        if (zombie_chunk >= 0 && gpu::g.timeline && gpu::g.flushes) {
            const Chunk& zc = s.chunks[zombie_chunk];
            if (zc.touch < gpu::g.flushes && host_gpu_wait_completed(zc.touch + 1, kWaitNs)) {
                reap_locked(done_snapshot());
                zombie_chunk = classify();
            }
        }
        if (zombie_chunk >= 0) {
            c_ensure_failures.fetch_add(1, std::memory_order_relaxed);
            static std::atomic<int> said{0};
            if (said.fetch_add(1, std::memory_order_relaxed) < 6)
                host_log("sparse mirror: page 0x%llx of [0x%llx, +%llu) is retired but not yet safely unbound; ensure fails, "
                         "the caller falls back",
                         static_cast<unsigned long long>(s.lo + static_cast<std::uint64_t>(p0) * s.page),
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
            return false;
        }
        if (s.missing.empty()) {
            touch_chunks(s.excl);
            return true;
        }
    }
    reap_locked(done_snapshot());  // freed slots elsewhere may serve this range now
    s.assigns.clear();
    const auto rollback = [&] {
        for (const Assign& a : s.assigns) {
            s.chunks[a.chunk].free_slots.push_back(a.slot);
            --s.chunks[a.chunk].pending;
        }
    };
    for (const std::uint32_t p : s.missing) {
        int ci = pick_chunk();
        if (ci < 0) ci = get_chunk(s.excl);
        if (ci < 0 || s.chunks[ci].free_slots.empty()) {
            rollback();
            c_ensure_failures.fetch_add(1, std::memory_order_relaxed);
            static std::atomic<int> said{0};
            if (said.fetch_add(1, std::memory_order_relaxed) < 6)
                host_log("sparse mirror: no chunk for page 0x%llx (budget %llu MiB, %llu held, nothing safe to evict); ensure fails, "
                         "the caller falls back",
                         static_cast<unsigned long long>(s.lo + static_cast<std::uint64_t>(p) * s.page),
                         static_cast<unsigned long long>(s.budget >> 20), static_cast<unsigned long long>(s.chunk_bytes_held >> 20));
            return false;
        }
        const std::uint32_t slot = s.chunks[ci].free_slots.back();
        s.chunks[ci].free_slots.pop_back();
        ++s.chunks[ci].pending;  // pinned against eviction, reap and freeing until the bind commits
        s.assigns.push_back({p, slot, ci});
        s.cur_chunk = ci;
    }
    s.scratch.clear();
    for (const Assign& a : s.assigns) {
        const VkDeviceSize res = static_cast<VkDeviceSize>(a.page) * s.page;
        const VkDeviceSize off = static_cast<VkDeviceSize>(a.slot) * s.page;
        const bool extend = !s.scratch.empty() && s.scratch.back().memory == s.chunks[a.chunk].memory &&
                            s.scratch.back().resourceOffset + s.scratch.back().size == res &&
                            s.scratch.back().memoryOffset + s.scratch.back().size == off;
        if (extend) {
            s.scratch.back().size += s.page;
        } else {
            VkSparseMemoryBind b{};
            b.resourceOffset = res;
            b.memoryOffset = off;
            b.memory = s.chunks[a.chunk].memory;
            b.size = s.page;
            b.flags = 0;
            s.scratch.push_back(b);
        }
    }
    if (!queue_binds(s.scratch)) {  // waited on inside: bound before any later consumer submission
        rollback();
        if (host_gpu_device_lost()) s.dead = true;
        c_ensure_failures.fetch_add(1, std::memory_order_relaxed);
        static std::atomic<int> said{0};
        if (said.fetch_add(1, std::memory_order_relaxed) < 6)
            host_log("sparse mirror: binding %zu entries for [0x%llx, +%llu) failed; ensure fails (pages already bound stay bound)",
                     s.scratch.size(), static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
        return false;
    }
    c_binds.fetch_add(s.scratch.size(), std::memory_order_relaxed);
    for (const Assign& a : s.assigns) {
        Page& pg = s.pages[a.page];
        pg.chunk = a.chunk;
        pg.slot = a.slot;
        pg.state = PageState::kResident;
        std::uint64_t gen = ++s.next_gen;
        if (!gen) gen = ++s.next_gen;  // wrapped: 0 stays reserved for nonresident
        pg.gen = gen;
        bit_set_at(a.page);
        Chunk& c = s.chunks[a.chunk];
        ++c.bound;
        --c.pending;
        c.residents.push_back(a.page);
        add_once(s.excl, a.chunk);
        c_resident_pages.fetch_add(1, std::memory_order_relaxed);
    }
    touch_chunks(s.excl);
    return true;
}

std::uint64_t generation(std::uint64_t va) {
    lock_held();
    if (!active() || s.dead) return 0;
    if (!range_covers(va, 1)) return 0;
    const std::uint32_t p = static_cast<std::uint32_t>((va - s.lo) / s.page);
    const Page& pg = s.pages[p];
    return pg.state == PageState::kResident ? pg.gen : 0;
}

bool retire(std::uint64_t va, std::uint64_t bytes) {
    lock_held();
    if (!active()) return false;
    if (bytes == 0) return range_covers(va, 0);
    if (!range_covers(va, bytes)) return false;
    if (s.dead) return true;  // the device is lost; the logical drop is all that remains
    std::uint32_t p0 = 0, p1 = 0;
    page_range(va, bytes, p0, p1);
    for (std::uint32_t p = p0; p < p1; ++p) {
        Page& pg = s.pages[p];
        if (pg.state != PageState::kResident) continue;
        pg.state = PageState::kZombie;
        pg.gen = 0;
        bit_clear_at(p);
        Chunk& c = s.chunks[pg.chunk];
        c.zombies.push_back(p);
        ++c.zombie;
        c_resident_pages.fetch_sub(1, std::memory_order_relaxed);
    }
    reap_locked(done_snapshot());  // unbinds now where the chunk is already safe; the rest at the next safe point
    return true;
}

Stats stats() {
    Stats out;
    out.guest_lo = s.lo;
    out.guest_hi = s.hi;
    out.page_bytes = s.page;
    out.budget_bytes = s.budget;
    out.chunk_bytes = s.chunk_bytes;
    out.chunks_held = s.chunks.size();
    out.chunk_bytes_held = s.chunk_bytes_held;
    out.resident_bytes = c_resident_pages.load(std::memory_order_relaxed) * s.page;
    out.binds = c_binds.load(std::memory_order_relaxed);
    out.unbinds = c_unbinds.load(std::memory_order_relaxed);
    out.evicted_chunks = c_evicted.load(std::memory_order_relaxed);
    out.chunk_alloc_failures = c_chunk_failures.load(std::memory_order_relaxed);
    out.ensure_calls = c_ensure_calls.load(std::memory_order_relaxed);
    out.ensure_failures = c_ensure_failures.load(std::memory_order_relaxed);
    out.chunks_freed = c_freed.load(std::memory_order_relaxed);
    out.budget_effective_bytes = s.effective_budget;
    return out;
}

}  // namespace sparse_mirror
