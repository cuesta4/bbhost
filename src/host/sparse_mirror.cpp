// The sparse guest mirror's backend: one sparse buffer over guest addresses
// (host/sparse_mirror.h has the contract, the covered windows and the
// synchronization rules). Pages are bound on demand from reusable chunks
// under a device-memory budget, evicted oldest-first when the budget is
// full, and unbound only once no submission that could read them is still
// in flight or recording. Nothing reads through it yet; this is the device
// side the later upload/coherence/shader/draw integration builds on.

#include "host/sparse_mirror.h"

#include "host/gpu_internal.h"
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
constexpr std::uint64_t kDefaultChunkBytes = 256ull << 20;
constexpr std::uint64_t kWaitNs = 250000000ull;       // one bounded completion wait, when evicting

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
};
struct Chunk {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;                 // its allocation, pages * page_bytes
    std::uint32_t pages = 0;
    std::vector<std::uint32_t> free_slots; // chunk pages bound to no guest page
    std::vector<std::uint32_t> zombies;    // guest pages retired, awaiting a safe unbind
    std::uint32_t bound = 0;               // resident + zombie pages
    std::uint32_t zombie = 0;
    std::uint64_t touch = 0;               // last recording serial (Gpu::flushes) that used it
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
    int cur_chunk = -1;                 // fill hint: chunk the last allocation came from
    std::uint64_t retry_serial = 0;     // no new chunk allocation before this recording serial
    VkFence fence = VK_NULL_HANDLE;
    bool fence_signaled = false;        // the fence was waited on and may be reset now
    std::vector<VkSparseMemoryBind> scratch;
};
State s;

// Published for the lock-free queries; written before active() goes true.
std::atomic<bool> g_active{false};
std::atomic<std::uintptr_t> g_buffer{0};
std::atomic<std::uint64_t> g_base{0}, g_lo{0}, g_hi{0}, g_page{0};
std::atomic<std::uint64_t> c_resident_pages{0}, c_binds{0}, c_unbinds{0}, c_evicted{0}, c_chunk_failures{0},
    c_ensure_calls{0}, c_ensure_failures{0};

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

// A chunk's pages may be unbound when no submission that read them can still
// run: the last recording that touched it is behind the one now recording
// (touch < flushes, so the recording in progress cannot be reading it) and
// that submission has completed (touch < done, the timeline's count or the
// retired-submissions count).
bool chunk_safe(const Chunk& c) { return c.touch < gpu::g.flushes && c.touch < done_count(); }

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
void touch_range(std::uint32_t p0, std::uint32_t p1) {
    for (std::uint32_t p = p0; p < p1; ++p) {
        const Page& pg = s.pages[p];
        if (pg.state == PageState::kResident && pg.chunk >= 0) s.chunks[pg.chunk].touch = gpu::g.flushes;
    }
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
    VkBindSparseInfo bsi{};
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

// Unbinds one chunk's retired pages (coalesced; the caller gates on
// chunk_safe, shutdown does not use this) and gives their slots back.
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
        --c.bound;
    }
    c.zombie = 0;
    c.zombies.clear();
    s.cur_chunk = ci;
    return true;
}

void reap_locked() {
    for (std::size_t ci = 0; ci < s.chunks.size(); ++ci) {
        Chunk& c = s.chunks[ci];
        if (c.zombie && chunk_safe(c)) reap_chunk(static_cast<std::int32_t>(ci));
    }
}

int spare_chunk() {
    for (std::size_t ci = 0; ci < s.chunks.size(); ++ci) {
        const Chunk& c = s.chunks[ci];
        if (c.bound == 0 && c.zombie == 0) {
            s.cur_chunk = static_cast<int>(ci);
            return static_cast<int>(ci);
        }
    }
    return -1;
}

// Evicts the least recently touched safe chunk that holds no page of the
// caller's current range: its resident pages become zombies and are unbound
// at once (the chunk is safe, so the reap inside reap_chunk runs).
bool evict_locked(const std::vector<int>& excl) {
    int victim = -1;
    std::uint64_t oldest = ~0ull;
    for (std::size_t ci = 0; ci < s.chunks.size(); ++ci) {
        const Chunk& c = s.chunks[ci];
        if (!c.bound || c.zombie == c.bound || !chunk_safe(c)) continue;
        bool excluded = false;
        for (const int e : excl) excluded |= e == static_cast<int>(ci);
        if (!excluded && c.touch < oldest) {
            oldest = c.touch;
            victim = static_cast<int>(ci);
        }
    }
    if (victim < 0) return false;
    Chunk& c = s.chunks[victim];
    for (std::uint32_t p = 0; p < s.pages.size(); ++p) {
        Page& pg = s.pages[p];
        if (pg.chunk == victim && pg.state == PageState::kResident) {
            pg.state = PageState::kZombie;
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

// A chunk to allocate pages from: a spare (kept for reuse), a new one within
// the budget, or one freed by evicting the oldest safe chunk. One bounded
// wait for in-flight submissions when nothing is safe yet.
int get_chunk(const std::vector<int>& excl) {
    int ci = spare_chunk();
    if (ci >= 0) return ci;
    if (s.chunk_bytes_held + s.chunk_bytes <= s.budget) {
        ci = new_chunk();
        if (ci >= 0) return ci;
    }
    if (evict_locked(excl) && (ci = spare_chunk()) >= 0) return ci;
    reap_locked();
    if ((ci = spare_chunk()) >= 0) return ci;
    if (gpu::g.timeline && gpu::g.flushes && host_gpu_wait_completed(gpu::g.flushes, kWaitNs)) {
        reap_locked();
        if (evict_locked(excl) && (ci = spare_chunk()) >= 0) return ci;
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
    std::uint64_t budget;
    if (const std::uint64_t mb = env_u64("BBHOST_SPARSE_MIRROR_MB", 0)) {
        budget = std::max<std::uint64_t>(mb << 20, 16ull << 20);
    } else if (gpu::g.local_budget) {
        budget = std::clamp(gpu::g.local_budget / 4, 64ull << 20, 1ull << 30);
    } else {
        budget = 512ull << 20;
    }
    if (gpu::g.local_heap < gpu::g.mem_props.memoryHeapCount) {
        const std::uint64_t heap = gpu::g.mem_props.memoryHeaps[gpu::g.local_heap].size;
        if (heap) budget = std::min(budget, heap);
    }
    const std::uint64_t chunk_want =
        std::clamp(env_u64("BBHOST_SPARSE_MIRROR_CHUNK_MB", kDefaultChunkBytes >> 20), 16ull, 1024ull) << 20;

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
    g_buffer.store(reinterpret_cast<std::uintptr_t>(s.buffer), std::memory_order_relaxed);
    g_base.store(s.address - s.lo, std::memory_order_relaxed);
    g_lo.store(s.lo, std::memory_order_relaxed);
    g_hi.store(s.hi, std::memory_order_relaxed);
    g_page.store(s.page, std::memory_order_relaxed);
    g_active.store(true, std::memory_order_release);
    host_log("sparse mirror: %llu GiB of guest addresses [0x%llx, 0x%llx), device page %llu KiB, buffer device address 0x%llx; "
             "chunks of %llu MiB, at most %llu MiB held (BBHOST_SPARSE_MIRROR_MB, else a quarter of the video-memory budget). "
             "No consumer reads through it yet",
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
    s.buffer = VK_NULL_HANDLE;
    s.fence = VK_NULL_HANDLE;
    s.fence_signaled = false;
    s.dead = false;
    s.inited = false;
    s.chunk_bytes_held = 0;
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
    reap_locked();
    std::uint32_t p0 = 0, p1 = 0;
    page_range(va, bytes, p0, p1);
    std::vector<std::uint32_t> missing;
    std::vector<int> excl;  // chunks owning resident pages of this range: never evicted under it
    missing.reserve(p1 - p0);
    for (std::uint32_t p = p0; p < p1; ++p) {
        const Page& pg = s.pages[p];
        if (pg.state == PageState::kResident) {
            bool seen = false;
            for (const int e : excl) seen |= e == pg.chunk;
            if (!seen) excl.push_back(pg.chunk);
        } else {
            missing.push_back(p);
        }
    }
    if (missing.empty()) {
        touch_range(p0, p1);
        return true;
    }
    struct Assign {
        std::uint32_t page, slot;
        int chunk;
        int old_chunk = -1;      // the zombie slot this page replaces, or -1
        std::uint32_t old_slot = 0;
    };
    std::vector<Assign> assigns;
    assigns.reserve(missing.size());
    const auto rollback = [&] {
        for (const Assign& a : assigns) s.chunks[a.chunk].free_slots.push_back(a.slot);
    };
    for (const std::uint32_t p : missing) {
        int ci = pick_chunk();
        if (ci < 0) ci = get_chunk(excl);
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
        Assign a{p, slot, ci};
        const Page& pg = s.pages[p];
        if (pg.state == PageState::kZombie) {  // rebind replaces its old binding; detach at commit
            a.old_chunk = pg.chunk;
            a.old_slot = pg.slot;
        }
        assigns.push_back(a);
        s.cur_chunk = ci;
    }
    s.scratch.clear();
    for (const Assign& a : assigns) {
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
    if (!queue_binds(s.scratch)) {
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
    for (const Assign& a : assigns) {
        if (a.old_chunk >= 0) {
            // The bind just submitted replaced this page's zombie binding, so the old slot is
            // unbound on the device now: give it back at once and take the page off the old
            // chunk's zombie list, whose deferred unbind must never name this resource again.
            Chunk& oc = s.chunks[a.old_chunk];
            const auto it = std::find(oc.zombies.begin(), oc.zombies.end(), a.page);
            if (it != oc.zombies.end()) {
                oc.zombies.erase(it);
                --oc.zombie;
                oc.free_slots.push_back(a.old_slot);
                --oc.bound;
            }
        }
        Page& pg = s.pages[a.page];
        pg.chunk = a.chunk;
        pg.slot = a.slot;
        pg.state = PageState::kResident;
        bit_set_at(a.page);
        ++s.chunks[a.chunk].bound;
        c_resident_pages.fetch_add(1, std::memory_order_relaxed);
    }
    touch_range(p0, p1);
    return true;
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
        bit_clear_at(p);
        Chunk& c = s.chunks[pg.chunk];
        c.zombies.push_back(p);
        ++c.zombie;
        c_resident_pages.fetch_sub(1, std::memory_order_relaxed);
    }
    reap_locked();  // unbinds now where the chunk is already safe; the rest at the next safe point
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
    return out;
}

}  // namespace sparse_mirror
