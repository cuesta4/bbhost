#pragma once

// A sparse Vulkan buffer that mirrors guest memory at the guest address:
// page [va, va + page) of the guest is the same offset in the buffer, pages
// are bound on demand from reusable device-memory chunks, and a shader or a
// draw reaches a guest byte through base() + va (the buffer's device address
// adjusted by the mirror's guest base). Nothing in the renderer reads
// through it yet: the upload, coherence, shader and draw consumers are
// integrated by the caller of this backend later. It exists so that those
// consumers have one device address per guest address instead of a copy
// handle per range, as the buffer shadow's per-chunk mirrors do today.
//
// Opt-in: BBHOST_SPARSE_MIRROR=1. Off (or on a device/queue without sparse
// residency) every function reports inactive and the renderer is unchanged.
// BBHOST_SPARSE_MIRROR_MB=<n> caps the device memory the mirror's chunks may
// hold (counting spare chunks kept for reuse); BBHOST_SPARSE_MIRROR_CHUNK_MB
// <n> sets the chunk size (default 256 MiB); BBHOST_SPARSE_MIRROR_GIB=<n>
// asks for a mirror of that many GiB of guest address space (default 16, see
// the range below).
//
// Guest address range covered, from the windows kernel.cpp reserves: the
// eboot image at its preferred slide (0x400000) or its fallback home
// (0x300000000, 256 MiB reserved), and the CPU direct-memory window
// (0x100000000 + phys, up to 0x1f0000000 of phys). The mirror starts at guest
// 0 and is 16 GiB by default, which covers both windows whole. When a driver
// cannot reserve 16 GiB at once the size halves, down to 256 MiB, and
// covers() says where it ends; a range past the end is the caller's to serve
// another way. Two windows are outside any size tried here: the GPU alias of
// direct memory (0xff00000000 + phys, near the top of the 40-bit Gnm space)
// and the host mappings at 0xc000000000 and up. An alias address reaches the
// mirror by translation to its CPU address (0x100000000 + phys) before
// ensure(); the host mappings stay with the imports.
//
// Synchronization: BBHost's renderer lock (Gpu::mu) is the contract, as for
// the rest of gpu.cpp's state and the buffer shadow.
//   - active(), buffer(), base(), guest_lo(), guest_hi(), page_bytes() and
//     covers() may be called from any thread: they read atomics published
//     once at init and cleared at shutdown. buffer()'s handle is stable
//     while active() holds; it is destroyed only by shutdown_locked() under
//     the lock after the device goes idle, so a lock-free reader must not
//     keep using the handle across a shutdown (the renderer ends there).
//   - ensure(), retire() and resident() must be called with the renderer
//     lock held (the recording thread holds it while it records; the check
//     is logged once when it is not). They bind and unbind sparse pages,
//     which the queue ordering below makes safe against work already
//     submitted; the page table and bitmap they touch are under that lock.
//   - init_locked() and shutdown_locked() take the lock held as well, and
//     are the gpu.cpp init and exit paths' business, not a consumer's.
//
// Queue ordering and cost: binds and unbinds go through a QueueGuard, so
// they are submitted to the graphics queue behind every submission the
// submit thread was already handed, and ensure() does not return from a
// call that bound new pages until the bind fence has signalled: the pages
// are resident for any submission made afterwards, on any queue path (the
// submit thread, streamed recording, submission merging included). That is
// a wait per ensure-that-binds, not per draw: an ensure whose pages are all
// resident is a bitmap walk. A later integration may replace the fence wait
// with a semaphore the flush path waits on, as the buffer shadow's binds do;
// until then correctness does not depend on the caller adding a wait.
//
// Residency is a cache, not a pin. ensure() guarantees its range is resident
// when it returns true and until a later ensure() evicts for room or a
// retire() drops it; covers() only says the range is inside the mirror.
// Eviction and retire never unbind a page a submitted or still-recording
// submission may read: a chunk is reclaimable only once the last submission
// that touched it has completed and a later submission is recording, and
// pages retired before that are unbound at the next safe point (the next
// ensure()/retire() that finds them safe, or shutdown). ensure() may wait
// briefly for that completion (timeline semaphore, at most one wait) when
// the budget is full; it never evicts a page of the range it is ensuring.
//
// Errors: ensure() binds what it can and returns false when the range is
// outside the mirror, the budget is spent with nothing safe to evict, a
// chunk allocation fails (retried after a backoff of recordings), a bind
// fails, or the device is lost. Pages bound before the failure stay bound
// and tracked; the caller must not read the part that failed and may call
// ensure() again later. A failed bind on a lost device poisons the mirror
// (ensure() fails from then on; shutdown still frees everything).

#include <vulkan/vulkan.h>

#include <cstdint>

namespace sparse_mirror {

// BBHOST_SPARSE_MIRROR=1 (any thread; read once).
bool wanted();
// Whether `phys` and the queue family `family` can host the mirror: the
// sparseBinding and sparseResidencyBuffer features, bufferDeviceAddress
// (Vulkan 1.2), and VK_QUEUE_SPARSE_BINDING_BIT on the family the renderer
// submits to. Asked before the device is made so gpu.cpp can enable the
// features, and again at init.
bool capable(VkPhysicalDevice phys, std::uint32_t family);

// Makes the mirror buffer (renderer lock held, device and queue ready; the
// gpu.cpp init path calls it after the device-local budget is known).
// False leaves the mirror inactive and the renderer untouched; it never
// fails the caller's init.
bool init_locked();
// Frees every chunk and the buffer (renderer lock held; idempotent). Waits
// for the device to go idle first, unless it is lost, where the handles are
// simply destroyed. The exit path calls it; there is no other teardown.
void shutdown_locked();

// Lock-free queries (see the header comment).
bool active();
VkBuffer buffer();          // VK_NULL_HANDLE when inactive
VkDeviceAddress base();     // device address of guest_lo(); 0 when inactive
std::uint64_t guest_lo();   // 0: the mirror starts at guest address 0
std::uint64_t guest_hi();   // one past the last covered guest byte (0 when inactive)
std::uint64_t page_bytes(); // the sparse device page binds go by (0 when inactive)
bool covers(std::uint64_t va, std::uint64_t bytes);  // [va, va+bytes) inside the mirror

// Under the renderer lock (see the header comment).
bool ensure(std::uint64_t va, std::uint64_t bytes);   // every page of the range resident on success
bool retire(std::uint64_t va, std::uint64_t bytes);   // drop the range's pages (unbound at the next safe point)
bool resident(std::uint64_t va, std::uint64_t bytes); // every page of the range bound right now

struct Stats {
    std::uint64_t guest_lo = 0, guest_hi = 0, page_bytes = 0;
    std::uint64_t budget_bytes = 0, chunk_bytes = 0;       // configured cap and chunk size
    std::uint64_t chunks_held = 0, chunk_bytes_held = 0;   // device memory held, spare chunks included
    std::uint64_t resident_bytes = 0;
    std::uint64_t binds = 0, unbinds = 0;                  // sparse bind entries submitted
    std::uint64_t evicted_chunks = 0, chunk_alloc_failures = 0;
    std::uint64_t ensure_calls = 0, ensure_failures = 0;
};
Stats stats();  // counters are atomic; the held/resident snapshot is read under the lock by the caller

}  // namespace sparse_mirror
