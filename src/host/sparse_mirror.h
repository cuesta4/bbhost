#pragma once

// A sparse Vulkan buffer that mirrors guest memory at the guest address:
// page [va, va + page) of the guest is the same offset in the buffer, pages
// are bound on demand from reusable device-memory chunks, and a shader or a
// draw reaches a guest byte through base() + va (the buffer's device address
// adjusted by the mirror's guest base). The consumer (the tracker and the
// upload, coherence, shader and draw integration above it) calls ensure()
// for a range, reads through that same address while the range stays
// resident, and asks generation() whether the binding it recorded against
// has been replaced; it serves ranges the mirror does not cover, or
// ensure() refused, the way it does today. One device address per guest
// address replaces a
// copy handle per range, as the buffer shadow's per-chunk mirrors do today.
//
// Default on NVIDIA, BBHOST_SPARSE_MIRROR=0/1 overrides. Off (or on a device/queue without sparse
// residency) every function reports inactive and the renderer is unchanged.
// BBHOST_SPARSE_MIRROR_MB=<n> caps the device memory the mirror's chunks may
// hold (counting spare chunks kept for reuse) and BBHOST_SPARSE_MIRROR_CHUNK_MB
// <n> sets the chunk size; unset, both come from the memory policy for the
// device (host/memory_policy.h sparse_mirror_budget_bytes: a quarter of the
// video memory free at the start on a roomy card, an eighth within tighter
// bounds on a small, tight or integrated one, the chunk a quarter of the
// budget). The cap is also trimmed live by the video memory actually free
// (the reserve kept back) and spare chunks are given back to the driver
// under that pressure; see "Budget" below. BBHOST_SPARSE_MIRROR_GIB=<n>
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
//   - ensure(), retire(), resident() and generation() must be called with
//     the renderer lock held (the recording thread holds it while it
//     records; the check is logged once when it is not). They bind and
//     unbind sparse pages, which the queue ordering below makes safe
//     against work already submitted; the page table and bitmap they touch
//     are under that lock.
//   - init_locked() and shutdown_locked() take the lock held as well, and
//     are the gpu.cpp init and exit paths' business, not a consumer's.
//
// Queue ordering and cost: binds and unbinds go through a QueueGuard, so
// they are submitted to the graphics queue behind every submission the
// submit thread was already handed, and ensure() does not return from a
// call that bound new pages until the bind fence has signalled: the binding
// is complete before any consumer submission recording afterwards can be
// handed to the queue, on any queue path (the submit thread, streamed
// recording, submission merging included). That fence wait is the one wait
// a binding ensure pays, and only when it binds: an ensure whose pages are
// all resident is one pass over the range's pages - no reap, no bind, no
// wait and no allocation (the scratch lists are the mirror's own, kept
// between calls). Correctness does not depend on the caller adding a wait.
//
// Pinning: ensure() pins every chunk its range touches for the recording in
// progress and the submission that recording becomes. A chunk touched in
// recording serial R (Gpu::flushes while R records) cannot be evicted,
// unbound or freed while R is still recording, nor while R's submission is
// in flight: it becomes reclaimable only once a later recording is under
// way and that submission has completed (its serial is behind the timeline
// count). Chunks holding pages assigned by an ensure still binding are
// likewise untouchable, so a pending assignment is never evicted from
// under its own bind. ensure() guarantees its range is resident when it
// returns true and pinned at least until the recording it was made in has
// been submitted and completed; after that, until a later ensure() evicts
// for room or a retire() drops it. covers() only says the range is inside
// the mirror.
//
// Retired pages: retire() (and eviction, which retires the victim chunk's
// pages) makes pages nonresident at once - resident() and generation() say
// so from that moment - but their sparse binding is dropped only at a safe
// point, once no submission that could read them is still in flight or
// recording. Until that unbind, ensure() of the same page fails rather than
// rebind a page in flight; it tries the unbind (one bounded timeline wait
// when the retiring submission has been handed over; none while it is
// still recording) and fails to the caller's fallback if the page is not
// safe yet. Unbinds are also deferred: retire() unbinds only what is
// already safe, and the rest at the next ensure()/retire() that finds them
// safe (or shutdown). resident() is the bitmap: a retired page reads
// nonresident from retire() on, safe point or not.
//
// Budget: the configured cap (above) counts every chunk held, spares
// included. The effective cap is re-read on the cold paths only (a new
// chunk is needed), from the video memory this process may still take less
// the reserve (memory_policy::sparse_mirror_effective_budget over
// vram_headroom/vram_reserve_bytes): when other memory has grown into the
// card, the mirror stops growing into the reserve, and under pressure -
// the effective cap reached, or an image has just found video memory full
// (Gpu::vram_short) - spare chunks beyond one kept for reuse are freed back
// to the driver. A spare is freed only when nothing is bound in it, nothing
// awaits unbind and no assignment is pending in it; its unbinds all
// completed when they were submitted, so the free cannot pull memory from
// under queued work. When the budget is full and a chunk is needed,
// ensure() may wait briefly (timeline semaphore, at most one wait) for an
// in-flight submission to complete and make a chunk evictable; it never
// evicts a page of the range it is ensuring, a pinned chunk or a chunk
// with pending assignments. The victim is the least frequently used safe
// chunk (ensure touches per chunk, the recording's own chunks pinned
// aside), the least recently touched first among equals.
//
// Generation: generation(va) is the binding generation of the page
// containing va - 0 when the page is nonresident (never bound, retired,
// evicted, outside the mirror, the mirror inactive or dead), else a value
// unique to that binding: every new binding of a page, whenever and
// wherever it happens, carries a generation no earlier binding of any page
// had in this mirror's life. A consumer that recorded against a page
// compares the generation it saw then with the one now: a mismatch (or 0)
// means the recorded binding may be gone and the work must not be submitted
// against the mirror address, or must be re-ensured first. resident() stays
// the cheap bitmap answer for "bound right now".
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

// Device default and environment override.
bool wanted(VkPhysicalDevice phys);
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
bool ensure(std::uint64_t va, std::uint64_t bytes);   // every page of the range resident (and pinned) on success
bool retire(std::uint64_t va, std::uint64_t bytes);   // drop the range's pages (unbound at the next safe point)
bool resident(std::uint64_t va, std::uint64_t bytes); // every page of the range bound right now
// The binding generation of the page containing va: 0 when nonresident,
// else unique to this binding (see the header comment). For the tracker to
// tell a binding it recorded against from one bound since.
std::uint64_t generation(std::uint64_t va);

struct Stats {
    std::uint64_t guest_lo = 0, guest_hi = 0, page_bytes = 0;
    std::uint64_t budget_bytes = 0, chunk_bytes = 0;       // configured cap and chunk size
    std::uint64_t chunks_held = 0, chunk_bytes_held = 0;   // device memory held, spare chunks included
    std::uint64_t resident_bytes = 0;
    std::uint64_t binds = 0, unbinds = 0;                  // sparse bind entries submitted
    std::uint64_t evicted_chunks = 0, chunk_alloc_failures = 0;
    std::uint64_t ensure_calls = 0, ensure_failures = 0;
    std::uint64_t chunks_freed = 0;              // spare chunks given back to the driver under pressure
    std::uint64_t budget_effective_bytes = 0;    // the budget as last trimmed by live pressure (0 until sized)
};
Stats stats();  // counters are atomic; the held/resident snapshot is read under the lock by the caller

}  // namespace sparse_mirror
