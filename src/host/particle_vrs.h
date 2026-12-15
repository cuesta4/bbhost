#pragma once
// Filtered 2x2 VRS particle path: renders eligible blended particles into private
// full-size RGBA16F scratch fields at 2x2 and resolves them at 1x1 into the scene
// (and optional glow) with RGB-only writes and depth-aware bilateral filtering.
#include "host/gpu_internal.h"

#include <cstdint>

namespace gpu::particle_vrs {

struct BeginInfo {
    std::uint32_t width = 0, height = 0;
    std::uint32_t target_count = 0;  // 1 (scene) or 2 (scene + glow)
    RtImage* target[2]{};
    VkImageView target_view[2]{};
    RtImage* depth = nullptr;
    VkImageView depth_sample_view = VK_NULL_HANDLE;
    bool reverse_z = true;
};

bool active();

// Prepares private RGBA16F fields for `info`, records their UNDEFINED -> GENERAL
// transition, and returns their attachment views in `field_views[0..target_count-1]`.
bool begin_locked(const BeginInfo& info, VkImageView field_views[2]);

// Records a draw inside the open fx batch: expands the union resolve scissor, notes
// target-1 writes, and updates the scene-alpha diagnostic counters.
void note_draw_locked(const VkRect2D& scissor, std::uint8_t write_targets, bool writes_scene_alpha, std::uint32_t alpha_eq);

// Records a particle pipeline draw that stayed at 1x1 (cutout, depth-write, etc.).
void note_fallback_locked();

// Returns a 2x2 farthest-depth R32_SFLOAT view of `snap` for 2x2 VRS soft-particle
// draws, rebuilt at most once per `snap.last_write`. Calls `prepare_dispatch` (which
// must ensure recording is open and no render pass is active) before dispatching.
VkImageView coarse_depth_view_locked(const RtImage& snap, bool reverse_z, void (*prepare_dispatch)());

// Resolves the open fx batch into the real targets at 1x1 (RGB-only write mask) and
// ends the resolve pass. Caller must have ended the fx render pass before calling.
// Returns the number of real target bases written into `written_bases`.
std::uint32_t resolve_locked(bool end_barrier, std::uint64_t written_bases[2], std::uint64_t& sampled_depth_base,
                             void (*set_depth_read_only)(RtImage&));

void log_summary();
void shutdown_locked();

}  // namespace gpu::particle_vrs
