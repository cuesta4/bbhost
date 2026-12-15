#pragma once
// Spatial-temporal denoiser for Bloodborne's SSAO channel (channel R of the
// full-res SSAO+shadow target written by 8747a367+a291c498, preserving G/B/A),
// plus optional thin-foliage depth rejection in half-res SSAO (0b0acf50+cbbca5dc).
#include "host/gpu_internal.h"

#include <cstdint>

namespace gpu::ssao_denoise {

bool enabled();

// Runs a 2-pass compute denoiser (9-tap H bilateral + 9-tap V bilateral fused
// with camera-reprojected temporal accumulation) on `ssao`'s R channel, cached
// per `(ssao.base, ssao.last_write)`. Returns a GENERAL-layout RGBA8 view with
// denoised R and untouched G/B/A, or VK_NULL_HANDLE on fallback.
VkImageView denoise_locked(const RtImage& ssao, const RtImage& depth_snap, const RtImage& normal, bool reverse_z, float jx, float jy,
                           std::uint64_t flip, void (*prepare_dispatch)());

void note_coarse_depth_sub_locked();
void log_summary();
void shutdown_locked();

}  // namespace gpu::ssao_denoise
