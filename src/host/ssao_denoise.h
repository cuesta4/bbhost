#pragma once
// Half-resolution XeGTAO + spatial-temporal joint-bilateral upsampler/denoiser
// for Bloodborne's SSAO target (0b0acf50+cbbca5dc):
// - When BBHOST_GTAO!=0 (default on) and the camera is valid, skips Bloodborne's
//   PS4 SSAO draw and runs half-res XeGTAO (3-mip linear view-Z pyramid + 3x3
//   horizon search with world->view normal transform & spatio-temporal rotation).
// - Upsamples half-res AO -> full render resolution (R16_SFLOAT) via 5x5 depth-
//   aware joint bilateral + 3x3 full-res depth+normal polish + temporal reprojection,
//   feeding CompositeShadowMask and all deferred point/spot/line lights.
#include "host/gpu_internal.h"

#include <cstdint>

namespace gpu::ssao_denoise {

bool enabled();
bool gtao_enabled();
bool gtao_ready_locked();

// Produces the full-res denoised R16_SFLOAT AO view, cached per
// `(half_ssao.base, half_ssao.last_write)`. Returns VK_NULL_HANDLE on fallback.
VkImageView denoise_locked(const RtImage& half_ssao, const RtImage& half_depth, const RtImage& full_depth, const RtImage& full_normal,
                           bool reverse_z, float jx, float jy, std::uint64_t flip, void (*prepare_dispatch)());

void log_summary();
void shutdown_locked();

}  // namespace gpu::ssao_denoise
