#pragma once
// XeGTAO + spatial-temporal bilateral denoiser for Bloodborne's SSAO target
// (0b0acf50+cbbca5dc):
// - When BBHOST_GTAO!=0 (default on) and the camera is valid, skips Bloodborne's
//   PS4 SSAO draw and runs XeGTAO over a 4-mip linear view-Z pyramid with
//   min-diff depth-reconstructed geometric normals and 4-frame cyclic rotation.
// - Full-res mode (BBHOST_GTAO_FULLRES!=0, default on): runs 3x4 XeGTAO at full
//   render resolution and feeds the 3x3 bilateral + variance-guided temporal
//   pass directly, skipping the 5x5 upsample pass.
// - Half-res mode (BBHOST_GTAO_FULLRES=0) or game-SSAO fallback (BBHOST_GTAO=0):
//   upsamples half-res AO -> full render resolution (R16_SFLOAT) via 5x5 depth-
//   aware joint bilateral before the 3x3 bilateral + temporal pass.
// Output feeds CompositeShadowMask and all deferred point/spot/line lights.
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
