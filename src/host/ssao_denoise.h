#pragma once
// Spatial-temporal joint-bilateral upsampler & denoiser for Bloodborne's
// half-res SSAO target (0b0acf50+cbbca5dc): upsamples 852x480 -> full render
// resolution (1704x960 R16F) using full-res depth/normal and camera-reprojected
// temporal accumulation, then feeds CompositeShadowMask and all deferred
// point/spot/line lights (every consumer reads .x via normalized UV Sample).
#include "host/gpu_internal.h"

#include <cstdint>

namespace gpu::ssao_denoise {

bool enabled();

// Upsamples and denoises `half_ssao` (R channel) + `half_depth` to full
// `full_depth` resolution, cached per `(half_ssao.base, half_ssao.last_write)`.
// Returns a GENERAL-layout full-res R16_SFLOAT view, or VK_NULL_HANDLE on fallback.
VkImageView denoise_locked(const RtImage& half_ssao, const RtImage& half_depth, const RtImage& full_depth, const RtImage& full_normal,
                           bool reverse_z, float jx, float jy, std::uint64_t flip, void (*prepare_dispatch)());

void log_summary();
void shutdown_locked();

}  // namespace gpu::ssao_denoise
