#pragma once

#include <cstdint>

namespace gpu {

// LutCopy2DTo3DCs / LutBlend2DTo3DCs turn the area's 16x256 RGBA8 palettes
// into the only 16³ RGBA32F texture in the game, sampled by ColorGrading.ppo.
inline bool grading_table(const std::uint32_t* t) {
    return (t[3] >> 28) == 10 && (t[2] & 0x3fff) == 15 && ((t[2] >> 14) & 0x3fff) == 15 && (t[4] & 0x1fff) == 15 &&
           ((t[1] >> 20) & 0x3f) == 14 && ((t[1] >> 26) & 0xf) == 7;
}

}  // namespace gpu
