#pragma once
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <iterator>

namespace dlss_trace {
struct HdrStage {
    const char* name;
    unsigned width, height;
    const char* consumer;
    unsigned slot;
};
inline constexpr HdrStage hdr_stages[] = {
    {"input", 512, 342, nullptr, 0},
    {"dlss", 512, 384, nullptr, 0},
    {"pre_downsample", 512, 384, "4c37ae6d+4b766f62", 0},
    {"downsample", 384, 256, "7d668276+4eb5a42f", 0},
    {"extract", 160, 160, "16f68017+3c2b7974", 0},
    {"glare", 480, 480, "1ea5a07e+5e67d866", 2},
    // The glare pyramid's levels as its combine (554225f5) reads them; the
    // small ones whole.
    {"level0", 320, 320, "7d668276+554225f5", 0},
    {"level0b", 320, 320, "7d668276+554225f5", 1},
    {"level1", 262, 222, "7d668276+554225f5", 2},
    {"level2", 262, 222, "7d668276+554225f5", 3},
    {"level3", 132, 112, "7d668276+554225f5", 4},
    {"level4", 66, 56, "7d668276+554225f5", 5},
    {"level5", 34, 28, "7d668276+554225f5", 6},
    {"level6", 18, 14, "7d668276+554225f5", 7},
};
inline std::atomic<bool> hdr_requested{false};
inline bool hdr_active = false; // Under the GPU lock.
std::string hdr_directory();
inline const char* const dir = std::getenv("BBHOST_DLSS_TRACE");
inline const bool focus = dir && std::getenv("BBHOST_DLSS_FOCUS");
inline std::atomic<std::uint64_t> glare{0};
inline std::atomic<bool> requested{false};
inline std::atomic<unsigned> shifted{0}, unshifted{0}, mismatch{0};
inline bool created = false, evaluated = false, reset = false;
}

namespace gpu {
struct RtImage;
void hdr_yebis_locked(const RtImage& image, unsigned stage);
}
