// Vulkan NGX interface used by GOW3decomp. The driver exports the core,
// the feature runtime lives beside the game. No SDK or C++ ABI dependency.
#include "host/dlss.h"
#include "host/dlss_trace.h"
#include "core/config.h"
#include "log.h"

#if defined(_WIN32) || defined(__linux__)
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>
#include <type_traits>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace dlss {
namespace {
namespace fs = std::filesystem;
using Result = uint32_t;
struct Handle;
struct Params;
struct Common {
    const wchar_t* const* paths;
    uint32_t count;
    void* internal;
    void (*log)(const char*, int, int);
    int level;
    bool exclusive;
};
struct Resource {
    VkImageView view;
    VkImage image;
    VkImageSubresourceRange range;
    VkFormat format;
    uint32_t width, height;
    int type;
    bool writable;
};
static_assert(sizeof(Common) == 40 && offsetof(Common, log) == 24);
static_assert(sizeof(Resource) == 56 && offsetof(Resource, type) == 48);

bool failed(Result r) { return (r & 0xfff00000u) == 0xbad00000u; }

// NGX overloads are ordered by the driver's ABI, even in a MinGW build.
#ifdef _WIN32
constexpr int ptr = 0, integer = 3, number = 4, real = 6;
#else
constexpr int ptr = 7, integer = 4, number = 3, real = 1;
#endif
template<class T> void set(Params* p, const char* name, T value) {
    constexpr int slot = std::is_same_v<T, float> ? real : std::is_same_v<T, int> ? integer : std::is_same_v<T, unsigned> ? number : ptr;
    using Arg = std::conditional_t<slot == ptr, void*, T>;
    reinterpret_cast<void (*)(Params*, const char*, Arg)>((*reinterpret_cast<void***>(p))[slot])(p, name, value);
}
template<int slot, class T> bool get(Params* p, const char* name, T& value) {
    auto fn = reinterpret_cast<Result (*)(Params*, const char*, T*)>((*reinterpret_cast<void***>(p))[slot + 8]);
    return !failed(fn(p, name, &value));
}

struct Feature {
    Handle* handle{};
    Params* params{};
    uint64_t last{};
};
struct State {
    VkDevice device{};
    PFN_vkCmdPipelineBarrier barrier{};
    Result (*init)(uint64_t, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr,
                   PFN_vkGetDeviceProcAddr, unsigned, const Common*){};
    Result (*capabilities)(Params**){};
    Result (*allocate)(Params**){};
    Result (*destroy)(Params*){};
    Result (*create)(VkDevice, VkCommandBuffer, int, Params*, Handle**){};
    Result (*evaluate)(VkCommandBuffer, const Handle*, const Params*, void*){};
    Result (*release)(Handle*){};
    Result (*shutdown)(VkDevice, uint32_t*){};
    uint64_t frame{}, delay{};
    Feature active{};
    std::vector<Feature> retired;
    std::array<unsigned, 7> key{};
};
State ngx;
bool enabled;
VkDeviceCreateInfo request;
std::vector<const char*> extensions;

#ifdef _WIN32
HMODULE core() {
    wchar_t folder[MAX_PATH];
    DWORD bytes = sizeof(folder);
    const auto load = [](const fs::path& path) {
        return LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    };
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", L"FullPath", RRF_RT_REG_SZ,
                     nullptr, folder, &bytes) == ERROR_SUCCESS)
        if (auto lib = load(fs::path(folder) / "_nvngx.dll")) return lib;
    const UINT n = GetSystemDirectoryW(folder, MAX_PATH);
    if (!n || n >= MAX_PATH) return nullptr;
    std::error_code ec;
    fs::path newest;
    auto time = fs::file_time_type::min();
    fs::directory_iterator it(fs::path(folder) / "DriverStore/FileRepository", ec);
    for (; !ec && it != fs::directory_iterator{}; it.increment(ec)) {
        if (!it->path().filename().native().starts_with(L"nv")) continue;
        const auto file = it->path() / "_nvngx.dll";
        std::error_code error;
        const auto t = fs::last_write_time(file, error);
        if (!error && t > time) newest = file, time = t;
    }
    return newest.empty() ? nullptr : load(newest);
}
#else
void* core() {
    if (auto lib = dlopen("libnvidia-ngx.so.1", RTLD_NOW | RTLD_LOCAL)) return lib;
    return dlopen("libnvidia-ngx.so", RTLD_NOW | RTLD_LOCAL);
}
#endif

fs::path folder() {
    const char* env = std::getenv("BBHOST_DLSS_DIR");
    return fs::path(env && *env ? std::string(env) : config_exe_dir());
}
}  // namespace

bool installed() {
    std::error_code ec;
#ifdef _WIN32
    return fs::is_regular_file(folder() / "nvngx_dlss.dll", ec);
#else
    for (fs::directory_iterator it(folder(), ec); !ec && it != fs::directory_iterator{}; it.increment(ec))
        if (it->path().filename().native().starts_with("libnvidia-ngx-dlss.so")) return true;
    return false;
#endif
}

const VkDeviceCreateInfo* prepare(VkInstance instance, VkPhysicalDevice gpu, const VkDeviceCreateInfo* in) {
    enabled = false;
    const auto list = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        vkGetInstanceProcAddr(instance, "vkEnumerateDeviceExtensionProperties"));
    uint32_t count = 0;
    if (!list || list(gpu, nullptr, &count, nullptr) != VK_SUCCESS) return in;
    std::vector<VkExtensionProperties> available(count);
    if (list(gpu, nullptr, &count, available.data()) != VK_SUCCESS) return in;
    extensions.clear();
    for (unsigned i = 0; i < in->enabledExtensionCount; ++i) extensions.push_back(in->ppEnabledExtensionNames[i]);
    for (const char* name : {"VK_NVX_binary_import", "VK_NVX_image_view_handle"}) {
        if (std::none_of(available.begin(), available.end(), [&](const auto& e) { return !std::strcmp(name, e.extensionName); })) return in;
        if (std::none_of(extensions.begin(), extensions.end(), [&](const char* s) { return !std::strcmp(name, s); })) extensions.push_back(name);
    }
    request = *in;
    request.enabledExtensionCount = uint32_t(extensions.size());
    request.ppEnabledExtensionNames = extensions.data();
    enabled = true;
    return &request;
}
void device_done(VkResult result) { enabled &= result == VK_SUCCESS; }

void attach(VkInstance instance, VkPhysicalDevice gpu, VkDevice device, uint32_t frames, UpscalerCaps& caps) {
    if (!enabled) {
        caps.dlss_reason = "requires NVIDIA RTX and Vulkan NGX extensions";
        return;
    }
    auto lib = core();
    if (!lib) {
        caps.dlss_reason = "NVIDIA NGX driver component missing";
        return;
    }
#ifdef _WIN32
    const auto symbol = [lib](const char* name) { return reinterpret_cast<void*>(GetProcAddress(lib, name)); };
#else
    const auto symbol = [lib](const char* name) { return dlsym(lib, name); };
#endif
    auto& n = ngx;
    n.device = device;
    n.delay = frames + 2;
    n.barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(vkGetDeviceProcAddr(device, "vkCmdPipelineBarrier"));
    const auto bind = [&](auto& fn, const char* name) {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(symbol(name));
        return fn != nullptr;
    };
    if (!n.barrier || !bind(n.init, "NVSDK_NGX_VULKAN_Init_Ext2") ||
        !bind(n.capabilities, "NVSDK_NGX_VULKAN_GetCapabilityParameters") ||
        !bind(n.allocate, "NVSDK_NGX_VULKAN_AllocateParameters") || !bind(n.destroy, "NVSDK_NGX_VULKAN_DestroyParameters") ||
        !bind(n.create, "NVSDK_NGX_VULKAN_CreateFeature1") || !bind(n.evaluate, "NVSDK_NGX_VULKAN_EvaluateFeature") ||
        !bind(n.release, "NVSDK_NGX_VULKAN_ReleaseFeature") || !bind(n.shutdown, "NVSDK_NGX_VULKAN_Shutdown1")) {
        caps.dlss_reason = "driver lacks Vulkan NGX entry points";
        return;
    }
    const auto data = fs::path(config_user_dir()) / "ngx";
    std::error_code ec;
    fs::create_directories(data, ec);
    const auto wide = [](const fs::path& path) {
#ifdef _WIN32
        return path.wstring();
#else
        const auto chars = path.u32string();
        return std::wstring(chars.begin(), chars.end());
#endif
    };
    const auto dir = wide(folder());
    const auto exe = wide(fs::path(config_exe_dir()));
    const wchar_t* paths[] = {dir.c_str(), exe.c_str()};
    const Common common{paths, dir == exe ? 1u : 2u, nullptr, nullptr, 0, false};
    const Result result = n.init(231313132, wide(data).c_str(), instance, gpu, device, vkGetInstanceProcAddr, vkGetDeviceProcAddr, 0x15, &common);
    if (failed(result)) {
        host_log("dlss: NGX initialization failed (0x%08x)", result);
        caps.dlss_reason = "NGX initialization failed";
        return;
    }
    Params* p = nullptr;
    if (failed(n.capabilities(&p)) || !p) {
        caps.dlss_reason = "NGX capability query failed";
    } else {
        int i{};
        unsigned u{};
        float f{};
        // No void* probe parameter: Nsight Graphics' capture layer rejects NGX
        // void* parameters ("Unexpected NGX void* type") and blocks the capture.
        set(p, "bbhost.i", 123);
        set(p, "bbhost.u", 77u);
        set(p, "bbhost.f", 1.25f);
        if (!get<integer>(p, "bbhost.i", i) || i != 123 || !get<number>(p, "bbhost.u", u) || u != 77 ||
            !get<real>(p, "bbhost.f", f) || f != 1.25f)
            caps.dlss_reason = "incompatible NGX parameter interface";
        else if (!get<integer>(p, "SuperSampling.Available", i) || !i)
            caps.dlss_reason = get<integer>(p, "SuperSampling.NeedsUpdatedDriver", i) && i ? "update the NVIDIA driver" :
                               "check the DLSS runtime and RTX support";
        else caps.dlss = true;
        n.destroy(p);
    }
    if (!caps.dlss) {
        uint32_t reserved{};
        n.shutdown(device, &reserved);
    }
}

bool evaluate(VkCommandBuffer cb, const UpscaleCall& c) {
    auto& n = ngx;
    ++n.frame;
    while (!n.retired.empty() && n.frame > n.retired.front().last + n.delay) {
        n.release(n.retired.front().handle);
        n.destroy(n.retired.front().params);
        n.retired.erase(n.retired.begin());
    }
    // bbhost resolves the linear scene before tonemapping. Use NGX's HDR auto exposure.
    constexpr int hdr = 1, low_res_mv = 2, inverted = 8, auto_exposure = 64;
    const unsigned flags = hdr | low_res_mv | auto_exposure | (c.depth_inverted ? inverted : 0);
    constexpr int quality[] = {5, 2, 1, 0};  // DLAA, quality, balanced, performance
    // The preset hint as asked: NGX's number (10 J, 11 K, 12 L, 13 M), or 0
    // NGX's default (Automatic) passed through as NGX defines it. It stays
    // part of the key, so any change - DLAA included - makes a new feature
    // and retires the old one once the GPU is done with it (above).
    const unsigned preset = c.dlss_preset;
    const std::array<unsigned, 7> key{c.render_w, c.render_h, c.output_w, c.output_h, c.quality, preset, flags};
    const bool create = !n.active.handle || key != n.key;
    if (create) {
        Feature fresh;
        if (failed(n.allocate(&fresh.params)) || !fresh.params) return false;
        Params* p = fresh.params;
        set(p, "CreationNodeMask", 1u);
        set(p, "VisibilityNodeMask", 1u);
        set(p, "Width", c.render_w);
        set(p, "Height", c.render_h);
        set(p, "OutWidth", c.output_w);
        set(p, "OutHeight", c.output_h);
        set(p, "PerfQualityValue", quality[std::min(3u, c.quality)]);
        set(p, "DLSS.Feature.Create.Flags", int(flags));
        set(p, "DLSS.Enable.Output.Subrects", 0);
        for (const char* name : {"DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality", "DLSS.Hint.Render.Preset.Balanced",
                                 "DLSS.Hint.Render.Preset.Performance", "DLSS.Hint.Render.Preset.UltraPerformance",
                                 "DLSS.Hint.Render.Preset.UltraQuality"}) set(p, name, preset);
        const Result r = n.create(n.device, cb, 1, p, &fresh.handle);
        if (failed(r) || !fresh.handle) {
            n.destroy(p);
            host_log("dlss: feature creation failed (0x%08x)", r);
            return false;
        }
        if (n.active.handle) n.retired.push_back(n.active);
        n.active = fresh;
        n.key = key;
        // Asked for, not claimed: the hints are NGX's to honor or ignore.
        if (preset == 0)
            host_log("dlss: %ux%u -> %ux%u, preset hint: automatic (NGX default)", c.render_w, c.render_h, c.output_w, c.output_h);
        else
            host_log("dlss: %ux%u -> %ux%u, preset hint %c", c.render_w, c.render_h, c.output_w, c.output_h,
                     preset >= 1 && preset <= 26 ? int('A' + preset - 1) : '?');
    }
    n.active.last = n.frame;
    const UpscaleImage* images[]{&c.color, &c.depth, &c.motion, &c.output};
    const char* names[]{"Color", "Depth", "MotionVectors", "Output"};
    VkImageMemoryBarrier barriers[4]{};
    Resource resources[4]{};
    Params* p = n.active.params;
    for (int i = 0; i < 4; ++i) {
        const auto& im = *images[i];
        const bool out = i == 3;
        const bool depth = i == 1 && im.format != VK_FORMAT_R32_SFLOAT;
        const VkImageAspectFlags aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        resources[i] = {im.view, im.image, {aspect, 0, 1, 0, 1}, im.format, out ? c.output_w : c.render_w,
                        out ? c.output_h : c.render_h, 0, out};
        set(p, names[i], &resources[i]);
        auto& b = barriers[i];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = im.layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = out ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_SHADER_READ_BIT;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = im.image;
        b.oldLayout = im.layout;
        b.newLayout = out ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.subresourceRange = resources[i].range;
        if (depth && im.format != VK_FORMAT_D32_SFLOAT && im.format != VK_FORMAT_D16_UNORM)
            b.subresourceRange.aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    const auto transition = [&] {
        n.barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 4, barriers);
    };
    set(p, "Jitter.Offset.X", c.jitter_x);
    set(p, "Jitter.Offset.Y", c.jitter_y);
    set(p, "MV.Scale.X", c.motion_scale);
    set(p, "MV.Scale.Y", c.motion_scale);
    set(p, "FrameTimeDeltaInMsec", c.frame_ms);
    set(p, "DLSS.Render.Subrect.Dimensions.Width", c.render_w);
    set(p, "DLSS.Render.Subrect.Dimensions.Height", c.render_h);
    set(p, "Sharpness", 0.f);
    set(p, "Reset", int(create || c.reset));
    dlss_trace::created = create;
    dlss_trace::reset = create || c.reset;
    dlss_trace::evaluated = true;
    transition();
    const Result r = n.evaluate(cb, n.active.handle, p, nullptr);
    for (auto& b : barriers) {
        std::swap(b.oldLayout, b.newLayout);
        if (b.newLayout == VK_IMAGE_LAYOUT_UNDEFINED) b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcAccessMask = b.dstAccessMask;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    }
    transition();
    if (failed(r)) host_log("dlss: evaluation failed (0x%08x)", r);
    return !failed(r);
}
}  // namespace dlss
#endif
