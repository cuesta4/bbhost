#include "host/upscaler.h"
#include "host/dlss.h"

#include "bbhost_version.h"
#include "core/config.h"
#include "host/plugins.h"
#include "host/settings.h"
#include "log.h"

#include <cmath>
#include <cstdlib>
#include <string>

namespace {

// The method asked for, run here or not: BBHOST_UPSCALE over Graphics >
// Upscaling (the settings' 0 off, 1 DLSS, 2 FSR, 3 FSR 3, 4 TAA).
int method_asked() {
    static const int env = [] {
        const char* e = std::getenv("BBHOST_UPSCALE");
        if (!e || !*e) return -1;
        const std::string v = e;
        return v == "dlss" ? 1 : v == "fsr" || v == "fsr3" ? 2 : v == "taa" ? kUpscaleTaa : 0;
    }();
    if (env >= 0) return env;
    const int setting = host_settings_ref().upscaler;
    return setting == 3 ? 2 : setting == 4 ? kUpscaleTaa : setting;
}

float halton(std::uint32_t i, std::uint32_t base) {
    float f = 1.0f, r = 0.0f;
    for (; i; i /= base) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
    }
    return r;
}

// TAA's jitter: Halton (2, 3) over 8 phases, centred, never phase 0 (the
// centre itself); and its LOD bias, none (Numity1504's step 9: the negative
// bias is for upscaling only).
void taa_jitter(std::uint32_t frame, float* x, float* y) {
    const std::uint32_t phase = frame % 8 + 1;
    *x = halton(phase, 2) - 0.5f;
    *y = halton(phase, 3) - 0.5f;
}
constexpr float kTaaMipBias = 0.0f;

}  // namespace

#if defined(_WIN32) || defined(__linux__)
#if defined(_WIN32)
#include <windows.h>
#endif

#include "host/upscaler_ffx.h"
#include "upscaler_bridge.h"

#include <algorithm>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace {

// FSR 4 uses the vendor bridge on AMD. Never let it initialize NGX on NVIDIA.
const ub_api* g_ub = nullptr;
ub_context* g_ctx = nullptr;
bool g_attached = false, g_enabled = false;
std::mutex g_caps_mu;
UpscalerCaps g_caps;  // under g_caps_mu
// Its two methods' availability, read at every draw (upscaler_method) without
// the lock or a copy of the caps' four strings: the copy's allocations and the
// lock's contention between the run parts were ~4% of the command processor.
std::atomic<bool> g_caps_dlss{false}, g_caps_fsr{false};

void UB_CALL bridge_log(void*, int32_t level, const char* line) {
    host_log("upscaler: %s%s", level == UB_LOG_ERROR ? "error: " : level == UB_LOG_WARNING ? "warning: " : "", line);
}

// upscaler_open has run: from then on the device's caps say what can run.
std::atomic<bool> g_tried{false};

// bbhost's FidelityFX library beside the executable (FSR 3, host/upscaler_ffx.h).
bool ffx_beside_exe() {
    static const bool beside = [] {
        std::error_code ec;
        return std::filesystem::is_regular_file(std::filesystem::path(config_exe_dir()) / kFfxLibrary, ec);
    }();
    return beside;
}

// FSR 3: bbhost's FidelityFX library, opened through its table (its own lines say what it found).
bool open_fsr(const std::string& dir) {
    if (!ffx_beside_exe()) {
        host_log("upscaler: no %s beside bbhost (%s): FSR 3 is not available", kFfxLibrary, dir.c_str());
        return false;
    }
    const ub_api* api = upscaler_ffx_api();
    ub_open_desc od{};
    od.struct_size = sizeof(od);
    od.vendor_folder = dir.c_str();
    od.engine_version = BBHOST_VERSION;
    od.log = &bridge_log;
    if (!api || api->open_context(&od, &g_ctx) != UB_OK) {
        host_log("upscaler: FSR 3 is not available: %s", api ? api->last_error(nullptr) : "no FidelityFX path in this build");
        return false;
    }
    g_ub = api;
    return true;
}
#ifdef _WIN32
bool open_amd_bridge() {
    const std::filesystem::path dll = std::filesystem::path(config_exe_dir()) / "upscaler_bridge.dll";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(dll, ec)) {
        host_log("upscaler: no upscaler_bridge.dll beside bbhost.exe: FSR 4 is not available");
        return false;
    }
    // Its own folder first for what it loads (the vendors' files beside it).
    HMODULE h = LoadLibraryExW(dll.wstring().c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!h) {
        host_log("upscaler: %s did not load (error %lu)", dll.string().c_str(), GetLastError());
        return false;
    }
    auto get_api = reinterpret_cast<PFN_ub_get_api>(reinterpret_cast<void*>(GetProcAddress(h, "ub_get_api")));
    const ub_api* api = get_api ? get_api(UB_API_VERSION) : nullptr;
    if (!api) {
        host_log("upscaler: %s is not a bridge of API %u", dll.string().c_str(), UB_API_VERSION);
        return false;
    }
    const std::string folder = dll.parent_path().string();
    ub_open_desc od{};
    od.struct_size = sizeof(od);
    od.vendor_folder = folder.c_str();
    od.engine_version = BBHOST_VERSION;
    od.log = &bridge_log;
    if (api->open_context(&od, &g_ctx) != UB_OK) {
        host_log("upscaler: the bridge did not open: %s", api->last_error(nullptr));
        return false;
    }
    g_ub = api;
    host_log("upscaler: %s loaded", dll.string().c_str());
    return true;
}
#endif
}  // namespace

bool upscaler_open() {
    g_tried.store(true, std::memory_order_release);
    const char* e = std::getenv("BBHOST_UPSCALER");
    g_enabled = !(e && *e == '0');
    if (!g_enabled) return false;
#ifdef _WIN32
    return true;  // choose the FSR implementation once the GPU is known
#else
    return open_fsr(config_exe_dir()) || dlss::installed();
#endif
}

const VkInstanceCreateInfo* upscaler_prepare_instance(const VkInstanceCreateInfo* in) {
    const VkInstanceCreateInfo* out = in;
    if (g_ub) g_ub->prepare_instance(g_ctx, vkGetInstanceProcAddr, in, &out);
    return out ? out : in;
}
void upscaler_instance_done(VkResult result) {
    if (g_ub) g_ub->instance_done(g_ctx, result);
}
bool upscaler_instance_retry(const VkInstanceCreateInfo* in, const VkInstanceCreateInfo* used) { return used != in; }

const VkDeviceCreateInfo* upscaler_prepare_device(VkInstance instance, VkPhysicalDevice phys, const VkDeviceCreateInfo* in) {
    if (!g_enabled) return in;
    VkPhysicalDeviceProperties props{};
    auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties"));
    if (properties) properties(phys, &props);
#ifdef _WIN32
    if (props.vendorID == 0x1002 && open_amd_bridge()) {
        const VkDeviceCreateInfo* out = in;
        g_ub->prepare_device(g_ctx, instance, phys, in, &out);
        return out ? out : in;
    }
    if (ffx_beside_exe()) open_fsr(config_exe_dir());
#endif
    return props.vendorID == 0x10de ? dlss::prepare(instance, phys, in) : in;
}

void upscaler_device_done(VkResult r) {
    dlss::device_done(r);
    if (g_ub) g_ub->device_done(g_ctx, r);
}

void upscaler_attach(VkInstance instance, VkPhysicalDevice phys, VkDevice device, std::uint32_t frames_in_flight) {
    ub_device_desc dd{};
    dd.struct_size = sizeof(dd);
    dd.frames_in_flight = frames_in_flight;
    dd.instance = instance;
    dd.physical_device = phys;
    dd.device = device;
    dd.get_instance_proc_addr = vkGetInstanceProcAddr;
    dd.get_device_proc_addr = vkGetDeviceProcAddr;
    UpscalerCaps c;
    if (g_enabled) dlss::attach(instance, phys, device, frames_in_flight, c);
    else c.dlss_reason = "disabled by BBHOST_UPSCALER";
    host_log("upscaler: native DLSS %s", c.dlss ? "available" : c.dlss_reason.c_str());
    c.fsr_reason = "no " + std::string(kFfxLibrary) + " beside bbhost";
    if (g_ub && g_ub->attach_device(g_ctx, &dd) != UB_OK) {
        c.fsr_reason = g_ub->last_error(g_ctx);
    } else if (g_ub) {
        g_attached = true;
        ub_caps caps{};
        caps.struct_size = sizeof(caps);
        if (g_ub->get_caps(g_ctx, &caps) == UB_OK) {
            c.fsr_loaded = true;
            c.fsr = caps.fsr_available != 0;
            c.fsr4 = caps.fsr4_available != 0;
            c.fsr_versions = caps.fsr_versions;
            c.fsr_reason = caps.fsr_reason;
        }
    }
    c.loaded = c.dlss;
    host_log("upscaler: FSR %s", c.fsr ? c.fsr_versions.c_str() : c.fsr_reason.c_str());
    std::lock_guard<std::mutex> lk(g_caps_mu);
    g_caps = c;
    g_caps_dlss.store(c.dlss, std::memory_order_relaxed);
    g_caps_fsr.store(c.fsr, std::memory_order_relaxed);
}

UpscalerCaps upscaler_caps() {
    std::lock_guard<std::mutex> lk(g_caps_mu);
    return g_caps;
}

bool upscaler_wants_compute_derivatives() {
#if defined(_WIN32)
    return g_enabled && ffx_beside_exe();
#else
    return g_ub != nullptr;
#endif
}

namespace {
std::atomic<bool> g_failed{false};  // an evaluate failed: the plain picture from then on
}  // namespace

// BBsuite's layer beside the exe (a vulkan-1.dll whose version resource's
// ProductName does not start with "Vulkan": not the loader). It runs its own
// TAA and jitter, so ours stays off with it - the bridge's UB_ERR_BLOCKED for
// TAA, which has no bridge to ask (Numity1504's step 9, "Only one AA") -
// unless a plugin leaves the anti-aliasing to bbhost (plugin API 27,
// host/plugins.h): then the layer is that plugin's, and runs no TAA of its own.
// BBHOST_UPSCALE_LAYER=1 (a test): as if one were there, on any platform.
static bool layer_test() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_UPSCALE_LAYER");
        const bool layer = e && e[0] == '1';
        if (layer)
            host_log("upscaler: BBHOST_UPSCALE_LAYER=1: as if a Vulkan layer were beside bbhost - TAA stays off unless a plugin leaves "
                     "the anti-aliasing to bbhost");
        return layer;
    }();
    return on;
}
#if defined(_WIN32)
bool bbsuite_layer_present() {
    if (layer_test()) return true;
    static const bool present = [] {
        wchar_t exe[MAX_PATH];
        const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
        if (!n || n >= MAX_PATH) return false;
        const std::filesystem::path dll = std::filesystem::path(exe).parent_path() / L"vulkan-1.dll";
        std::error_code ec;
        if (!std::filesystem::exists(dll, ec)) return false;
        DWORD handle = 0;
        const DWORD size = GetFileVersionInfoSizeW(dll.c_str(), &handle);
        std::wstring product;
        if (size) {
            std::vector<unsigned char> info(size);
            struct Lang {
                WORD lang, page;
            }* langs = nullptr;
            UINT len = 0;
            if (GetFileVersionInfoW(dll.c_str(), 0, size, info.data()) &&
                VerQueryValueW(info.data(), L"\\VarFileInfo\\Translation", reinterpret_cast<void**>(&langs), &len) && len >= sizeof(Lang)) {
                wchar_t key[64];
                swprintf(key, 64, L"\\StringFileInfo\\%04x%04x\\ProductName", langs[0].lang, langs[0].page);
                wchar_t* name = nullptr;
                if (VerQueryValueW(info.data(), key, reinterpret_cast<void**>(&name), &len) && name && len) product = name;
            }
        }
        const bool other = product.rfind(L"Vulkan", 0) != 0;
        host_log("upscaler: a vulkan-1.dll beside bbhost.exe (%ls): %s", product.empty() ? L"no product name" : product.c_str(),
                 other ? "BBsuite's or another layer - TAA stays off (it runs its own) unless a plugin leaves the anti-aliasing to bbhost"
                       : "the Vulkan loader");
        return other;
    }();
    return present;
}
#else
bool bbsuite_layer_present() { return layer_test(); }  // (BBsuite is a Windows layer)
#endif

bool upscaler_layer_blocks_taa() { return bbsuite_layer_present() && plugins_aa_claim() != kAaLeave; }

bool upscaler_offered(int index) {
#if defined(_WIN32)
    return index >= 0 && index <= 4;
#else
    if (index == 0 || index == 1) return true;  // Off, TAA
    const bool tried = g_tried.load(std::memory_order_acquire);
    // FSR 3: the device's answer, or before there is one (the setup window) bbhost's FidelityFX library beside bbhost.
    if (index == 2) return tried ? g_caps_fsr.load(std::memory_order_relaxed) : ffx_beside_exe();
    if (index != 4) return false;  // FSR 4: AMD's Windows library's alone
    // DLSS: the device's answer, or before there is one the runtime beside bbhost.
    return tried ? g_caps_dlss.load(std::memory_order_relaxed) : dlss::installed();
#endif
}

int upscaler_method() {
    // A plugin that does the anti-aliasing itself (plugin API 27,
    // host/plugins.h): none of bbhost's runs while it is on - and so no jitter
    // and no mip bias either, which follow the method.
    const int claim = plugins_aa_claim();
    if (claim == kAaTake) return 0;
    // Chosen, it wins over a plugin's 3D at a size of its own (host/scene_look.h).
    // TAA is bbhost's own: it needs neither the bridge nor its caps - only no
    // BBsuite beside it, or a plugin that leaves the anti-aliasing to bbhost.
    const int asked = method_asked();
    if (asked == kUpscaleTaa) {
        if (!bbsuite_layer_present()) return kUpscaleTaa;
        if (claim != kAaLeave) return 0;
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            host_log("upscaler: a plugin leaves the anti-aliasing to bbhost: TAA runs beside the Vulkan layer");
        return kUpscaleTaa;
    }
    if (!asked || (asked == 2 && (!g_attached || g_failed.load(std::memory_order_relaxed)))) return 0;
    return (asked == 1 && g_caps_dlss.load(std::memory_order_relaxed)) || (asked == 2 && g_caps_fsr.load(std::memory_order_relaxed)) ? asked : 0;
}

void upscaler_jitter(int method, std::uint32_t quality, std::uint32_t output_w, std::uint32_t output_h, std::uint32_t frame, float* x,
                     float* y) {
    *x = *y = 0.0f;
    if (method == kUpscaleTaa) return taa_jitter(frame, x, y);
    if (!method || !output_w || !output_h) return;
    uint32_t w, h;
    upscaler_ffx::render_size(quality, output_w, output_h, &w, &h);
    upscaler_jitter_sized(method, w, output_w, frame, x, y);
}

float upscaler_mip_bias(int method, uint32_t quality, uint32_t output_w, uint32_t output_h) {
    uint32_t w, h;
    upscaler_ffx::render_size(quality, output_w, output_h, &w, &h);
    return upscaler_mip_bias_sized(method, w, output_w);
}

void upscaler_jitter_sized(int method, uint32_t render_w, uint32_t output_w, uint32_t frame, float* x, float* y) {
    *x = *y = 0;
    if (method == kUpscaleTaa) return taa_jitter(frame, x, y);
    if (!method || !render_w || !output_w) return;
    upscaler_ffx::jitter(frame, upscaler_ffx::jitter_phases(render_w, output_w), x, y);
}

float upscaler_mip_bias_sized(int method, uint32_t render_w, uint32_t output_w) {
    if (!method || !render_w || !output_w) return 0.f;
    // DLSS (especially Preset K) follows NVIDIA's log2(render/output) rule; FSR2's
    // extra -1.0 causes specular/normal aliasing and foliage shimmer in motion.
    const float extra = method == kUpscaleTaa ? kTaaMipBias : (method == 1 ? 0.f : -1.f);
    return float(std::log2(double(render_w) / output_w)) + extra;
}

bool upscaler_fsr3_override() {
    const char* e = std::getenv("BBHOST_UPSCALE");
    if (e && *e) return std::strcmp(e, "fsr3") == 0;
    return host_settings_ref().upscaler == 3;
}

bool upscaler_evaluate(VkCommandBuffer cb, const UpscaleCall& c) {
    if (c.method == 1) {
        if (!g_caps_dlss.load(std::memory_order_relaxed)) return false;
        if (dlss::evaluate(cb, c)) return true;
        g_caps_dlss.store(false, std::memory_order_relaxed);
        std::lock_guard lock(g_caps_mu);
        g_caps.dlss = false;
        g_caps.dlss_reason = "NGX dispatch failed";
        return false;
    }
    if (c.method != 2 || !g_attached || g_failed.load(std::memory_order_relaxed)) return false;
    auto img = [](const UpscaleImage& i) {
        ub_image u{};
        u.image = i.image;
        u.view = i.view;
        u.format = i.format;
        u.layout = i.layout;
        return u;
    };
    ub_evaluate_desc d{};
    d.struct_size = sizeof(d);
    d.method = UB_METHOD_FSR;
    d.quality = c.quality;
    d.flags = (c.reset ? UB_EVAL_RESET : 0u) | (c.method == 2 && upscaler_fsr3_override() ? UB_EVAL_FSR3 : 0u) |
              (c.depth_inverted ? UB_EVAL_DEPTH_INVERTED : 0u);
    d.render_width = c.render_w;
    d.render_height = c.render_h;
    d.output_width = c.output_w;
    d.output_height = c.output_h;
    d.color = img(c.color);
    d.depth = img(c.depth);
    d.motion = img(c.motion);
    d.output = img(c.output);
    d.jitter_x = c.jitter_x;
    d.jitter_y = c.jitter_y;
    d.motion_scale_x = d.motion_scale_y = c.motion_scale;
    d.frame_time_ms = c.frame_ms;
    d.camera_near = c.near_m;
    d.camera_far = c.far_m;
    d.camera_fov_y = c.fov_y;
    if (g_ub->evaluate(g_ctx, cb, &d) == UB_OK) return true;
    g_failed.store(true, std::memory_order_relaxed);
    host_log("upscaler: evaluate failed, the plain picture from now on: %s", g_ub->last_error(g_ctx));
    return false;
}

#else  // no bridge outside Windows and Linux

bool upscaler_open() { return false; }
bool upscaler_wants_compute_derivatives() { return false; }
bool upscaler_offered(int index) { return index == 0 || index == 1; }
const VkInstanceCreateInfo* upscaler_prepare_instance(const VkInstanceCreateInfo* in) { return in; }
void upscaler_instance_done(VkResult) {}
bool upscaler_instance_retry(const VkInstanceCreateInfo*, const VkInstanceCreateInfo*) { return false; }
const VkDeviceCreateInfo* upscaler_prepare_device(VkInstance, VkPhysicalDevice, const VkDeviceCreateInfo* in) { return in; }
void upscaler_device_done(VkResult) {}
void upscaler_attach(VkInstance, VkPhysicalDevice, VkDevice, std::uint32_t) {}
UpscalerCaps upscaler_caps() { return {}; }
int upscaler_method() { return plugins_aa_claim() != kAaTake && method_asked() == kUpscaleTaa ? kUpscaleTaa : 0; }
bool upscaler_layer_blocks_taa() { return false; }
bool upscaler_fsr3_override() { return false; }
void upscaler_jitter_sized(int method, std::uint32_t, std::uint32_t, std::uint32_t frame, float* x, float* y) {
    *x = *y = 0.0f;
    if (method == kUpscaleTaa) taa_jitter(frame, x, y);
}
float upscaler_mip_bias_sized(int method, std::uint32_t render_w, std::uint32_t output_w) {
    if (method != kUpscaleTaa) return 0.0f;
    return kTaaMipBias + (render_w && output_w ? static_cast<float>(std::log2(static_cast<double>(render_w) / output_w)) : 0.0f);
}
bool upscaler_evaluate(VkCommandBuffer, const UpscaleCall&) { return false; }
void upscaler_jitter(int method, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t frame, float* x, float* y) {
    *x = *y = 0.0f;
    if (method == kUpscaleTaa) taa_jitter(frame, x, y);
}
float upscaler_mip_bias(int method, std::uint32_t, std::uint32_t, std::uint32_t) { return method == kUpscaleTaa ? kTaaMipBias : 0.0f; }

#endif
