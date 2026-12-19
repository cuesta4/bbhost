#pragma once
// DLSS goes directly through the driver NGX API. Native FidelityFX handles
// FSR 3, with the Windows bridge retained for FSR 4 on AMD.
// BBHOST_UPSCALER=0 disables vendor upscalers.

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

bool upscaler_open();
const VkInstanceCreateInfo* upscaler_prepare_instance(const VkInstanceCreateInfo* in);
void upscaler_instance_done(VkResult r);
bool upscaler_instance_retry(const VkInstanceCreateInfo* in, const VkInstanceCreateInfo* used);
// The same for vkCreateDevice: the host's feature structures in `in`'s chain
// may be changed for the call, and are put back by upscaler_device_done.
const VkDeviceCreateInfo* upscaler_prepare_device(VkInstance instance, VkPhysicalDevice phys, const VkDeviceCreateInfo* in);
void upscaler_device_done(VkResult r);
// After the device: the vendors' runtimes started, and what can run logged.
void upscaler_attach(VkInstance instance, VkPhysicalDevice phys, VkDevice device, std::uint32_t frames_in_flight);
// Whether the device should turn on compute shaders' derivative groups
// (VK_KHR_compute_shader_derivatives' computeDerivativeGroupLinear), which
// FSR 3's two pyramid shaders declare - DXC writes their QuadReadAcross*
// that way: on Linux once bbhost's FidelityFX library is loaded
// (upscaler_open), host/gpu.cpp asking before it makes the device.
bool upscaler_wants_compute_derivatives();

// What can run here, on this device (attach first).
struct UpscalerCaps {
    bool loaded = false;      // native NGX is available
    bool fsr_loaded = false;  // FidelityFX attached
    bool dlss = false, fsr = false, fsr4 = false;
    std::string dlss_version, fsr_versions, dlss_reason, fsr_reason;
};
UpscalerCaps upscaler_caps();

// The method asked for: Graphics > Upscaling (host/settings.h upscaler), or
// BBHOST_UPSCALE over it - 0 none, 1 DLSS ("dlss"), 2 FSR ("fsr"; "fsr3" for
// the newest 3.x where FSR 4 could run), 3 TAA ("taa": bbhost's own,
// host/upscale_pass.cpp, any GPU, no bridge) - and only one that can run here.
int upscaler_method();
constexpr int kUpscaleTaa = 3;
// Whether the Upscaling list offers a choice, by the menu's order (0 Off,
// 1 TAA, 2 FSR 3, 3 FSR 4, 4 DLSS): on Windows each of them (one this machine
// cannot run says why when chosen); on Linux Off, TAA and DLSS where it can run
// - the device's answer, or before the device (the setup window) the runtime
// beside bbhost - and never FSR. The menus show the choice a setting holds
// whatever this says.
bool upscaler_offered(int index);
// Whether a method draws the 3D smaller and brings it back (DLSS, FSR, TAA):
// with one, the game and its HUD are the window's size and the 3D the
// Resolution's below it. TAA has no quality of its own - its 3D is the
// Resolution, brought up after its pass (host/upscale_pass.cpp).
inline bool upscaler_method_scales(int method) { return method == 1 || method == 2 || method == kUpscaleTaa; }
bool upscaler_fsr3_override();
// Whether TAA, chosen, stays off for a Vulkan layer beside bbhost that runs
// its own (a vulkan-1.dll that is not the loader, on Windows; BBHOST_UPSCALE_LAYER=1
// anywhere) - no plugin leaving the anti-aliasing to bbhost (plugin API 27).
bool upscaler_layer_blocks_taa();

// One upscale, recorded into `cb` outside a render pass (host/upscale_pass.cpp
// at the call point). Each image's layout is the one it is in when `cb`
// reaches the call, and it is left there. False: nothing was written to
// `output` (the method is turned off after its first error; the plain picture
// stands).
struct UpscaleImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
};
struct UpscaleCall {
    int method = 0;
    std::uint32_t quality = 0;  // 0 native (DLAA / FSR native AA)
    bool reset = false;
    std::uint32_t render_w = 0, render_h = 0, output_w = 0, output_h = 0;
    UpscaleImage color, depth, motion, output;
    float jitter_x = 0, jitter_y = 0;
    float motion_scale = 1.0f;  // the motion texel times this is render pixels (-1: a test of the wrong sign)
    float frame_ms = 16.7f, near_m = 0.1f, far_m = 10000.0f, fov_y = 1.0f;
    bool depth_inverted = false;  // depth 1 at the near plane
    std::uint32_t dlss_preset = 11;  // NGX's preset number (10 J, 11 K, 12 L, 13 M); 0 NGX's default (Automatic)
};
bool upscaler_evaluate(VkCommandBuffer cb, const UpscaleCall& c);
// Halton (2, 3) in render pixels, positive right and down.
void upscaler_jitter(int method, std::uint32_t quality, std::uint32_t output_w, std::uint32_t output_h, std::uint32_t frame, float* x,
                     float* y);
// Texture LOD bias for the scene at the requested quality.
float upscaler_mip_bias(int method, std::uint32_t quality, std::uint32_t output_w, std::uint32_t output_h);
// The same two for a render size the qualities do not name (a Resolution
// under the window's size, engine/render_scale.cpp): the phase count AMD's
// and NVIDIA's guides give, 8 x (output / render) squared, and log2 of the
// render size over the output's, less 1.
void upscaler_jitter_sized(int method, std::uint32_t render_w, std::uint32_t output_w, std::uint32_t frame, float* x, float* y);
float upscaler_mip_bias_sized(int method, std::uint32_t render_w, std::uint32_t output_w);
