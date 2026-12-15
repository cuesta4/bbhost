#include "host/ssao_denoise.h"

#include "engine/render_scale.h"
#include "host/settings.h"
#include "host/shaders/gtao.spv.h"
#include "host/shaders/gtao_depth_mip.spv.h"
#include "host/shaders/ssao_bilateral_h.spv.h"
#include "host/shaders/ssao_temporal.spv.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace gpu::ssao_denoise {
namespace {

struct Img {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    ImageMemory memory{};
    std::uint32_t w = 0, h = 0;
};

struct MipImg {
    VkImage image = VK_NULL_HANDLE;
    VkImageView full_view = VK_NULL_HANDLE;
    VkImageView mip_view[4]{};
    ImageMemory memory{};
    std::uint32_t w = 0, h = 0;
};

struct Slot {
    MipImg viewz_mips;
    Img gtao_ao;
    Img tmp_ao;
    Img hist_ao[2];
    Img hist_depth[2];
    VkImageView last_out_view = VK_NULL_HANDLE;
    bool prev_init = false;
    bool hist_valid = false;
    bool prev_used_gtao = false;
    int hist_idx = 0;  // index to WRITE this frame; (hist_idx ^ 1) is READ
    std::uint32_t frame_idx = 0;
    std::uint64_t src_base = 0;
    std::uint64_t src_write = 0;
    std::uint64_t prev_flip = 0;
    UpscaleCameraState prev_cam{};
    float prev_jx = 0.0f, prev_jy = 0.0f;
};

struct DepthMipPush {
    float now_proj[4];
    std::uint32_t w0, h0, w1, h1;
    std::uint32_t w2, h2, w3, h3;
    std::uint32_t fw, fh, pad0, pad1;
};
static_assert(sizeof(DepthMipPush) == 64);

struct GtaoPush {
    float now_proj[4];
    float tuning[4];
    float inv_size[2];
    std::uint32_t gw, gh;
    std::uint32_t frame_idx, flags;
    float ao_strength, pad0;
};
static_assert(sizeof(GtaoPush) == 64);

struct Pass1Push {
    float now_proj[4];
    std::uint32_t width, height, half_w, half_h;
    std::uint32_t flags, pad0, pad1, pad2;
};
static_assert(sizeof(Pass1Push) == 48);

struct Pass2Push {
    float now_proj[4];
    float prev_proj[4];
    float prev_r0[4];
    float prev_r1[4];
    float prev_r2[4];
    float jitter[4];
    float inv_size[2];
    std::uint32_t width, height;
    std::uint32_t flags, pad0, pad1, pad2;
};
static_assert(sizeof(Pass2Push) == 128);

struct Stats {
    std::atomic<std::uint64_t> frames{0};
    std::atomic<std::uint64_t> gtao_full_frames{0};
    std::atomic<std::uint64_t> gtao_half_frames{0};
    std::atomic<std::uint64_t> ssao_full_frames{0};
    std::atomic<std::uint64_t> ssao_half_frames{0};
    std::atomic<std::uint64_t> temporal_frames{0};
    std::atomic<std::uint64_t> reads{0};
    bool logged_first = false;
    bool logged_100 = false;
};

VkDescriptorSetLayout g_mip_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_mip_pipe_layout = VK_NULL_HANDLE;
VkPipeline g_mip_pipe = VK_NULL_HANDLE;

VkDescriptorSetLayout g_gtao_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_gtao_pipe_layout = VK_NULL_HANDLE;
VkPipeline g_gtao_pipe = VK_NULL_HANDLE;

VkDescriptorSetLayout g_h_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_h_pipe_layout = VK_NULL_HANDLE;
VkPipeline g_h_pipe = VK_NULL_HANDLE;

VkDescriptorSetLayout g_t_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_t_pipe_layout = VK_NULL_HANDLE;
VkPipeline g_t_pipe = VK_NULL_HANDLE;

VkSampler g_linear_clamp = VK_NULL_HANDLE;
VkSampler g_point_mip_clamp = VK_NULL_HANDLE;
bool g_init_tried = false;
bool g_init_ok = false;

std::unordered_map<std::uint64_t, Slot> g_slots;
Stats g_stats;

float env_float(const char* name, float def, float lo, float hi) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def;
    char* end = nullptr;
    const float v = std::strtof(e, &end);
    if (end == e || !std::isfinite(v)) return def;
    return std::clamp(v, lo, hi);
}

int gtao_env_override() {
    static const int mode = [] {
        const char* e = std::getenv("BBHOST_GTAO");
        if (!e || !*e) return -1;
        return *e == '0' ? 0 : 1;
    }();
    return mode;
}

void log_stats(const char* tag) {
    const std::uint64_t frames = g_stats.frames.load(std::memory_order_relaxed);
    const std::uint64_t gf = g_stats.gtao_full_frames.load(std::memory_order_relaxed);
    const std::uint64_t gh = g_stats.gtao_half_frames.load(std::memory_order_relaxed);
    const std::uint64_t sf = g_stats.ssao_full_frames.load(std::memory_order_relaxed);
    const std::uint64_t sh = g_stats.ssao_half_frames.load(std::memory_order_relaxed);
    const std::uint64_t temp = g_stats.temporal_frames.load(std::memory_order_relaxed);
    const std::uint64_t reads = g_stats.reads.load(std::memory_order_relaxed);
    const char* e = std::getenv("BBHOST_GTAO_FULLRES");
    const char* policy = (!e || !*e) ? "auto" : (*e == '0' ? "forced-half" : "forced-full");
    host_log("gpu: SSAO/GTAO (%s, %s R16F): %llu frames (%llu full-GTAO, %llu half-GTAO, %llu full-SSAO, %llu half-SSAO; %llu temporal), %llu light reads",
             tag, policy, static_cast<unsigned long long>(frames), static_cast<unsigned long long>(gf),
             static_cast<unsigned long long>(gh), static_cast<unsigned long long>(sf), static_cast<unsigned long long>(sh),
             static_cast<unsigned long long>(temp), static_cast<unsigned long long>(reads));
}

void destroy_img(Img& im) {
    if (im.view) defer_destroy_view(im.view);
    if (im.image) defer_destroy_image(im.image, im.memory);
    im = {};
}

bool create_img_locked(Img& out, std::uint32_t w, std::uint32_t h, VkFormat fmt) {
    if (out.image && out.w == w && out.h == h) return true;
    destroy_img(out);
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(g.device, &ici, nullptr, &out.image) != VK_SUCCESS) {
        out.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, out.image, &req);
    if (!image_memory_alloc(req, out.memory, false)) {
        vkDestroyImage(g.device, out.image, nullptr);
        out.image = VK_NULL_HANDLE;
        return false;
    }
    vkBindImageMemory(g.device, out.image, out.memory.memory, out.memory.offset);
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = out.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = fmt;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(g.device, &vci, nullptr, &out.view) != VK_SUCCESS) {
        defer_destroy_image(out.image, out.memory);
        out = {};
        return false;
    }
    out.w = w;
    out.h = h;
    return true;
}

void destroy_mip_img(MipImg& m) {
    if (m.full_view) defer_destroy_view(m.full_view);
    for (VkImageView& v : m.mip_view) {
        if (v) defer_destroy_view(v);
    }
    if (m.image) defer_destroy_image(m.image, m.memory);
    m = {};
}

bool create_mip_img_locked(MipImg& out, std::uint32_t w, std::uint32_t h) {
    if (out.image && out.w == w && out.h == h) return true;
    destroy_mip_img(out);
    if (w < 8 || h < 8) return false;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R32_SFLOAT;
    ici.extent = {w, h, 1};
    ici.mipLevels = 4;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(g.device, &ici, nullptr, &out.image) != VK_SUCCESS) {
        out.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(g.device, out.image, &req);
    if (!image_memory_alloc(req, out.memory, false)) {
        vkDestroyImage(g.device, out.image, nullptr);
        out.image = VK_NULL_HANDLE;
        return false;
    }
    vkBindImageMemory(g.device, out.image, out.memory.memory, out.memory.offset);

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = out.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_R32_SFLOAT;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1};
    if (vkCreateImageView(g.device, &vci, nullptr, &out.full_view) != VK_SUCCESS) {
        destroy_mip_img(out);
        return false;
    }
    for (std::uint32_t m = 0; m < 4; ++m) {
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1};
        if (vkCreateImageView(g.device, &vci, nullptr, &out.mip_view[m]) != VK_SUCCESS) {
            destroy_mip_img(out);
            return false;
        }
    }
    out.w = w;
    out.h = h;
    return true;
}

bool ensure_init_locked() {
    if (g_init_tried) return g_init_ok;
    g_init_tried = true;

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 0.0f;
    if (vkCreateSampler(g.device, &sci, nullptr, &g_linear_clamp) != VK_SUCCESS) return false;

    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.maxLod = 4.0f;
    if (vkCreateSampler(g.device, &sci, nullptr, &g_point_mip_clamp) != VK_SUCCESS) return false;

    auto make_pipe = [](const VkDescriptorSetLayoutBinding* binds, std::uint32_t nbinds, std::uint32_t push_bytes,
                        const std::uint32_t* spv, std::size_t spv_bytes, VkDescriptorSetLayout& sl, VkPipelineLayout& pl,
                        VkPipeline& pipe) -> bool {
        VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sli.bindingCount = nbinds;
        sli.pBindings = binds;
        if (vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &sl) != VK_SUCCESS) return false;

        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &sl;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &range;
        if (vkCreatePipelineLayout(g.device, &pli, nullptr, &pl) != VK_SUCCESS) return false;

        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = spv_bytes;
        smi.pCode = spv;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(g.device, &smi, nullptr, &mod) != VK_SUCCESS) return false;

        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = pl;
        const bool ok = vkCreateComputePipelines(g.device, g.cache, 1, &ci, nullptr, &pipe) == VK_SUCCESS;
        vkDestroyShaderModule(g.device, mod, nullptr);
        return ok;
    };

    const VkDescriptorSetLayoutBinding mip_binds[6] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    if (!make_pipe(mip_binds, 6, sizeof(DepthMipPush), k_gtao_depth_mip_spv, sizeof(k_gtao_depth_mip_spv), g_mip_set_layout,
                   g_mip_pipe_layout, g_mip_pipe))
        return false;

    const VkDescriptorSetLayoutBinding gtao_binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    if (!make_pipe(gtao_binds, 3, sizeof(GtaoPush), k_gtao_spv, sizeof(k_gtao_spv), g_gtao_set_layout, g_gtao_pipe_layout, g_gtao_pipe))
        return false;

    const VkDescriptorSetLayoutBinding h_binds[5] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    if (!make_pipe(h_binds, 5, sizeof(Pass1Push), k_ssao_bilateral_h_spv, sizeof(k_ssao_bilateral_h_spv), g_h_set_layout, g_h_pipe_layout,
                   g_h_pipe))
        return false;

    const VkDescriptorSetLayoutBinding t_binds[8] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    if (!make_pipe(t_binds, 8, sizeof(Pass2Push), k_ssao_temporal_spv, sizeof(k_ssao_temporal_spv), g_t_set_layout, g_t_pipe_layout,
                   g_t_pipe))
        return false;

    g_init_ok = true;
    return true;
}

bool camera_cut_check(const UpscaleCameraState& a, const UpscaleCameraState& b) {
    const float dx = a.rows[3] - b.rows[3];
    const float dy = a.rows[7] - b.rows[7];
    const float dz = a.rows[11] - b.rows[11];
    if (dx * dx + dy * dy + dz * dz > 9.0f) return true;
    const float fdot = a.rows[2] * b.rows[2] + a.rows[6] * b.rows[6] + a.rows[10] * b.rows[10];
    if (fdot < 0.7f) return true;
    if (std::fabs(a.tan_x - b.tan_x) > 0.15f || std::fabs(a.tan_y - b.tan_y) > 0.15f) return true;
    return false;
}

}  // namespace

bool enabled() {
    static const bool on = [] {
        const char* e = std::getenv("BBHOST_SSAO_DENOISE");
        return !(e && *e == '0');
    }();
    return on;
}

bool gtao_enabled() {
    if (!enabled()) return false;
    const int ov = gtao_env_override();
    if (ov >= 0) return ov != 0;
    return host_settings().ao_mode == 2;
}

bool gtao_ready_locked() {
    if (!gtao_enabled()) return false;
    UpscaleCameraState cam{};
    return upscale_ssao_camera_locked(cam);
}

VkImageView denoise_locked(const RtImage& half_ssao, const RtImage& half_depth, const RtImage& full_depth, const RtImage& full_normal,
                           bool reverse_z, float jx, float jy, std::uint64_t flip, void (*prepare_dispatch)()) {
    if (!enabled()) return VK_NULL_HANDLE;
    if (!half_ssao.image || !half_ssao.view || !half_ssao.width || !half_ssao.height) return VK_NULL_HANDLE;
    if (!half_depth.image || !half_depth.view || half_depth.width != half_ssao.width || half_depth.height != half_ssao.height)
        return VK_NULL_HANDLE;
    if (!full_depth.image || !full_depth.view || !full_depth.width || !full_depth.height) return VK_NULL_HANDLE;
    if (!full_normal.image || !full_normal.view || full_normal.width != full_depth.width || full_normal.height != full_depth.height)
        return VK_NULL_HANDLE;
    if (!ensure_init_locked()) return VK_NULL_HANDLE;

    const std::uint32_t w = full_depth.width, h = full_depth.height;
    const std::uint32_t hw = half_depth.width, hh = half_depth.height;
    const std::uint64_t key = static_cast<std::uint64_t>(w) | (static_cast<std::uint64_t>(h) << 32);
    Slot& slot = g_slots[key];
    if (slot.last_out_view && slot.src_base == half_ssao.base && slot.src_write == half_ssao.last_write) {
        g_stats.reads.fetch_add(1, std::memory_order_relaxed);
        return slot.last_out_view;
    }

    if (!create_img_locked(slot.hist_ao[0], w, h, VK_FORMAT_R16_SFLOAT) ||
        !create_img_locked(slot.hist_ao[1], w, h, VK_FORMAT_R16_SFLOAT) ||
        !create_img_locked(slot.hist_depth[0], w, h, VK_FORMAT_R32_SFLOAT) ||
        !create_img_locked(slot.hist_depth[1], w, h, VK_FORMAT_R32_SFLOAT))
        return VK_NULL_HANDLE;

    UpscaleCameraState cur_cam{};
    upscale_ssao_camera_locked(cur_cam);
    const bool full_gtao = render_scale_ao_fullres();
    const std::uint32_t gw = full_gtao ? w : std::max(8u, w / 2u);
    const std::uint32_t gh = full_gtao ? h : std::max(8u, h / 2u);
    bool run_gtao = gtao_enabled() && cur_cam.valid && gw >= 8 && gh >= 8;
    if (run_gtao) {
        if (!create_mip_img_locked(slot.viewz_mips, gw, gh) || !create_img_locked(slot.gtao_ao, gw, gh, VK_FORMAT_R16_SFLOAT))
            run_gtao = false;
    }
    const bool need_upsample = !(run_gtao && full_gtao);
    if (need_upsample && !create_img_locked(slot.tmp_ao, w, h, VK_FORMAT_R16_SFLOAT)) return VK_NULL_HANDLE;

    if (prepare_dispatch) prepare_dispatch();

    const VkDescriptorSet h_set = need_upsample ? alloc_set_locked(g_h_set_layout) : VK_NULL_HANDLE;
    const VkDescriptorSet t_set = alloc_set_locked(g_t_set_layout);
    if ((need_upsample && !h_set) || !t_set) return VK_NULL_HANDLE;

    const int cur = slot.hist_idx;
    const int prev = cur ^ 1;
    const bool use_temporal = slot.hist_valid && slot.prev_used_gtao == run_gtao && cur_cam.valid && slot.prev_cam.valid &&
                              flip >= slot.prev_flip && (flip - slot.prev_flip) <= 4 && !camera_cut_check(cur_cam, slot.prev_cam);

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkImageMemoryBarrier pre[7]{};
    std::uint32_t npre = 0;
    auto add_pre = [&](VkImage img, VkAccessFlags dst_acc, std::uint32_t mips = 1) {
        VkImageMemoryBarrier& b = pre[npre++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = dst_acc;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
    };
    if (run_gtao) {
        add_pre(slot.viewz_mips.image, VK_ACCESS_SHADER_WRITE_BIT, 4);
        add_pre(slot.gtao_ao.image, VK_ACCESS_SHADER_WRITE_BIT, 1);
    }
    if (need_upsample) add_pre(slot.tmp_ao.image, VK_ACCESS_SHADER_WRITE_BIT);
    add_pre(slot.hist_ao[cur].image, VK_ACCESS_SHADER_WRITE_BIT);
    add_pre(slot.hist_depth[cur].image, VK_ACCESS_SHADER_WRITE_BIT);
    if (!slot.prev_init) {
        add_pre(slot.hist_ao[prev].image, VK_ACCESS_SHADER_READ_BIT);
        add_pre(slot.hist_depth[prev].image, VK_ACCESS_SHADER_READ_BIT);
        slot.prev_init = true;
    }
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, npre, pre);

    VkImageView half_ao_source = half_ssao.view;
    VkImageView half_depth_source = half_depth.view;
    bool used_gtao = false;
    if (run_gtao) {
        const VkDescriptorSet mip_set = alloc_set_locked(g_mip_set_layout);
        const VkDescriptorSet gtao_set = alloc_set_locked(g_gtao_set_layout);
        if (mip_set && gtao_set) {
            // Pass 0a: 4-mip sky-safe linear view-Z pyramid directly from full_depth.
            const VkDescriptorImageInfo m_infos[6] = {
                {VK_NULL_HANDLE, full_depth.view, VK_IMAGE_LAYOUT_GENERAL},
                {g_point_mip_clamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
                {VK_NULL_HANDLE, slot.viewz_mips.mip_view[0], VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, slot.viewz_mips.mip_view[1], VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, slot.viewz_mips.mip_view[2], VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, slot.viewz_mips.mip_view[3], VK_IMAGE_LAYOUT_GENERAL},
            };
            VkWriteDescriptorSet mw[6]{};
            for (std::uint32_t k = 0; k < 6; ++k) {
                mw[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                mw[k].dstSet = mip_set;
                mw[k].dstBinding = k;
                mw[k].descriptorCount = 1;
                mw[k].descriptorType = k == 0 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : k == 1 ? VK_DESCRIPTOR_TYPE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                mw[k].pImageInfo = &m_infos[k];
            }
            vkUpdateDescriptorSets(g.device, 6, mw, 0, nullptr);

            const std::uint32_t w1 = std::max(1u, gw >> 1), h1 = std::max(1u, gh >> 1);
            const std::uint32_t w2 = std::max(1u, w1 >> 1), h2 = std::max(1u, h1 >> 1);
            const std::uint32_t w3 = std::max(1u, w2 >> 1), h3 = std::max(1u, h2 >> 1);
            DepthMipPush mp{};
            mp.now_proj[0] = cur_cam.tan_x;
            mp.now_proj[1] = cur_cam.tan_y;
            mp.now_proj[2] = cur_cam.a;
            mp.now_proj[3] = cur_cam.r2w;
            mp.w0 = gw;
            mp.h0 = gh;
            mp.w1 = w1;
            mp.h1 = h1;
            mp.w2 = w2;
            mp.h2 = h2;
            mp.w3 = w3;
            mp.h3 = h3;
            mp.fw = w;
            mp.fh = h;
            rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g_mip_pipe);
            rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, g_mip_pipe_layout, 0, 1, &mip_set);
            rec().push_constants(g_mip_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mp), &mp);
            rec().dispatch((gw + 15u) / 16u, (gh + 15u) / 16u, 1u);

            VkImageMemoryBarrier m2g{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            m2g.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            m2g.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            m2g.oldLayout = m2g.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            m2g.srcQueueFamilyIndex = m2g.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            m2g.image = slot.viewz_mips.image;
            m2g.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1};
            rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &m2g);

            // Pass 0b: XeGTAO (full-res 3x4 or half-res 4x4, depth-derived geometric normal).
            const VkDescriptorImageInfo g_infos[3] = {
                {VK_NULL_HANDLE, slot.viewz_mips.full_view, VK_IMAGE_LAYOUT_GENERAL},
                {g_point_mip_clamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
                {VK_NULL_HANDLE, slot.gtao_ao.view, VK_IMAGE_LAYOUT_GENERAL},
            };
            VkWriteDescriptorSet gw_set[3]{};
            for (std::uint32_t k = 0; k < 3; ++k) {
                gw_set[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                gw_set[k].dstSet = gtao_set;
                gw_set[k].dstBinding = k;
                gw_set[k].descriptorCount = 1;
                gw_set[k].descriptorType = k == 0 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : k == 1 ? VK_DESCRIPTOR_TYPE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                gw_set[k].pImageInfo = &g_infos[k];
            }
            vkUpdateDescriptorSets(g.device, 3, gw_set, 0, nullptr);

            static const float kRadius = env_float("BBHOST_GTAO_RADIUS", 1.0f, 0.2f, 4.0f);
            static const float kPower = env_float("BBHOST_GTAO_POWER", 1.35f, 0.5f, 3.0f);
            constexpr float kFalloffStart = 0.30f;
            GtaoPush gp{};
            gp.now_proj[0] = cur_cam.tan_x;
            gp.now_proj[1] = cur_cam.tan_y;
            gp.now_proj[2] = cur_cam.a;
            gp.now_proj[3] = cur_cam.r2w;
            gp.tuning[0] = kRadius;
            gp.tuning[1] = kPower;
            gp.tuning[2] = -1.0f / (kRadius * (1.0f - kFalloffStart));
            gp.tuning[3] = 1.0f / (1.0f - kFalloffStart);
            gp.inv_size[0] = 1.0f / static_cast<float>(gw);
            gp.inv_size[1] = 1.0f / static_cast<float>(gh);
            gp.gw = gw;
            gp.gh = gh;
            gp.frame_idx = slot.frame_idx++;
            gp.flags = full_gtao ? 1u : 0u;
            gp.ao_strength = std::clamp(host_settings().ao_strength, 0.0f, 2.0f);

            rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g_gtao_pipe);
            rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, g_gtao_pipe_layout, 0, 1, &gtao_set);
            rec().push_constants(g_gtao_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gp), &gp);
            rec().dispatch((gw + 7u) / 8u, (gh + 7u) / 8u, 1u);

            VkImageMemoryBarrier g2u{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            g2u.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            g2u.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            g2u.oldLayout = g2u.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            g2u.srcQueueFamilyIndex = g2u.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            g2u.image = slot.gtao_ao.image;
            g2u.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &g2u);

            half_ao_source = slot.gtao_ao.view;
            half_depth_source = slot.viewz_mips.mip_view[0];
            used_gtao = true;
            (full_gtao ? g_stats.gtao_full_frames : g_stats.gtao_half_frames).fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (!used_gtao) {
        const bool ssao_full = (hw == w && hh == h);
        (ssao_full ? g_stats.ssao_full_frames : g_stats.ssao_half_frames).fetch_add(1, std::memory_order_relaxed);
    }

    const std::uint32_t gx = (w + 7u) / 8u, gy = (h + 7u) / 8u;
    VkImageView temporal_input_view = slot.tmp_ao.view;
    if (used_gtao && full_gtao) {
        // Full-res GTAO already matches full_depth: skip Pass 1 (5x5 upsample) completely!
        temporal_input_view = slot.gtao_ao.view;
    } else if (h_set) {
        // Pass 1: 5x5 depth-aware joint bilateral upsample (half-res -> full-res R16F).
        const VkDescriptorImageInfo h_infos[5] = {
            {VK_NULL_HANDLE, half_ao_source, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, half_depth_source, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, full_depth.view, VK_IMAGE_LAYOUT_GENERAL},
            {g_linear_clamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
            {VK_NULL_HANDLE, slot.tmp_ao.view, VK_IMAGE_LAYOUT_GENERAL},
        };
        VkWriteDescriptorSet hw_set[5]{};
        for (std::uint32_t k = 0; k < 5; ++k) {
            hw_set[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            hw_set[k].dstSet = h_set;
            hw_set[k].dstBinding = k;
            hw_set[k].descriptorCount = 1;
            hw_set[k].descriptorType = k == 3 ? VK_DESCRIPTOR_TYPE_SAMPLER : k == 4 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            hw_set[k].pImageInfo = &h_infos[k];
        }
        vkUpdateDescriptorSets(g.device, 5, hw_set, 0, nullptr);

        Pass1Push p1{};
        if (cur_cam.valid) {
            p1.now_proj[0] = cur_cam.tan_x;
            p1.now_proj[1] = cur_cam.tan_y;
            p1.now_proj[2] = cur_cam.a;
            p1.now_proj[3] = cur_cam.r2w;
        }
        p1.width = w;
        p1.height = h;
        p1.half_w = used_gtao ? gw : hw;
        p1.half_h = used_gtao ? gh : hh;
        p1.flags = (reverse_z ? 1u : 0u) | (used_gtao ? 2u : 0u);

        rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g_h_pipe);
        rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, g_h_pipe_layout, 0, 1, &h_set);
        rec().push_constants(g_h_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p1), &p1);
        rec().dispatch(gx, gy, 1u);

        VkImageMemoryBarrier mid{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        mid.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mid.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        mid.oldLayout = mid.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        mid.srcQueueFamilyIndex = mid.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        mid.image = slot.tmp_ao.image;
        mid.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &mid);
    } else {
        return VK_NULL_HANDLE;
    }

    // Pass 2: 3x3 full-res depth+normal bilateral polish + temporal accumulation -> hist_ao[cur].
    const VkDescriptorImageInfo t_infos[8] = {
        {VK_NULL_HANDLE, temporal_input_view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, full_depth.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, full_normal.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, slot.hist_ao[prev].view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, slot.hist_depth[prev].view, VK_IMAGE_LAYOUT_GENERAL},
        {g_linear_clamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
        {VK_NULL_HANDLE, slot.hist_ao[cur].view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, slot.hist_depth[cur].view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet tw[8]{};
    for (std::uint32_t k = 0; k < 8; ++k) {
        tw[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        tw[k].dstSet = t_set;
        tw[k].dstBinding = k;
        tw[k].descriptorCount = 1;
        tw[k].descriptorType = k == 5 ? VK_DESCRIPTOR_TYPE_SAMPLER : k >= 6 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        tw[k].pImageInfo = &t_infos[k];
    }
    vkUpdateDescriptorSets(g.device, 8, tw, 0, nullptr);

    Pass2Push p2{};
    if (cur_cam.valid) {
        p2.now_proj[0] = cur_cam.tan_x;
        p2.now_proj[1] = cur_cam.tan_y;
        p2.now_proj[2] = cur_cam.a;
        p2.now_proj[3] = cur_cam.r2w;
    }
    if (use_temporal) {
        p2.prev_proj[0] = slot.prev_cam.tan_x;
        p2.prev_proj[1] = slot.prev_cam.tan_y;
        p2.prev_proj[2] = slot.prev_cam.a;
        p2.prev_proj[3] = slot.prev_cam.r2w;
        const float* const a = cur_cam.rows;
        const float* const b = slot.prev_cam.rows;
        float* const rows[3] = {p2.prev_r0, p2.prev_r1, p2.prev_r2};
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 4; ++k) {
                const auto col = [&](int i) { return a[i + k] - (k == 3 ? b[i + 3] : 0.0f); };
                rows[j][k] = b[j] * col(0) + b[j + 4] * col(4) + b[j + 8] * col(8);
            }
        }
    }
    p2.jitter[0] = jx;
    p2.jitter[1] = jy;
    p2.jitter[2] = slot.prev_jx;
    p2.jitter[3] = slot.prev_jy;
    p2.inv_size[0] = 1.0f / static_cast<float>(w);
    p2.inv_size[1] = 1.0f / static_cast<float>(h);
    p2.width = w;
    p2.height = h;
    p2.flags = (use_temporal ? 1u : 0u) | (reverse_z ? 2u : 0u);

    rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g_t_pipe);
    rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, g_t_pipe_layout, 0, 1, &t_set);
    rec().push_constants(g_t_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p2), &p2);
    rec().dispatch(gx, gy, 1u);

    VkImageMemoryBarrier post[2]{};
    const VkImage post_imgs[2] = {slot.hist_ao[cur].image, slot.hist_depth[cur].image};
    for (int k = 0; k < 2; ++k) {
        post[k].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post[k].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        post[k].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        post[k].oldLayout = post[k].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        post[k].srcQueueFamilyIndex = post[k].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        post[k].image = post_imgs[k];
        post[k].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, post);

    slot.last_out_view = slot.hist_ao[cur].view;
    slot.src_base = half_ssao.base;
    slot.src_write = half_ssao.last_write;
    slot.prev_cam = cur_cam;
    slot.prev_jx = jx;
    slot.prev_jy = jy;
    slot.prev_flip = flip;
    slot.prev_used_gtao = used_gtao;
    slot.hist_valid = cur_cam.valid;
    slot.hist_idx = prev;

    const std::uint64_t frames = g_stats.frames.fetch_add(1, std::memory_order_relaxed) + 1;
    if (use_temporal) g_stats.temporal_frames.fetch_add(1, std::memory_order_relaxed);
    g_stats.reads.fetch_add(1, std::memory_order_relaxed);
    if (!g_stats.logged_first) {
        g_stats.logged_first = true;
        log_stats("first frame");
    } else if (!g_stats.logged_100 && frames >= 100) {
        g_stats.logged_100 = true;
        log_stats("100 frames");
    }
    return slot.last_out_view;
}

void log_summary() {
    if (g_stats.frames.load(std::memory_order_relaxed)) log_stats("summary");
}

void shutdown_locked() {
    log_summary();
    for (auto& [_, s] : g_slots) {
        destroy_mip_img(s.viewz_mips);
        destroy_img(s.gtao_ao);
        destroy_img(s.tmp_ao);
        destroy_img(s.hist_ao[0]);
        destroy_img(s.hist_ao[1]);
        destroy_img(s.hist_depth[0]);
        destroy_img(s.hist_depth[1]);
        s.last_out_view = VK_NULL_HANDLE;
    }
    g_slots.clear();
    auto kill_pipe = [](VkPipeline& p, VkPipelineLayout& pl, VkDescriptorSetLayout& sl) {
        if (p) { vkDestroyPipeline(g.device, p, nullptr); p = VK_NULL_HANDLE; }
        if (pl) { vkDestroyPipelineLayout(g.device, pl, nullptr); pl = VK_NULL_HANDLE; }
        if (sl) { vkDestroyDescriptorSetLayout(g.device, sl, nullptr); sl = VK_NULL_HANDLE; }
    };
    kill_pipe(g_mip_pipe, g_mip_pipe_layout, g_mip_set_layout);
    kill_pipe(g_gtao_pipe, g_gtao_pipe_layout, g_gtao_set_layout);
    kill_pipe(g_h_pipe, g_h_pipe_layout, g_h_set_layout);
    kill_pipe(g_t_pipe, g_t_pipe_layout, g_t_set_layout);
    if (g_point_mip_clamp) {
        vkDestroySampler(g.device, g_point_mip_clamp, nullptr);
        g_point_mip_clamp = VK_NULL_HANDLE;
    }
    if (g_linear_clamp) {
        vkDestroySampler(g.device, g_linear_clamp, nullptr);
        g_linear_clamp = VK_NULL_HANDLE;
    }
    g_stats.frames.store(0, std::memory_order_relaxed);
    g_stats.gtao_full_frames.store(0, std::memory_order_relaxed);
    g_stats.gtao_half_frames.store(0, std::memory_order_relaxed);
    g_stats.ssao_full_frames.store(0, std::memory_order_relaxed);
    g_stats.ssao_half_frames.store(0, std::memory_order_relaxed);
    g_stats.temporal_frames.store(0, std::memory_order_relaxed);
    g_stats.reads.store(0, std::memory_order_relaxed);
    g_stats.logged_first = g_stats.logged_100 = false;
    g_init_tried = g_init_ok = false;
}

}  // namespace gpu::ssao_denoise
