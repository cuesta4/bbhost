#include "host/particle_vrs.h"

#include "gcn/translate.h"
#include "host/shaders/depth_coarse.spv.h"
#include "host/shaders/particle_resolve_frag.spv.h"
#include "host/shaders/particle_resolve_vert.spv.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <unordered_map>

namespace gpu::particle_vrs {
namespace {

struct FieldImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    ImageMemory memory{};
};

struct FieldPair {
    FieldImage img[2];
};

struct CoarseDepth {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    ImageMemory memory{};
    bool initialised = false;
    std::uint64_t src_base = 0, src_write = 0;
    bool reverse_z = true;
};

struct DepthCoarsePush {
    float inv_src[2];
    std::uint32_t half_w, half_h, reverse_z, pad;
};

struct ResolvePush {
    float bounds[4];
    std::int32_t bounds_i[4];
    float inv_size[2];
    std::uint32_t flags;
    std::uint32_t pad0;
    std::uint32_t pad1[4];
};
static_assert(sizeof(ResolvePush) == gcn::kUserPushBytes, "ResolvePush must match DrawCmds::push_user size");

struct Batch {
    bool active = false;
    std::uint32_t width = 0, height = 0, target_count = 0;
    VkImage field_img[2]{};
    VkImageView field_view[2]{};
    RtImage* target[2]{};
    VkImageView target_view[2]{};
    VkFormat target_fmt[2]{};
    RtImage* depth = nullptr;
    VkImageView depth_view = VK_NULL_HANDLE;
    bool reverse_z = true;
    bool wrote_second = false;
    bool bounds_valid = false;
    VkRect2D bounds{};
};

struct Stats {
    std::atomic<std::uint64_t> batches{0};
    std::atomic<std::uint64_t> two_target_batches{0};
    std::atomic<std::uint64_t> draws{0};
    std::atomic<std::uint64_t> alpha_writes_skipped{0};
    std::atomic<std::uint64_t> fallback_draws{0};
    std::atomic<std::uint64_t> coarse_depth_builds{0};
    std::atomic<std::uint64_t> coarse_depth_reads{0};
    std::atomic<std::uint32_t> first_alpha_eq{0};
    std::atomic<std::uint32_t> last_reverse_z{1};
    bool logged_initial = false;
    bool logged_summary = false;
};

VkDescriptorSetLayout g_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_pipe_layout = VK_NULL_HANDLE;
VkShaderModule g_vs = VK_NULL_HANDLE;
VkShaderModule g_fs = VK_NULL_HANDLE;
VkSampler g_linear_clamp = VK_NULL_HANDLE;
bool g_init_tried = false;
bool g_init_ok = false;

VkDescriptorSetLayout g_depth_set_layout = VK_NULL_HANDLE;
VkPipelineLayout g_depth_pipe_layout = VK_NULL_HANDLE;
VkPipeline g_depth_pipe = VK_NULL_HANDLE;
bool g_depth_init_tried = false;
bool g_depth_init_ok = false;

std::unordered_map<std::uint64_t, FieldPair> g_fields;
std::unordered_map<std::uint64_t, CoarseDepth> g_coarse_depths;
std::unordered_map<std::uint64_t, VkPipeline> g_pipelines;
Batch g_batch;
Stats g_stats;

void log_stats(const char* tag) {
    const std::uint64_t batches = g_stats.batches.load(std::memory_order_relaxed);
    const std::uint64_t two_tgt = g_stats.two_target_batches.load(std::memory_order_relaxed);
    const std::uint64_t draws = g_stats.draws.load(std::memory_order_relaxed);
    const std::uint64_t alpha_skip = g_stats.alpha_writes_skipped.load(std::memory_order_relaxed);
    const std::uint64_t fallback = g_stats.fallback_draws.load(std::memory_order_relaxed);
    const std::uint64_t cd_builds = g_stats.coarse_depth_builds.load(std::memory_order_relaxed);
    const std::uint64_t cd_reads = g_stats.coarse_depth_reads.load(std::memory_order_relaxed);
    const std::uint32_t rev_z = g_stats.last_reverse_z.load(std::memory_order_relaxed);
    const std::uint32_t eq = g_stats.first_alpha_eq.load(std::memory_order_relaxed);
    const std::uint32_t src_a = eq & 0xffu;
    const std::uint32_t dst_a = (eq >> 8) & 0xffu;
    const std::uint32_t op_a = (eq >> 16) & 0xffu;
    host_log("gpu: particle VRS (%s, 2x2 -> 1x1 RGB-only, revZ=%u): %llu batches (%llu 2-target), %llu draws, coarse-depth %llu builds/%llu reads, %llu scene-alpha writes skipped%s, %llu particle draws kept 1x1",
             tag, rev_z, static_cast<unsigned long long>(batches), static_cast<unsigned long long>(two_tgt),
             static_cast<unsigned long long>(draws), static_cast<unsigned long long>(cd_builds), static_cast<unsigned long long>(cd_reads),
             static_cast<unsigned long long>(alpha_skip), alpha_skip ? "" : " (RGB-only exact)",
             static_cast<unsigned long long>(fallback));
    if (alpha_skip) {
        host_log("gpu: particle VRS alpha note: first skipped scene-alpha blend eq src=%u dst=%u op=%u (check if alpha preserve is needed)",
                 src_a, dst_a, op_a);
    }
}

bool ensure_init_locked();

bool ensure_depth_init_locked() {
    if (g_depth_init_tried) return g_depth_init_ok;
    g_depth_init_tried = true;
    if (!ensure_init_locked()) return false;
    const VkDescriptorSetLayoutBinding binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = 3;
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &g_depth_set_layout) != VK_SUCCESS) return false;

    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DepthCoarsePush)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g_depth_set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &g_depth_pipe_layout) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(k_depth_coarse_spv);
    smi.pCode = k_depth_coarse_spv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(g.device, &smi, nullptr, &mod) != VK_SUCCESS) return false;

    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = g_depth_pipe_layout;
    const bool ok = vkCreateComputePipelines(g.device, g.cache, 1, &ci, nullptr, &g_depth_pipe) == VK_SUCCESS;
    vkDestroyShaderModule(g.device, mod, nullptr);
    g_depth_init_ok = ok;
    return ok;
}

bool ensure_init_locked() {
    if (g_init_tried) return g_init_ok;
    g_init_tried = true;

    const VkDescriptorSetLayoutBinding binds[4] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sli.bindingCount = 4;
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(g.device, &sli, nullptr, &g_set_layout) != VK_SUCCESS) return false;

    const VkPushConstantRange range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ResolvePush)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g_set_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &g_pipe_layout) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo vmi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    vmi.codeSize = sizeof(k_particle_resolve_vert_spv);
    vmi.pCode = k_particle_resolve_vert_spv;
    if (vkCreateShaderModule(g.device, &vmi, nullptr, &g_vs) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo fmi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    fmi.codeSize = sizeof(k_particle_resolve_frag_spv);
    fmi.pCode = k_particle_resolve_frag_spv;
    if (vkCreateShaderModule(g.device, &fmi, nullptr, &g_fs) != VK_SUCCESS) return false;

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 0.0f;
    if (vkCreateSampler(g.device, &sci, nullptr, &g_linear_clamp) != VK_SUCCESS) return false;

    g_init_ok = true;
    return true;
}

bool create_field_image_locked(FieldImage& out, std::uint32_t w, std::uint32_t h) {
    if (out.image) return true;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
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
    vci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(g.device, &vci, nullptr, &out.view) != VK_SUCCESS) {
        defer_destroy_image(out.image, out.memory);
        out = {};
        return false;
    }
    return true;
}

VkPipeline get_resolve_pipeline_locked(VkFormat fmt0, VkFormat fmt1) {
    const std::uint64_t key = static_cast<std::uint64_t>(fmt0) | (static_cast<std::uint64_t>(fmt1) << 32);
    if (const auto it = g_pipelines.find(key); it != g_pipelines.end()) return it->second;

    const std::uint32_t count = fmt1 != VK_FORMAT_UNDEFINED ? 2u : 1u;
    const VkFormat fmts[2] = {fmt0, fmt1};

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = g_vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = g_fs;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};

    VkPipelineColorBlendAttachmentState blends[2]{};
    for (std::uint32_t i = 0; i < count; ++i) {
        blends[i].blendEnable = VK_TRUE;
        blends[i].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blends[i].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blends[i].colorBlendOp = VK_BLEND_OP_ADD;
        blends[i].srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blends[i].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blends[i].alphaBlendOp = VK_BLEND_OP_ADD;
        // RGB-only write: preserve the scene's and glow's alpha channels untouched.
        blends[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = count;
    cb.pAttachments = blends;

    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dsi.dynamicStateCount = 2;
    dsi.pDynamicStates = dyn;

    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = count;
    ri.pColorAttachmentFormats = fmts;

    // No fragment shading rate state: binding this pipeline runs at 1x1.
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &ri;
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dsi;
    ci.layout = g_pipe_layout;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(g.device, g.cache, 1, &ci, nullptr, &pipe) != VK_SUCCESS) return VK_NULL_HANDLE;
    g_pipelines[key] = pipe;
    return pipe;
}

}  // namespace

bool active() { return g_batch.active; }

bool begin_locked(const BeginInfo& info, VkImageView field_views[2]) {
    if (!info.width || !info.height || !info.target_count || info.target_count > 2 || !info.target[0] || !info.target_view[0])
        return false;
    if (info.target_count == 2 && (!info.target[1] || !info.target_view[1])) return false;
    if (!ensure_init_locked()) return false;

    const std::uint64_t size_key = static_cast<std::uint64_t>(info.width) | (static_cast<std::uint64_t>(info.height) << 32);
    FieldPair& pair = g_fields[size_key];
    for (std::uint32_t i = 0; i < info.target_count; ++i) {
        if (!create_field_image_locked(pair.img[i], info.width, info.height)) return false;
        field_views[i] = pair.img[i].view;
    }

    // Discard prior contents (after the previous resolve sampled them) and transition to
    // COLOR_ATTACHMENT_OPTIMAL so LOAD_OP_CLEAR uses GPU fast-clear / DCC compression.
    VkImageMemoryBarrier barriers[2]{};
    for (std::uint32_t i = 0; i < info.target_count; ++i) {
        barriers[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[i].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barriers[i].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barriers[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[i].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[i].image = pair.img[i].image;
        barriers[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    rec().pipeline_barrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, info.target_count, barriers);

    g_batch = Batch{};
    g_batch.active = true;
    g_batch.width = info.width;
    g_batch.height = info.height;
    g_batch.target_count = info.target_count;
    for (std::uint32_t i = 0; i < info.target_count; ++i) {
        g_batch.field_img[i] = pair.img[i].image;
        g_batch.field_view[i] = pair.img[i].view;
        g_batch.target[i] = info.target[i];
        g_batch.target_view[i] = info.target_view[i];
        g_batch.target_fmt[i] = info.target[i]->format;
    }
    g_batch.depth = info.depth;
    g_batch.depth_view = info.depth_sample_view;
    g_batch.reverse_z = info.reverse_z;
    return true;
}

void note_draw_locked(const VkRect2D& scissor, std::uint8_t write_targets, bool writes_scene_alpha, std::uint32_t alpha_eq) {
    if (!g_batch.active) return;
    g_stats.draws.fetch_add(1, std::memory_order_relaxed);
    if (write_targets & 2u) g_batch.wrote_second = true;
    if (writes_scene_alpha) {
        if (g_stats.alpha_writes_skipped.fetch_add(1, std::memory_order_relaxed) == 0)
            g_stats.first_alpha_eq.store(alpha_eq, std::memory_order_relaxed);
    }
    const std::int32_t x0 = std::clamp<std::int32_t>(scissor.offset.x, 0, static_cast<std::int32_t>(g_batch.width));
    const std::int32_t y0 = std::clamp<std::int32_t>(scissor.offset.y, 0, static_cast<std::int32_t>(g_batch.height));
    const std::int32_t x1 = std::clamp<std::int32_t>(
        scissor.offset.x + static_cast<std::int32_t>(scissor.extent.width), 0, static_cast<std::int32_t>(g_batch.width));
    const std::int32_t y1 = std::clamp<std::int32_t>(
        scissor.offset.y + static_cast<std::int32_t>(scissor.extent.height), 0, static_cast<std::int32_t>(g_batch.height));
    if (x1 <= x0 || y1 <= y0) return;
    if (!g_batch.bounds_valid) {
        g_batch.bounds = {{x0, y0}, {static_cast<std::uint32_t>(x1 - x0), static_cast<std::uint32_t>(y1 - y0)}};
        g_batch.bounds_valid = true;
    } else {
        const std::int32_t ux0 = std::min(g_batch.bounds.offset.x, x0);
        const std::int32_t uy0 = std::min(g_batch.bounds.offset.y, y0);
        const std::int32_t ux1 = std::max(g_batch.bounds.offset.x + static_cast<std::int32_t>(g_batch.bounds.extent.width), x1);
        const std::int32_t uy1 = std::max(g_batch.bounds.offset.y + static_cast<std::int32_t>(g_batch.bounds.extent.height), y1);
        g_batch.bounds = {{ux0, uy0}, {static_cast<std::uint32_t>(ux1 - ux0), static_cast<std::uint32_t>(uy1 - uy0)}};
    }
}

void note_fallback_locked() { g_stats.fallback_draws.fetch_add(1, std::memory_order_relaxed); }

VkImageView coarse_depth_view_locked(const RtImage& snap, bool reverse_z, void (*prepare_dispatch)()) {
    if (!snap.image || !snap.view || snap.width < 2 || snap.height < 2 || (snap.width & 1u) || (snap.height & 1u) ||
        snap.format != VK_FORMAT_R32_SFLOAT)
        return VK_NULL_HANDLE;
    if (!ensure_depth_init_locked()) return VK_NULL_HANDLE;
    g_stats.last_reverse_z.store(reverse_z ? 1u : 0u, std::memory_order_relaxed);

    const std::uint32_t hw = snap.width / 2u, hh = snap.height / 2u;
    const std::uint64_t key = static_cast<std::uint64_t>(hw) | (static_cast<std::uint64_t>(hh) << 32);
    CoarseDepth& cd = g_coarse_depths[key];
    if (cd.view && cd.initialised && cd.src_base == snap.base && cd.src_write == snap.last_write && cd.reverse_z == reverse_z) {
        g_stats.coarse_depth_reads.fetch_add(1, std::memory_order_relaxed);
        return cd.view;
    }
    if (!cd.image) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R32_SFLOAT;
        ici.extent = {hw, hh, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(g.device, &ici, nullptr, &cd.image) != VK_SUCCESS) {
            cd.image = VK_NULL_HANDLE;
            return VK_NULL_HANDLE;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(g.device, cd.image, &req);
        if (!image_memory_alloc(req, cd.memory, false)) {
            vkDestroyImage(g.device, cd.image, nullptr);
            cd.image = VK_NULL_HANDLE;
            return VK_NULL_HANDLE;
        }
        vkBindImageMemory(g.device, cd.image, cd.memory.memory, cd.memory.offset);
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = cd.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = VK_FORMAT_R32_SFLOAT;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(g.device, &vci, nullptr, &cd.view) != VK_SUCCESS) {
            defer_destroy_image(cd.image, cd.memory);
            cd = {};
            return VK_NULL_HANDLE;
        }
    }

    if (prepare_dispatch) prepare_dispatch();

    const VkDescriptorSet set = alloc_set_locked(g_depth_set_layout);
    if (!set) return VK_NULL_HANDLE;
    const VkDescriptorImageInfo src_info{VK_NULL_HANDLE, snap.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo smp_info{g_linear_clamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    const VkDescriptorImageInfo dst_info{VK_NULL_HANDLE, cd.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[3]{};
    for (std::uint32_t k = 0; k < 3; ++k) {
        w[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[k].dstSet = set;
        w[k].dstBinding = k;
        w[k].descriptorCount = 1;
    }
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = &src_info;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    w[1].pImageInfo = &smp_info;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[2].pImageInfo = &dst_info;
    vkUpdateDescriptorSets(g.device, 3, w, 0, nullptr);

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    VkImageMemoryBarrier pre{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    pre.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    pre.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    pre.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    pre.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    pre.srcQueueFamilyIndex = pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre.image = cd.image;
    pre.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 1, &pre);

    const DepthCoarsePush push{{1.0f / static_cast<float>(snap.width), 1.0f / static_cast<float>(snap.height)}, hw, hh, reverse_z ? 1u : 0u, 0u};
    rec().bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, g_depth_pipe);
    rec().bind_sets(VK_PIPELINE_BIND_POINT_COMPUTE, g_depth_pipe_layout, 0, 1, &set);
    rec().push_constants(g_depth_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    rec().dispatch((hw + 7u) / 8u, (hh + 7u) / 8u, 1u);

    VkImageMemoryBarrier post{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    post.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    post.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    post.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    post.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    post.srcQueueFamilyIndex = post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post.image = cd.image;
    post.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &post);

    cd.initialised = true;
    cd.src_base = snap.base;
    cd.src_write = snap.last_write;
    cd.reverse_z = reverse_z;
    g_stats.coarse_depth_builds.fetch_add(1, std::memory_order_relaxed);
    g_stats.coarse_depth_reads.fetch_add(1, std::memory_order_relaxed);
    return cd.view;
}

std::uint32_t resolve_locked(bool end_barrier, std::uint64_t written_bases[2], std::uint64_t& sampled_depth_base,
                             void (*set_depth_read_only)(RtImage&)) {
    sampled_depth_base = 0;
    if (!g_batch.active) return 0;
    const Batch b = g_batch;
    g_batch.active = false;
    if (!b.bounds_valid || !b.bounds.extent.width || !b.bounds.extent.height) return 0;

    const std::uint32_t resolve_count = (b.target_count == 2 && b.wrote_second) ? 2u : 1u;
    const VkPipeline pipe = get_resolve_pipeline_locked(b.target_fmt[0], resolve_count == 2 ? b.target_fmt[1] : VK_FORMAT_UNDEFINED);
    if (!pipe) return 0;

    // Make the coarse field writes visible and transition to SHADER_READ_ONLY_OPTIMAL
    // so the resolve pass keeps DCC compression and zero-clear fast-path reads.
    VkImageMemoryBarrier barriers[2]{};
    for (std::uint32_t i = 0; i < resolve_count; ++i) {
        barriers[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[i].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barriers[i].oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barriers[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[i].image = b.field_img[i];
        barriers[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    rec().pipeline_barrier(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                           resolve_count, barriers);

    bool use_depth = b.depth && b.depth_view;
    VkImageLayout depth_layout = VK_IMAGE_LAYOUT_GENERAL;
    if (use_depth) {
        sampled_depth_base = b.depth->base;
        if (b.depth->managed_layout && set_depth_read_only) {
            set_depth_read_only(*b.depth);
            depth_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        }
    }

    const VkDescriptorSet set = alloc_set_locked(g_set_layout);
    if (!set) return 0;

    const VkDescriptorImageInfo infos[4] = {
        {VK_NULL_HANDLE, b.field_view[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, resolve_count == 2 ? b.field_view[1] : b.field_view[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, use_depth ? b.depth_view : b.field_view[0], use_depth ? depth_layout : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {g_linear_clamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
    };
    VkWriteDescriptorSet writes[4]{};
    for (std::uint32_t k = 0; k < 4; ++k) {
        writes[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[k].dstSet = set;
        writes[k].dstBinding = k;
        writes[k].descriptorCount = 1;
        writes[k].descriptorType = k == 3 ? VK_DESCRIPTOR_TYPE_SAMPLER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[k].pImageInfo = &infos[k];
    }
    vkUpdateDescriptorSets(g.device, 4, writes, 0, nullptr);

    VkRenderingAttachmentInfo colors[2]{};
    for (std::uint32_t i = 0; i < resolve_count; ++i) {
        colors[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        colors[i].imageView = b.target_view[i];
        colors[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        colors[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        colors[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        written_bases[i] = b.target[i]->base;
    }
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = b.bounds;
    ri.layerCount = 1;
    ri.colorAttachmentCount = resolve_count;
    ri.pColorAttachments = colors;

    ResolvePush push{};
    push.bounds_i[0] = b.bounds.offset.x;
    push.bounds_i[1] = b.bounds.offset.y;
    push.bounds_i[2] = b.bounds.offset.x + static_cast<std::int32_t>(b.bounds.extent.width) - 1;
    push.bounds_i[3] = b.bounds.offset.y + static_cast<std::int32_t>(b.bounds.extent.height) - 1;
    push.bounds[0] = static_cast<float>(push.bounds_i[0]) + 0.5f;
    push.bounds[1] = static_cast<float>(push.bounds_i[1]) + 0.5f;
    push.bounds[2] = static_cast<float>(push.bounds_i[2]) + 0.5f;
    push.bounds[3] = static_cast<float>(push.bounds_i[3]) + 0.5f;
    push.inv_size[0] = 1.0f / static_cast<float>(b.width);
    push.inv_size[1] = 1.0f / static_cast<float>(b.height);
    push.flags = (resolve_count == 2 ? 1u : 0u) | (use_depth ? 2u : 0u) | (b.reverse_z ? 4u : 0u);

    std::uint32_t push_words[gcn::kUserPushDwords];
    static_assert(sizeof(push_words) == sizeof(push));
    std::memcpy(push_words, &push, sizeof(push));

    const bool deferred = !g.profile && !(g.has_checkpoints && !g.cmd_buffer_marker);
    DrawCmds rcmds(deferred);
    if (!rcmds.begin_rendering(ri)) rec().begin_rendering(ri);
    rcmds.bind_pipeline(pipe);
    rcmds.bind_stage_set(g_pipe_layout, 0, set);
    rcmds.push_user(g_pipe_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, push_words);
    const VkViewport vp{0.0f, 0.0f, static_cast<float>(b.width), static_cast<float>(b.height), 0.0f, 1.0f};
    rcmds.viewport(vp, false);
    rcmds.scissor(b.bounds, false);
    DrawCall call{};
    call.kind = DrawCall::kDirect;
    call.count = 3;
    call.instances = 1;
    rcmds.draw(call);
    rcmds.publish();
    rec().end_rendering(end_barrier);

    const std::uint64_t batches = g_stats.batches.fetch_add(1, std::memory_order_relaxed) + 1;
    if (resolve_count == 2) g_stats.two_target_batches.fetch_add(1, std::memory_order_relaxed);
    if (!g_stats.logged_initial) {
        g_stats.logged_initial = true;
        log_stats("first batch");
    } else if (!g_stats.logged_summary && batches >= 100) {
        g_stats.logged_summary = true;
        log_stats("100 batches");
    }
    return resolve_count;
}

void log_summary() {
    if (g_stats.batches.load(std::memory_order_relaxed) || g_stats.fallback_draws.load(std::memory_order_relaxed))
        log_stats("summary");
}

void shutdown_locked() {
    log_summary();
    for (auto& [_, p] : g_pipelines) {
        if (p) vkDestroyPipeline(g.device, p, nullptr);
    }
    g_pipelines.clear();
    for (auto& [_, pair] : g_fields) {
        for (FieldImage& f : pair.img) {
            if (f.view) defer_destroy_view(f.view);
            if (f.image) defer_destroy_image(f.image, f.memory);
            f = {};
        }
    }
    g_fields.clear();
    for (auto& [_, cd] : g_coarse_depths) {
        if (cd.view) defer_destroy_view(cd.view);
        if (cd.image) defer_destroy_image(cd.image, cd.memory);
        cd = {};
    }
    g_coarse_depths.clear();
    if (g_depth_pipe) {
        vkDestroyPipeline(g.device, g_depth_pipe, nullptr);
        g_depth_pipe = VK_NULL_HANDLE;
    }
    if (g_depth_pipe_layout) {
        vkDestroyPipelineLayout(g.device, g_depth_pipe_layout, nullptr);
        g_depth_pipe_layout = VK_NULL_HANDLE;
    }
    if (g_depth_set_layout) {
        vkDestroyDescriptorSetLayout(g.device, g_depth_set_layout, nullptr);
        g_depth_set_layout = VK_NULL_HANDLE;
    }
    g_depth_init_tried = g_depth_init_ok = false;
    if (g_linear_clamp) {
        vkDestroySampler(g.device, g_linear_clamp, nullptr);
        g_linear_clamp = VK_NULL_HANDLE;
    }
    if (g_vs) {
        vkDestroyShaderModule(g.device, g_vs, nullptr);
        g_vs = VK_NULL_HANDLE;
    }
    if (g_fs) {
        vkDestroyShaderModule(g.device, g_fs, nullptr);
        g_fs = VK_NULL_HANDLE;
    }
    if (g_pipe_layout) {
        vkDestroyPipelineLayout(g.device, g_pipe_layout, nullptr);
        g_pipe_layout = VK_NULL_HANDLE;
    }
    if (g_set_layout) {
        vkDestroyDescriptorSetLayout(g.device, g_set_layout, nullptr);
        g_set_layout = VK_NULL_HANDLE;
    }
    g_batch = {};
    g_stats.batches.store(0, std::memory_order_relaxed);
    g_stats.two_target_batches.store(0, std::memory_order_relaxed);
    g_stats.draws.store(0, std::memory_order_relaxed);
    g_stats.alpha_writes_skipped.store(0, std::memory_order_relaxed);
    g_stats.fallback_draws.store(0, std::memory_order_relaxed);
    g_stats.coarse_depth_builds.store(0, std::memory_order_relaxed);
    g_stats.coarse_depth_reads.store(0, std::memory_order_relaxed);
    g_stats.first_alpha_eq.store(0, std::memory_order_relaxed);
    g_stats.last_reverse_z.store(1, std::memory_order_relaxed);
    g_stats.logged_initial = g_stats.logged_summary = false;
    g_init_tried = g_init_ok = false;
}

}  // namespace gpu::particle_vrs
