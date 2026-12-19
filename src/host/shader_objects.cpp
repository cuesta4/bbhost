#include "host/shader_objects.h"
#include "core/paced_file.h"
#include "log.h"

#include <fstream>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace gpu {
namespace {
PFN_vkCreateShadersEXT CreateShaders;
PFN_vkGetShaderBinaryDataEXT GetShaderBinaryData;
PFN_vkCmdBindShadersEXT CmdBindShaders;
PFN_vkCmdSetVertexInputEXT CmdSetVertexInput;
PFN_vkCmdSetPolygonModeEXT CmdSetPolygonMode;
PFN_vkCmdSetRasterizationSamplesEXT CmdSetRasterizationSamples;
PFN_vkCmdSetSampleMaskEXT CmdSetSampleMask;
PFN_vkCmdSetAlphaToCoverageEnableEXT CmdSetAlphaToCoverageEnable;
PFN_vkCmdSetColorBlendEnableEXT CmdSetColorBlendEnable;
PFN_vkCmdSetColorBlendEquationEXT CmdSetColorBlendEquation;
PFN_vkCmdSetColorWriteMaskEXT CmdSetColorWriteMask;
PFN_vkCmdSetDepthClampEnableEXT CmdSetDepthClampEnable;
PFN_vkCmdSetDepthClipNegativeOneToOneEXT CmdSetDepthClipNegativeOneToOne;
PFN_vkCmdSetPatchControlPointsEXT CmdSetPatchControlPoints;
PFN_vkCmdSetTessellationDomainOriginEXT CmdSetTessellationDomainOrigin;

// Binary code passed to vkCreateShadersEXT must be 16-byte aligned.
struct alignas(16) Block { char data[16]; };
struct Entry {
    std::once_flag once;
    std::vector<Block> binary;
    uint64_t size = 0;
    std::atomic<VkShaderEXT> shader{};
    bool persistent = false, from_binary = false;
};
struct Header {
    uint32_t magic, version, driver, device;
    uint8_t uuid[VK_UUID_SIZE];
};
struct Record { uint64_t key, size, checksum; };
Header header{};
std::string path;
std::mutex mutex;
std::unordered_map<uint64_t, Entry> entries;
std::atomic<unsigned> loaded{}, compiled{}, failed{};

void load_cache() {
    std::ifstream in(path, std::ios::binary);
    Header h;
    if (!in.read(reinterpret_cast<char*>(&h), sizeof(h)) || std::memcmp(&h, &header, sizeof(h))) return;
    Record r;
    while (in.read(reinterpret_cast<char*>(&r), sizeof(r))) {
        if (!r.size || r.size > (64u << 20)) break;
        std::vector<Block> bytes((r.size + 15) / 16);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), r.size)) break;
        if (fnv1a(bytes.data(), r.size, r.key) != r.checksum) continue;
        Entry& e = entries[r.key];
        e.binary = std::move(bytes);
        e.size = r.size;
        e.persistent = true;
    }
    host_log("gpu: %zu shader object binaries available", entries.size());
}
}  // namespace

bool init_shader_objects(const std::string& cache) {
#define LOAD(name) name = reinterpret_cast<PFN_vk##name##EXT>(vkGetDeviceProcAddr(g.device, "vk" #name "EXT")); if (!name) return false
    LOAD(CreateShaders);
    LOAD(GetShaderBinaryData);
    LOAD(CmdBindShaders);
    LOAD(CmdSetVertexInput);
    LOAD(CmdSetPolygonMode);
    LOAD(CmdSetRasterizationSamples);
    LOAD(CmdSetSampleMask);
    LOAD(CmdSetAlphaToCoverageEnable);
    LOAD(CmdSetColorBlendEnable);
    LOAD(CmdSetColorBlendEquation);
    LOAD(CmdSetColorWriteMask);
    LOAD(CmdSetDepthClampEnable);
    if (g.has_depth_clip_control) { LOAD(CmdSetDepthClipNegativeOneToOne); }
    if (g.has_tessellation) {
        LOAD(CmdSetPatchControlPoints);
        LOAD(CmdSetTessellationDomainOrigin);
    }
#undef LOAD
    if (!cache.empty()) {
        path = cache.substr(0, cache.rfind('/') + 1) + "vulkan-shader-objects.bin";
        VkPhysicalDeviceShaderObjectPropertiesEXT props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &props};
        vkGetPhysicalDeviceProperties2(g.phys, &p);
        header = {0x314f5342, props.shaderBinaryVersion, p.properties.driverVersion, p.properties.deviceID, {}};
        std::memcpy(header.uuid, props.shaderBinaryUUID, VK_UUID_SIZE);
        load_cache();
    }
    return true;
}

VkShaderEXT shader_object(VkShaderStageFlagBits stage, VkShaderStageFlags next, const std::vector<uint32_t>& words,
                          const VkPipelineShaderStageCreateInfo& info, VkDescriptorSetLayout extra,
                          VkDescriptorSetLayout empty) {
    if (words.empty()) return VK_NULL_HANDLE;
    const VkDescriptorSetLayout sets[] = {g.gfx_set_layout, g.gfx_set_layout, cb_push_on() ? g.cb_push_layout : empty,
                                          g.bindless ? g.bindless_layout : empty, extra};
    VkShaderCreateInfoEXT ci{VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
    ci.stage = stage;
    const VkPushConstantRange ranges[] = {{VK_SHADER_STAGE_VERTEX_BIT, gcn::kUserPushOffsetVertex, gcn::kUserPushBytes},
                                          {VK_SHADER_STAGE_FRAGMENT_BIT, gcn::kUserPushOffsetPixel, gcn::kUserPushBytes}};
    if (g.user_push) {
        ci.pushConstantRangeCount = 2;
        ci.pPushConstantRanges = ranges;
    }
    ci.nextStage = next;
    ci.pName = "main";
    ci.pNext = info.pNext;
    if (info.flags & VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT)
        ci.flags = VK_SHADER_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT_EXT;
    ci.pSetLayouts = sets;
    ci.setLayoutCount = extra ? 5 : g.bindless ? 4 : cb_push_on() ? 3 : 2;
    const auto* wave = static_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(ci.pNext);
    const uint32_t spec[] = {uint32_t(stage), next, ci.flags, wave ? wave->requiredSubgroupSize : 0,
                             ci.setLayoutCount, uint32_t(cb_push_on()), uint32_t(g.bindless), ci.pushConstantRangeCount};
    uint64_t key = fnv1a(words.data(), words.size() * 4, fnv1a(spec, sizeof(spec)));
    // Set 4 varies per program. Its handle only identifies the layout inside this device.
    if (extra) key = fnv1a(&extra, sizeof(extra), key);
    Entry* entry;
    {
        std::lock_guard lock(mutex);
        entry = &entries[key];
    }
    Entry& e = *entry;
    std::call_once(e.once, [&] {
        VkShaderEXT shader{};
        if (e.size) {
            ci.codeType = VK_SHADER_CODE_TYPE_BINARY_EXT;
            ci.pCode = e.binary.data();
            ci.codeSize = e.size;
            if (CreateShaders(g.device, 1, &ci, nullptr, &shader) == VK_SUCCESS) {
                ++loaded;
                e.from_binary = true;
            } else shader = VK_NULL_HANDLE;
        }
        if (!shader) {
            ci.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            ci.pCode = words.data();
            ci.codeSize = words.size() * 4;
            if (CreateShaders(g.device, 1, &ci, nullptr, &shader) != VK_SUCCESS) {
                ++failed;
                return;
            }
            ++compiled;
            e.persistent = !t_run_only_cache && !extra;
        }
        e.shader.store(shader, std::memory_order_release);
    });
    return e.shader.load(std::memory_order_acquire);
}

void save_shader_objects() {
    host_log("gpu: shader objects: %u loaded, %u compiled, %u failed", loaded.load(), compiled.load(), failed.load());
    if (path.empty() || !compiled.load()) return;
    HostPacedFile file(path, path + ".tmp");
    if (!file.write(&header, sizeof(header))) return;
    std::vector<std::pair<uint64_t, Entry*>> snapshot;
    {
        std::lock_guard lock(mutex);
        for (auto& [key, entry] : entries) snapshot.emplace_back(key, &entry);
    }
    std::vector<Block> scratch;
    for (auto [key, entry] : snapshot) {
        const VkShaderEXT shader = entry->shader.load(std::memory_order_acquire);
        if (!shader && entry->binary.empty()) continue;
        if (shader && !entry->persistent) continue;
        const Block* data = entry->binary.data();
        size_t size = entry->size;
        if (shader && !entry->from_binary) {
            size = 0;
            if (GetShaderBinaryData(g.device, shader, &size, nullptr) != VK_SUCCESS || !size) continue;
            scratch.resize((size + 15) / 16);
            if (GetShaderBinaryData(g.device, shader, &size, scratch.data()) != VK_SUCCESS) continue;
            data = scratch.data();
        }
        Record r{key, size, fnv1a(data, size, key)};
        if (!file.write(&r, sizeof(r)) || !file.write(data, size)) return;
    }
    if (!file.commit()) host_log("gpu: failed to save shader object cache");
}

void ObjectDraw::prepare(const GfxFixedState& f, const VkPipelineVertexInputStateCreateInfo& vi,
                         VkPrimitiveTopology prim, uint32_t control_points) {
    topology = prim;
    patch = control_points;
    polygon = f.polygon_mode;
    discard = f.rasterizer_discard;
    clamp = f.depth_clamp;
    gl_clip = f.gl_clip_space;
    colors = uint32_t(f.blends.size());
    for (uint32_t i = 0; i < colors; ++i) {
        const auto& b = f.blends[i];
        blend[i] = b.blendEnable;
        masks[i] = b.colorWriteMask;
        equations[i] = {b.srcColorBlendFactor, b.dstColorBlendFactor, b.colorBlendOp,
                        b.srcAlphaBlendFactor, b.dstAlphaBlendFactor, b.alphaBlendOp};
    }
    bindings.reserve(vi.vertexBindingDescriptionCount);
    for (uint32_t i = 0; i < vi.vertexBindingDescriptionCount; ++i) {
        const auto& b = vi.pVertexBindingDescriptions[i];
        bindings.push_back({VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, nullptr, b.binding, b.stride, b.inputRate, 1});
    }
    attributes.reserve(vi.vertexAttributeDescriptionCount);
    for (uint32_t i = 0; i < vi.vertexAttributeDescriptionCount; ++i) {
        const auto& a = vi.pVertexAttributeDescriptions[i];
        attributes.push_back({VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, nullptr, a.location, a.binding, a.format, a.offset});
    }
}

void ObjectDraw::bind(VkCommandBuffer cmd) const {
    constexpr VkShaderStageFlagBits stages[] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
                                               VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT};
    CmdBindShaders(cmd, g.has_tessellation ? 5 : 3, stages, shaders);
    if (g.set_fragment_rate) {
        const VkExtent2D size = coarse ? VkExtent2D{2, 2} : VkExtent2D{1, 1};
        constexpr VkFragmentShadingRateCombinerOpKHR keep[] = {VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
                                                              VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR};
        g.set_fragment_rate(cmd, &size, keep);
    }
    CmdSetVertexInput(cmd, uint32_t(bindings.size()), bindings.data(), uint32_t(attributes.size()), attributes.data());
    vkCmdSetPrimitiveTopology(cmd, topology);
    vkCmdSetPrimitiveRestartEnable(cmd, VK_FALSE);
    if (patch) {
        CmdSetPatchControlPoints(cmd, patch);
        CmdSetTessellationDomainOrigin(cmd, VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT);
    }
    vkCmdSetRasterizerDiscardEnable(cmd, discard);
    CmdSetPolygonMode(cmd, polygon);
    vkCmdSetLineWidth(cmd, 1.f);
    if (!g.dynamic_depth_clamp) CmdSetDepthClampEnable(cmd, clamp);
    if (g.has_depth_clip_control) CmdSetDepthClipNegativeOneToOne(cmd, gl_clip);
    vkCmdSetDepthBiasEnable(cmd, VK_TRUE);  // record_library_state supplies zero factors when disabled
    if (!g.has_depth_bounds) vkCmdSetDepthBoundsTestEnable(cmd, VK_FALSE);
    CmdSetRasterizationSamples(cmd, VK_SAMPLE_COUNT_1_BIT);
    const VkSampleMask mask = ~0u;
    CmdSetSampleMask(cmd, VK_SAMPLE_COUNT_1_BIT, &mask);
    CmdSetAlphaToCoverageEnable(cmd, VK_FALSE);
    if (colors) {
        CmdSetColorBlendEnable(cmd, 0, colors, blend);
        CmdSetColorBlendEquation(cmd, 0, colors, equations);
        CmdSetColorWriteMask(cmd, 0, colors, masks);
    }
}
}  // namespace gpu
