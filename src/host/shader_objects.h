#pragma once
#include "host/gpu_internal.h"

namespace gpu {

// Immutable after publication. Draw packets borrow it like the pipeline it replaces.
struct ObjectDraw {
    VkShaderEXT shaders[5]{};  // VS, GS, PS, TCS, TES
    VkPrimitiveTopology topology;
    VkPolygonMode polygon;
    bool discard, clamp, gl_clip, coarse = false;
    uint32_t patch, colors;
    VkBool32 blend[8]{};
    VkColorBlendEquationEXT equations[8]{};
    VkColorComponentFlags masks[8]{};
    std::vector<VkVertexInputBindingDescription2EXT> bindings;
    std::vector<VkVertexInputAttributeDescription2EXT> attributes;

    void prepare(const GfxFixedState& state, const VkPipelineVertexInputStateCreateInfo& input,
                 VkPrimitiveTopology prim, uint32_t control_points);
    void bind(VkCommandBuffer cmd) const;
};

bool init_shader_objects(const std::string& cache);
void save_shader_objects();
VkShaderEXT shader_object(VkShaderStageFlagBits stage, VkShaderStageFlags next, const std::vector<uint32_t>& words,
                          const VkPipelineShaderStageCreateInfo& info, VkDescriptorSetLayout extra = VK_NULL_HANDLE,
                          VkDescriptorSetLayout empty = VK_NULL_HANDLE);
}  // namespace gpu
