#pragma once
#include "host/upscaler.h"

namespace dlss {
bool installed();
const VkDeviceCreateInfo* prepare(VkInstance instance, VkPhysicalDevice gpu, const VkDeviceCreateInfo* in);
void device_done(VkResult result);
void attach(VkInstance instance, VkPhysicalDevice gpu, VkDevice device, uint32_t frames, UpscalerCaps& caps);
bool evaluate(VkCommandBuffer cb, const UpscaleCall& c);
}  // namespace dlss
