// SPDX-License-Identifier: GPL-3.0-or-later
// (starfox) NVIDIA DLSS Super Resolution for the game's upscale (docked mode): the only place that sees NVIDIA's NGX SDK.
// Built with it when CMake gets EVK_NGX_SDK=<sdk folder> (defines SWR_NGX); without it every call says "not available".
// The SDK (NVIDIA's license) is never committed: Hookshot's scripts/ngx_sdk.py fetches it, the tester accepts the license.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan_core.h>

struct SwrNgxImage {
    VkImage image{};
    VkImageView view{};
    VkFormat format{};
    uint32_t width{}, height{};
    VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
};

/// NGX built in (SWR_NGX) and not turned off (SWR_EVK_DLSS=0)
bool SwrNgxWanted();
/// The instance / device extensions NGX needs (empty when not wanted)
std::vector<std::string> SwrNgxInstanceExtensions();
std::vector<std::string> SwrNgxDeviceExtensions();

struct SwrNgxDevice {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    PFN_vkGetInstanceProcAddr gipa{};
    PFN_vkGetDeviceProcAddr gdpa{};
};

/// Records DLSS into cmd (NGX started and its feature made on the first call, made again when a size changes).
/// jitter: in render pixels; mv_scale: what turns the motion texture's values into render pixels. False = not done
bool SwrNgxEvaluate(VkCommandBuffer cmd, const SwrNgxDevice& dev, const SwrNgxImage& color, const SwrNgxImage& depth,
                    const SwrNgxImage& motion, const SwrNgxImage& output, float jitter_x, float jitter_y, float mv_scale_x,
                    float mv_scale_y, bool reset, const SwrNgxImage* bias_mask = nullptr);
