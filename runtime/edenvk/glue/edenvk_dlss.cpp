// SPDX-License-Identifier: GPL-3.0-or-later
// (starfox) NVIDIA DLSS Super Resolution through NVIDIA's NGX (edenvk_dlss.h). The flow follows Hookshot's
// gpu/vk/vk_dlss.cpp (GPL-3.0): NGX started with the renderer's instance and device, DLSS's feature made in a command
// buffer, then evaluated every frame with the colour, depth, motion vectors and jitter.
//
// SWR_EVK_DLSS=0: NGX left out (no extensions asked either). SWR_DLSS_DIR=<folder>: where libnvidia-ngx-dlss.so.* is
// (NGX also looks in <game folder>/ngx). SWR_DLSS_PRESET=<letter> (default K, 0 = NVIDIA's default). SWR_DLSS_LOG=1: NGX's
// own log lines in ours. SWR_DLSS_DEPTH_INVERTED=1 (reversed Z), SWR_DLSS_MODE=dlaa|quality|balanced|performance|ultra
#include "edenvk_dlss.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace {
int env_int(const char* n, int def) {
    const char* e = std::getenv(n);
    return e && *e ? std::atoi(e) : def;
}
}  // namespace

bool SwrNgxWanted() {
#ifdef SWR_NGX
    static const bool on = env_int("SWR_EVK_DLSS", 1) != 0;
    return on;
#else
    return false;
#endif
}

#ifndef SWR_NGX

std::vector<std::string> SwrNgxInstanceExtensions() { return {}; }
std::vector<std::string> SwrNgxDeviceExtensions() { return {}; }
bool SwrNgxEvaluate(VkCommandBuffer, const SwrNgxDevice&, const SwrNgxImage&, const SwrNgxImage&, const SwrNgxImage&,
                    const SwrNgxImage&, float, float, float, float, bool, const SwrNgxImage*) {
    return false;
}

#else

#include "nvsdk_ngx_vk.h"
#include "nvsdk_ngx_helpers.h"
#include "nvsdk_ngx_helpers_vk.h"

namespace {
namespace fs = std::filesystem;

// (this port's own NGX project id; Hookshot has another)
constexpr const char* kProjectId = "3c6e1d52-8f0b-4a7d-b2e9-5a41c07d93f6";

void dlog(const char* fmt, auto... a) {
    std::fprintf(stderr, fmt, a...);
    std::fputc('\n', stderr);
}

void NVSDK_CONV ngx_log(const char* msg, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature) {
    std::fprintf(stderr, "ngx: %s", msg);
}

struct State {
    std::mutex mu;
    bool tried = false, ok = false;
    NVSDK_NGX_Parameter* caps = nullptr;
    NVSDK_NGX_Parameter* params = nullptr;
    NVSDK_NGX_Handle* feature = nullptr;
    uint32_t rw = 0, rh = 0, ow = 0, oh = 0;
    bool refused = false;
    std::vector<std::wstring> paths;
    std::vector<const wchar_t*> path_ptrs;
    std::wstring data;
};
State& st() {
    static State s;
    return s;
}

std::wstring wide(const std::string& s) { return std::wstring(s.begin(), s.end()); }   // (NGX on Linux: ASCII paths)

std::string exe_dir() {
    std::error_code ec;
    const fs::path p = fs::read_symlink("/proc/self/exe", ec);
    return ec ? std::string(".") : p.parent_path().string();
}

bool start(const SwrNgxDevice& dev) {
    State& s = st();
    if (s.tried) return s.ok;
    s.tried = true;
    std::vector<std::string> dirs;
    if (const char* d = std::getenv("SWR_DLSS_DIR"); d && *d) dirs.emplace_back(d);
    dirs.push_back(exe_dir() + "/ngx");
    for (const auto& d : dirs) s.paths.push_back(wide(d));
    for (const auto& p : s.paths) s.path_ptrs.push_back(p.c_str());
    const std::string data = exe_dir() + "/ngx_data";
    std::error_code ec;
    fs::create_directories(data, ec);
    s.data = wide(data);
    NVSDK_NGX_FeatureCommonInfo info{};
    info.PathListInfo.Path = s.path_ptrs.data();
    info.PathListInfo.Length = static_cast<unsigned>(s.path_ptrs.size());
    static const bool verbose = env_int("SWR_DLSS_LOG", 0) > 0;
    info.LoggingInfo.LoggingCallback = verbose ? ngx_log : nullptr;
    info.LoggingInfo.MinimumLoggingLevel = verbose ? NVSDK_NGX_LOGGING_LEVEL_ON : NVSDK_NGX_LOGGING_LEVEL_OFF;
    info.LoggingInfo.DisableOtherLoggingSinks = verbose;
    const NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_Init_with_ProjectID(kProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, "1.0", s.data.c_str(),
                                                                    dev.instance, dev.physical, dev.device, dev.gipa, dev.gdpa, &info);
    if (NVSDK_NGX_FAILED(r)) {
        dlog("vulkan: DLSS: NGX did not start (%#x): not an NVIDIA RTX GPU, or the driver has no NGX", static_cast<unsigned>(r));
        return false;
    }
    if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_GetCapabilityParameters(&s.caps)) || !s.caps) {
        dlog("vulkan: DLSS: NGX has no capabilities for this device");
        return false;
    }
    int available = 0, needs_driver = 0, init = 0;
    NVSDK_NGX_Parameter_GetI(s.caps, NVSDK_NGX_Parameter_SuperSampling_Available, &available);
    NVSDK_NGX_Parameter_GetI(s.caps, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &needs_driver);
    NVSDK_NGX_Parameter_GetI(s.caps, NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, &init);
    if (!available) {
        std::string where;
        for (const auto& d : dirs) where += (where.empty() ? "" : ", ") + d;
        dlog("vulkan: DLSS: not available (%s, init %#x): DLSS's runtime libnvidia-ngx-dlss.so.* goes in %s",
             needs_driver ? "needs a newer NVIDIA driver" : "no runtime or no RTX GPU", static_cast<unsigned>(init), where.c_str());
        return false;
    }
    if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_AllocateParameters(&s.params)) || !s.params) return false;
    dlog("vulkan: DLSS: NGX started");
    s.ok = true;
    return true;
}

unsigned preset() {
    const char* e = std::getenv("SWR_DLSS_PRESET");
    if (!e || !*e) return NVSDK_NGX_DLSS_Hint_Render_Preset_K;
    if (*e == '0') return NVSDK_NGX_DLSS_Hint_Render_Preset_Default;
    const char c = static_cast<char>(*e & ~0x20);
    return c >= 'A' && c <= 'O' ? static_cast<unsigned>(c - 'A' + 1) : NVSDK_NGX_DLSS_Hint_Render_Preset_K;
}

NVSDK_NGX_PerfQuality_Value mode_for(uint32_t rw, uint32_t ow) {
    if (const char* m = std::getenv("SWR_DLSS_MODE")) {
        if (!std::strcmp(m, "dlaa")) return NVSDK_NGX_PerfQuality_Value_DLAA;
        if (!std::strcmp(m, "quality")) return NVSDK_NGX_PerfQuality_Value_MaxQuality;
        if (!std::strcmp(m, "balanced")) return NVSDK_NGX_PerfQuality_Value_Balanced;
        if (!std::strcmp(m, "ultra")) return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
        if (!std::strcmp(m, "performance")) return NVSDK_NGX_PerfQuality_Value_MaxPerf;
    }
    // (the game's own ratio: 1920 -> 3840 is DLSS's Performance, 2x)
    return ow >= rw * 2 ? NVSDK_NGX_PerfQuality_Value_MaxPerf : rw == ow ? NVSDK_NGX_PerfQuality_Value_DLAA
                                                                          : NVSDK_NGX_PerfQuality_Value_MaxQuality;
}

bool prepare(VkCommandBuffer cmd, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh) {
    State& s = st();
    if (s.feature && s.rw == rw && s.rh == rh && s.ow == ow && s.oh == oh) return true;
    if (s.refused && s.rw == rw && s.rh == rh && s.ow == ow && s.oh == oh) return false;
    if (s.feature) {
        NVSDK_NGX_VULKAN_ReleaseFeature(s.feature);   // (a size change: the renderer has waited for the GPU by then)
        s.feature = nullptr;
    }
    s.rw = rw, s.rh = rh, s.ow = ow, s.oh = oh;
    const unsigned p = preset();
    for (const char* k : {NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality,
                          NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance,
                          NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance,
                          NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality})
        NVSDK_NGX_Parameter_SetUI(s.params, k, p);
    NVSDK_NGX_DLSS_Create_Params cp{};
    cp.Feature.InWidth = rw, cp.Feature.InHeight = rh, cp.Feature.InTargetWidth = ow, cp.Feature.InTargetHeight = oh;
    cp.Feature.InPerfQualityValue = mode_for(rw, ow);
    // (the game's colour is LDR sRGB: no HDR, no exposure; motion at the render size)
    cp.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
                              (env_int("SWR_DLSS_DEPTH_INVERTED", 0) ? NVSDK_NGX_DLSS_Feature_Flags_DepthInverted : 0) |
                              (env_int("SWR_DLSS_MV_JITTERED", 0) ? NVSDK_NGX_DLSS_Feature_Flags_MVJittered : 0);
    const NVSDK_NGX_Result r = NGX_VULKAN_CREATE_DLSS_EXT(cmd, 1, 1, &s.feature, s.params, &cp);
    if (NVSDK_NGX_FAILED(r) || !s.feature) {
        dlog("vulkan: DLSS: its feature was not made (%#x) for %ux%u -> %ux%u", static_cast<unsigned>(r), rw, rh, ow, oh);
        s.feature = nullptr;
        s.refused = true;
        return false;
    }
    s.refused = false;
    dlog("vulkan: DLSS: feature made: %ux%u -> %ux%u, mode %d, preset %u", rw, rh, ow, oh, static_cast<int>(cp.Feature.InPerfQualityValue), p);
    return true;
}

NVSDK_NGX_Resource_VK res(const SwrNgxImage& i, bool rw) {
    return NVSDK_NGX_Create_ImageView_Resource_VK(i.view, i.image, {i.aspect, 0, 1, 0, 1}, i.format, i.width, i.height, rw);
}
}  // namespace

std::vector<std::string> SwrNgxInstanceExtensions() {
    std::vector<std::string> out;
    if (!SwrNgxWanted()) return out;
    unsigned ni = 0, nd = 0;
    const char** ie = nullptr;
    const char** de = nullptr;
    if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_RequiredExtensions(&ni, &ie, &nd, &de))) return out;
    for (unsigned i = 0; i < ni; ++i) out.emplace_back(ie[i]);
    return out;
}

std::vector<std::string> SwrNgxDeviceExtensions() {
    std::vector<std::string> out;
    if (!SwrNgxWanted()) return out;
    unsigned ni = 0, nd = 0;
    const char** ie = nullptr;
    const char** de = nullptr;
    if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_RequiredExtensions(&ni, &ie, &nd, &de))) return out;
    for (unsigned i = 0; i < nd; ++i) out.emplace_back(de[i]);
    return out;
}

bool SwrNgxEvaluate(VkCommandBuffer cmd, const SwrNgxDevice& dev, const SwrNgxImage& color, const SwrNgxImage& depth,
                    const SwrNgxImage& motion, const SwrNgxImage& output, float jitter_x, float jitter_y, float mv_scale_x,
                    float mv_scale_y, bool reset, const SwrNgxImage* bias_mask) {
    if (!SwrNgxWanted()) return false;
    State& s = st();
    std::scoped_lock lk{s.mu};
    if (!start(dev)) return false;
    if (!prepare(cmd, color.width, color.height, output.width, output.height)) return false;
    NVSDK_NGX_Resource_VK c = res(color, false), d = res(depth, false), m = res(motion, false), o = res(output, true);
    NVSDK_NGX_VK_DLSS_Eval_Params ep{};
    ep.Feature.pInColor = &c, ep.Feature.pInOutput = &o;
    ep.pInDepth = &d, ep.pInMotionVectors = &m;
    ep.InJitterOffsetX = jitter_x, ep.InJitterOffsetY = jitter_y;
    ep.InRenderSubrectDimensions = {color.width, color.height};
    ep.InReset = reset ? 1 : 0;
    ep.InMVScaleX = mv_scale_x, ep.InMVScaleY = mv_scale_y;
    // (starfox) where translucent layers dominate (fog/dust cards over fast terrain), trust the current colour
    NVSDK_NGX_Resource_VK bm{};
    if (bias_mask) { bm = res(*bias_mask, false); ep.pInBiasCurrentColorMask = &bm; ep.InBiasCurrentColorSubrectBase = {0, 0}; }
    const NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, s.feature, s.params, &ep);
    if (NVSDK_NGX_FAILED(r)) {
        static int n;
        if (n++ < 5) dlog("vulkan: DLSS: evaluation failed (%#x)", static_cast<unsigned>(r));
        return false;
    }
    return true;
}

#endif
