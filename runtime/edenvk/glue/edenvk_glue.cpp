/* SwitchRecomp - Copyright 2026 MZ Labs
   Licensed under the GNU Affero General Public License v3.0, see LICENSE.txt and NOTICE.txt.
   Forks and derived works have to keep the credit to SwitchRecomp by MZ Labs and the startup screen. */
/* renderer=vulkan: the adapter between the SwitchRecomp runtime and Eden's video_core (runtime/edenvk, GPL-3.0).
   Our own GPU front end still reads the pushbuffers, runs the macros (TU104 on Switch 2), schedules Ampere QMDs and
   turns Ampere-only methods into their Maxwell form; every plain engine method then goes to Eden's engines, which
   record the draws and dispatches for its Vulkan rasterizer. Guest memory is one block (g_mem + address), so a device
   address here is the guest CPU address. */
#include <chrono>
#include <list>
#include <filesystem>
#include "common/fs/path_util.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <tuple>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdarg>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/settings.h"
#include "edenvk_dlss.h"
#include <atomic>
#include "core/core.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/frontend/graphics_context.h"
#include "video_core/control/channel_state.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/framebuffer_config.h"
#include "video_core/gpu.h"
#include "video_core/textures/decoders.h"
#include "video_core/host1x/host1x.h"
#include "video_core/memory_manager.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_vulkan/renderer_vulkan.h"

unsigned long long swr_dlss_count;   // (starfox) DLSS stand-in copies so far
unsigned long long swr_present_count;   // (starfox) presents so far
int swr_trace_on;   // (starfox) SWR_EVK_TRACE=N[,M...]: trace every operation of the frame that ends at present N
std::vector<std::array<u64, 4>> swr_last_gfx_images;   // vk_graphics_pipeline.cpp: the last draw's images (tracing)
int swr_blit_plain;   // (starfox) texture_cache.h SwrBlitByAddress: plain blit while set
static int swr_trace_next;   // (starfox) F3: trace the frame after the marked one
extern "C" { int swr_evk_shot_req; }   // (starfox) F3 (backend): this present's picture to evk_mark_<present>.ppm
struct SwrDlssIn { u64 color, depth, motion; float jx, jy, mvx, mvy; unsigned long long present; bool fresh; };
static SwrDlssIn swr_dlss_in{0, 0, 0, 0, 0, 0, 0, ~0ull, false};   // (starfox) the docked prepass's DLSS inputs (edenvk_compute)
namespace Vulkan { extern std::atomic<bool> swr_dlss_failed; }   // vk_texture_cache.cpp: NGX refused or failed
std::vector<std::array<u64, 4>> swr_last_cs_images;   // (starfox) vk_compute_pipeline.cpp: the last dispatch's images

extern "C" {
extern unsigned char* g_mem;
void logf_(int lvl, const char* fmt, ...);
static void swr_evk_exc(const char* fn, const char* what) {
    static int n_;
    if (n_++ < 50) logf_(1, "eden: exception in %s: %s (skipped)\n", fn, what);
}
u8* sm86_lower(const u8* code, u32 max_bytes, int has_sph, u32* out_len, u32* alen, void* inf);
extern int g_sm86_stage;
extern float g_opt_resf;   /* resolution= in the .ini */
extern u32* g_sm86_nmap; extern u32 g_sm86_nnmap;
extern u32 g_sm86_rets[64]; extern u32 g_sm86_nrets;
extern u32 g_sm86_brxb_idx[64], g_sm86_brxb_base[64]; extern u32 g_sm86_nbrxb;
int gmem_read(u64 gva, void* dst, u64 n);
u64 plat_ns(void);
}

/* ---- what the shimmed core/ asks of the runtime */
namespace Core {
namespace Memory {
u8* SwrGuestBase() { return g_mem; }
} // namespace Memory

static System* g_system;

System::System() { g_system = this; }
System::~System() = default;
System& System::GetInstance() { return *g_system; }

namespace Timing {
u64 CoreTiming::GetGPUTicks() const { return plat_ns() * 384 / 625; }   // 614.4 MHz
u64 CoreTiming::GetClockTicks() const { return plat_ns() * 24 / 1250; }  // 19.2 MHz
} // namespace Timing
} // namespace Core

/* CPU write tracking (edenvk_dirty.cpp) */
void edenvk_dirty_scan(const std::function<void(PAddr, size_t)>& cb);
void edenvk_dirty_self(DAddr a, size_t n);
// (starfox) one CPU-write scan per submit (edenvk_submit_begin), not one per fence/barrier: Star Fox signals dozens of
// semaphores a frame and each scan cost ms. A submit sees the CPU writes made before it, as on the console.
// SWR_EVK_SCAN_ALL=1 scans at every InvalidateGPUCache again
static bool swr_scan_now = true;
void Core::System::GatherGPUDirtyMemory(std::function<void(PAddr, size_t)>& cb) {
    static const bool all = getenv("SWR_EVK_SCAN_ALL") != nullptr;
    if (!all && !swr_scan_now) return;
    swr_scan_now = false;
    edenvk_dirty_scan(cb);
}
void Core::SwrDeviceWritten(DAddr a, size_t n) { edenvk_dirty_self(a, n); }

// (starfox) Switch 2 descriptors: ignore Maxwell's layer-base bits (textures/texture.h BaseLayer), unless SWR_EVK_TIC_BASELAYER=1
extern "C" int g_opt_docked;           // runtime main.c (docked=1)
extern "C" char g_swr_upscale[24];     // runtime main.c: the window title shows it
extern "C" int swr_tic_no_base_layer = 0;
extern "C" int swr_gob_alt = 0;   // (starfox) Switch 2 GOB layout for CPU-side (un)swizzles, read by textures/decoders.cpp

namespace {

class SwrContext final : public Core::Frontend::GraphicsContext {};

class SwrWindow final : public Core::Frontend::EmuWindow {
public:
    SwrWindow(Core::Frontend::WindowSystemType type, void* display, void* surface, u32 w, u32 h) {
        window_info.type = type;
        window_info.display_connection = display;
        window_info.render_surface = surface;
        UpdateCurrentFramebufferLayout(w, h);
    }
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<SwrContext>();
    }
    bool IsShown() const override { return true; }
    void Resize(u32 w, u32 h) { UpdateCurrentFramebufferLayout(w, h); }
};

struct Chan {
    std::shared_ptr<Tegra::Control::ChannelState> cs;
    int ampere = 0;
    u64 stage_hi[6]{};   // Switch 2: the high bits of each stage's program address
};

struct Glue {
    std::unique_ptr<Core::System> sys;
    std::unique_ptr<SwrWindow> window;
    Tegra::GPU* gpu = nullptr;   // owned by sys
    std::unique_ptr<Tegra::MemoryManager> gmmu;
    std::map<u32, Chan> chans;
    Chan* cur = nullptr;
    u32 cur_id = ~0u;
    std::recursive_mutex lk;
    // lowered Switch 2 programs, by guest address and the hash of their Ampere bytes
    // nmap/rets/brxb: sm86.c's tables for its BRX and RET forms, in shader.c word indices (header counted)
    struct Blob { u64 hash; std::vector<u8> data; int has_sph; int tex_bank = -1; std::vector<u32> nmap, rets; std::vector<std::pair<u32, u32>> brxb; };
    std::unordered_map<const u8*, Blob*> by_data;
    std::unordered_map<u64, Blob> blobs;
    // Eden finds Maxwell's scheduling words at program offsets that are 0 mod 32, which holds for real Maxwell
    // graphics programs (their header starts at 16 mod 32). Lowered Switch 2 programs start 32-aligned, so each stage
    // gets an address moved to 16 mod 32; this maps it back to the real one
    std::unordered_map<u64, u64> moved;
};
Glue* g;

u64 fnv(const u8* p, size_t n) { u64 h = 1469598103934665603ull; for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; } return h; }

Chan& chan(u32 id) {
    auto it = g->chans.find(id);
    if (it == g->chans.end()) {
        Chan c;
        c.cs = g->gpu->AllocateChannel();
        c.cs->memory_manager = g->gmmu.get();
        g->gpu->InitChannel(*c.cs, 0);
        it = g->chans.emplace(id, std::move(c)).first;
        logf_(1, "vulkan: GPU channel %u created\n", id);
    }
    if (g->cur_id != id) {
        g->gpu->BindChannel(it->second.cs->bind_id);
        g->cur_id = id;
        g->cur = &it->second;
    }
    return it->second;
}

} // namespace

extern "C" {

int g_edenvk_on;

/* type: 1 X11 (display, window), 2 Win32 (hwnd). 1 = the renderer is up */
int edenvk_start(int type, void* display, void* surface, u32 w, u32 h) {
    try {
        g = new Glue;
        {
            extern u64 g_title_id;
            swr_tic_no_base_layer = (g_title_id >> 56) == 0x04 && !getenv("SWR_EVK_TIC_BASELAYER");
            if (swr_tic_no_base_layer) logf_(1, "vulkan: Switch 2 texture descriptors: base layer bits ignored\n");
            swr_gob_alt = (g_title_id >> 56) == 0x04;
            if (swr_gob_alt) logf_(1, "vulkan: Switch 2 GOB layout for block-linear textures (SWR_EVK_GOB_ALT=0 = Maxwell layout)\n");
        }
        Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Vulkan);
        Settings::values.use_asynchronous_gpu_emulation.SetValue(false);
        Settings::values.use_disk_shader_cache.SetValue(false);
        // (starfox) SWR_EVK_ASYNC_SHADERS=1: Eden builds graphics pipelines (translation included) on its worker threads
        // and skips the draw until one is ready. Translating Star Fox's big programs on the GPU thread is what drops the
        // VM to < 1 FPS when a scene brings new shaders (perf 11-17: CFG + structurizer = 25%+ of the GPU thread)
        Settings::values.use_asynchronous_shaders.SetValue(getenv("SWR_EVK_ASYNC_SHADERS") != nullptr);
        if (getenv("SWR_EVK_ASYNC_SHADERS")) logf_(1, "vulkan: asynchronous shader builds (draws wait for their pipeline)\n");
        if (const char* e = getenv("SWR_EVK_ASTC")) {   // cpu / gpu: how ASTC is decoded when the device has no native ASTC
            Settings::values.accelerate_astc.SetValue(!strcmp(e, "cpu") ? Settings::AstcDecodeMode::Cpu : Settings::AstcDecodeMode::Gpu);
        }
        {   // our internal resolution setting drives Eden's rescaler
            using RS = Settings::ResolutionSetup;
            const float r = g_opt_resf;
            Settings::values.resolution_setup.SetValue(r <= 0.3f ? RS::Res1_4X : r <= 0.6f ? RS::Res1_2X : r <= 0.8f ? RS::Res3_4X : r <= 1.1f ? RS::Res1X :
                                                       r <= 1.6f ? RS::Res3_2X : r <= 2.1f ? RS::Res2X : RS::Res3X);
        }
        {   // (starfox) the output filter: Eden defaults to nearest neighbour, so the 3840x2160 window image shimmered when
            // shrunk to a small window (stars doubling and popping) and went blocky when stretched. Bilinear by default;
            // SWR_EVK_FILTER=nearest|bilinear|bicubic|gaussian|lanczos|scaleforce|fsr|area|mitchell|bspline,
            // SWR_EVK_AA=fxaa|smaa (Eden's post AA, off by default)
            using SF = Settings::ScalingFilter;
            const char* e = getenv("SWR_EVK_FILTER");
            const std::string f = e ? e : "bilinear";
            const SF v = f == "nearest" ? SF::NearestNeighbor : f == "bicubic" ? SF::Bicubic : f == "gaussian" ? SF::Gaussian
                       : f == "lanczos" ? SF::Lanczos : f == "scaleforce" ? SF::ScaleForce : f == "fsr" ? SF::Fsr : f == "area" ? SF::Area
                       : f == "mitchell" ? SF::Mitchell : f == "bspline" ? SF::BSpline : SF::Bilinear;
            Settings::values.scaling_filter.SetValue(v);
            // (starfox) FSR's RCAS sharpening, in hundredths of a stop (0 = sharpest; Eden's default 25): it amplifies the
            // dithered noise Star Fox's DLSS would clean up, so the game's upscale stand-in wants less. SWR_EVK_FSR_SHARP=<n>
            if (const char* sh = getenv("SWR_EVK_FSR_SHARP")) Settings::values.fsr_sharpening_slider.SetValue(atoi(sh));
            if (const char* a = getenv("SWR_EVK_AA")) {
                Settings::values.anti_aliasing.SetValue(!strcmp(a, "smaa") ? Settings::AntiAliasing::Smaa
                                                        : !strcmp(a, "fxaa") ? Settings::AntiAliasing::Fxaa : Settings::AntiAliasing::None);
            }
            logf_(1, "vulkan: output filter %s%s%s\n", f.c_str(), getenv("SWR_EVK_AA") ? ", AA " : "", getenv("SWR_EVK_AA") ? getenv("SWR_EVK_AA") : "");
        }
        Settings::UpdateRescalingInfo();
        Settings::UpdateGPUAccuracy();
        g->sys = std::make_unique<Core::System>();
        g->sys->host1x = std::make_unique<Tegra::Host1x::Host1x>(*g->sys);
        const auto wt = type == 2 ? Core::Frontend::WindowSystemType::Windows : Core::Frontend::WindowSystemType::X11;
        g->window = std::make_unique<SwrWindow>(wt, display, surface, w, h);
        g->sys->gpu = std::make_unique<Tegra::GPU>(*g->sys, false, false);
        g->gpu = g->sys->gpu.get();
        auto ctx = g->window->CreateSharedContext();
        auto renderer = std::make_unique<Vulkan::RendererVulkan>(*g->window, g->sys->Host1x().MemoryManager(), *g->gpu, std::move(ctx));
        g->gpu->BindRenderer(std::move(renderer));
        g->gmmu = std::make_unique<Tegra::MemoryManager>(*g->sys, 40, 1ULL << 40, 16, 12);
        g->gpu->InitAddressSpace(*g->gmmu);
        g_edenvk_on = 1;
        logf_(1, "vulkan: Eden renderer started (%ux%u)\n", w, h);
        // (starfox) Eden's pipeline disk cache (SWR_EVK_DISK_CACHE=0 = off): every graphics/compute pipeline the game makes is
        // saved with its shader environment to ~/.local/share/eden/shader/<title id>/vulkan.bin, and the next start rebuilds
        // them all on worker threads here, before the game runs. Without it each new scene translated and built its pipelines
        // on the GPU thread: ~25% of the 165-200 ms stalls at Star Fox's camera cuts (VM 102, perf 11-20).
        // On by default (SWR_EVK_DISK_CACHE=0 = off). Each saved environment carries its lowered Switch 2 program's sm86.c data
        // (SwrBlobExport/Import, "SWR2"): without it the reload decoded garbage. VM 102: cut stalls 108/187/159/82 ms -> gone/87/92/gone
        if (const char* e = getenv("SWR_EVK_DISK_CACHE"); !e || e[0] != '0') {
            extern u64 g_title_id;
            Settings::values.use_disk_shader_cache.SetValue(true);
            {   // in the game's folder, next to its own shader_cache (Eden's CreateDir isn't recursive: ~/.cache/eden didn't exist)
                extern char g_exedir[];
                const std::filesystem::path dir = std::filesystem::path(g_exedir) / "shader_cache" / "eden";
                std::error_code ec; std::filesystem::create_directories(dir, ec);
                Common::FS::SetEdenPath(Common::FS::EdenPath::ShaderDir, dir);
            }
            logf_(1, "vulkan: pipeline disk cache for title %016llx in %s\n", (unsigned long long)g_title_id,
                  Common::FS::PathToUTF8String(Common::FS::GetEdenPath(Common::FS::EdenPath::ShaderDir)).c_str());
            const auto t0 = std::chrono::steady_clock::now();
            g->gpu->Renderer().ReadRasterizer()->LoadDiskResources(g_title_id, std::stop_token{},
                [](VideoCore::LoadCallbackStage st, std::size_t v, std::size_t tot) {
                    static int last = -1; const int d = tot ? static_cast<int>(10 * v / tot) : 0;
                    if (d != last) { last = d; logf_(1, "vulkan: pipeline disk cache: stage %d, %zu of %zu\n", static_cast<int>(st), v, tot); }
                });
            logf_(1, "vulkan: pipeline disk cache ready in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        {   // SWR_EVK_TRACE with 0 in its list: trace from the start until the first present (boot computes, LUT bakes)
            const char* e = getenv("SWR_EVK_TRACE");
            if (e && (!strncmp(e, "0", 1) && (e[1] == 0 || e[1] == ','))) { swr_trace_on = 1; std::fprintf(stderr, "T === trace from the start to the first present\n"); }
        }
        return 1;
    } catch (const std::exception& e) {
        logf_(0, "vulkan: the renderer could not start: %s\n", e.what());
    } catch (...) {
        logf_(0, "vulkan: the renderer could not start\n");
    }
    g = nullptr;   // a half-built renderer is left alone: OpenGL takes over
    return 0;
}


// (starfox) SWR_LOCK_STATS=1: contended waits on the glue mutex, attributed to the glue function (plat.c swr_lock_note)
extern "C" void swr_lock_note(const void* lk, void* ra, unsigned long long ns, const char* tag);
struct SwrTimedLock {
    std::recursive_mutex& m;
    SwrTimedLock(std::recursive_mutex& mm, const char* fn) : m(mm) {
        static const bool on = getenv("SWR_LOCK_STATS") != nullptr;
        if (!on || m.try_lock()) { if (!on) m.lock(); return; }
        const auto t0 = std::chrono::steady_clock::now(); m.lock();
        swr_lock_note(&m, (void*)fn, (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(), fn);
    }
    ~SwrTimedLock() { m.unlock(); }
};
void edenvk_resize(u32 w, u32 h) { if (g) g->window->Resize(w, h); }

void edenvk_map(u64 gva, u64 cpu, u64 size) {
    if (!g) return;
    SwrTimedLock l{g->lk, "edenvk_map"};
    static const int maplog = getenv("SWR_EVK_MAPLOG") != nullptr;   // (starfox) every GPU mapping Eden is given
    if (maplog) std::fprintf(stderr, "edenvk: map gva %llx cpu %llx size %llx\n", (unsigned long long)gva, (unsigned long long)cpu, (unsigned long long)size);
    // (starfox) a REMAP (pages already mapped elsewhere) isn't reported by Eden's MemoryManager (it only notifies when a
    // page's entry type changes), so images/buffers over the range kept the old backing: Star Fox streams texture tiles
    // by remapping sparse texture pages, and the high mips stayed zero (black tiles; with the sparse-zero rule: blocky).
    // Default ON: tell the caches the range changed. SWR_EVK_MAP_MODIFY=0 = Eden's behaviour; SWR_EVK_MAP_MODIFY_LOG=1
    static const int modify = [] { const char* e = getenv("SWR_EVK_MAP_MODIFY"); return e ? atoi(e) : 1; }();
    static const bool modlog = getenv("SWR_EVK_MAP_MODIFY_LOG") != nullptr;
    bool remap = false;
    if (modify) {
        for (u64 off = 0; off < size && !remap; off += 0x1000) {
            const auto old = g->gmmu->GpuToCpuAddress(gva + off);
            if (old && *old != cpu + off) remap = true;
        }
    }
    g->gmmu->Map(gva, cpu, size, Tegra::PTEKind::PITCH, false);
    if (remap) {
        static unsigned long long n;
        if (modlog && n < 200) std::fprintf(stderr, "edenvk: remap gva %llx size %llx -> cpu %llx: caches told\n", (unsigned long long)gva, (unsigned long long)size, (unsigned long long)cpu);
        ++n;
        g->gpu->Renderer().ReadRasterizer()->ModifyGPUMemory(g->gmmu->GetID(), gva, size);
    }
}

/* (starfox) SWR_MME_DMA_FLUSH: before a macro reads its parameters from memory (MME_DMA_READ_FIFOED: indirect draw
   counts, often written by a GPU compute pass), have Eden write back what the GPU changed in that range, so the read
   sees the current values and not the guest copy from before the dispatch */
// (starfox) SWR_EVK_LOCK_BATCH: run_pushbuffer (gpu.c) holds the (recursive) renderer lock across a batch of methods, so
// edenvk_method's own lock is only a re-entry; released between batches so present and map/unmap aren't held up
void edenvk_hold(int on) { if (!g) return; if (on) g->lk.lock(); else g->lk.unlock(); }
void edenvk_flush_gpu(u64 gva, u64 size) {
    if (!g) return;
    SwrTimedLock lock_{g->lk, "edenvk_flush_gpu"};
    try {
        auto* r = g->gpu->Renderer().ReadRasterizer();
        for (u64 off = 0; off < size; ) {
            const u64 pg = (gva + off) & ~u64{0xFFF}; const u64 end = std::min(gva + size, pg + 0x1000);
            if (const auto c = g->gmmu->GpuToCpuAddress(gva + off)) r->FlushRegion(*c, end - (gva + off), VideoCommon::CacheType::All);
            off = end - gva;
        }
    } catch (const std::exception& ex_) { swr_evk_exc(__func__, ex_.what()); } catch (...) { swr_evk_exc(__func__, "?"); }
}

void edenvk_unmap(u64 gva, u64 size) {
    if (!g) return;
    SwrTimedLock l{g->lk, "edenvk_unmap"};
    g->gmmu->Unmap(gva, size);
}

/* engine: 0 3D, 1 compute, 2 inline-to-memory, 3 2D, 4 DMA */
void edenvk_method(u32 ch, u32 engine, u32 m, u32 v, int last) {
    if (!g) return;
    SwrTimedLock lock_{g->lk, "edenvk_method"};   // Eden isn't thread safe: the GPU thread, vi and nvdrv (map/unmap) all come here
    try {
    Chan& c = chan(ch);
    auto& p = *c.cs->payload;
    auto& s = *g->sys;
    switch (engine) {
    case 0: {
        // (starfox) instanced draws sent as plain methods (BEGIN with "subsequent instance", END, repeated) are deferred
        // by Eden and only drawn at the next "first" BEGIN, i.e. inside the NEXT draw, with whatever state that draw has
        // set by then (it sets its vertex streams before its BEGIN): the 9-instance glow draws then used the next effect's
        // vertex buffer with their own 390-index ribbon index buffer -> giant triangles x9 -> the white-outs, lines and
        // spikes. Eden only flushes after macros (CallMacroMethod); on hardware each instance draws at its END. Flush the
        // pending instances before any method that isn't part of the sequence. SWR_EVK_NO_INST_FLUSH=1 = Eden's behaviour
        static const bool no_flush = getenv("SWR_EVK_NO_INST_FLUSH") != nullptr;
        if (!no_flush && m != 0x585 && m != 0x586 && m != 0x5F7 && m != 0x5F8)
            p.maxwell_3d.draw_manager.DrawDeferred(p.maxwell_3d);
        p.maxwell_3d.CallMethod(s, m, v, last != 0);
        break; }
    case 1: p.kepler_compute.CallMethod(s, m, v, last != 0); break;
    case 2: p.kepler_memory.CallMethod(s, m, v, last != 0); break;
    case 3: p.fermi_2d.CallMethod(s, m, v, last != 0); break;
    case 4: p.maxwell_dma.CallMethod(s, m, v, last != 0); break;
    }
    } catch (const std::exception& ex_) { swr_evk_exc(__func__, ex_.what()); } catch (...) { swr_evk_exc(__func__, "?"); }
}

void edenvk_set_ampere(u32 ch) {
    if (!g) return;
    SwrTimedLock lock_{g->lk, "edenvk_set_ampere"};   // Eden isn't thread safe: the GPU thread, vi and nvdrv (map/unmap) all come here
    try {
    chan(ch).ampere = 1;
    } catch (const std::exception& ex_) { swr_evk_exc(__func__, ex_.what()); } catch (...) { swr_evk_exc(__func__, "?"); }
}

/* Switch 2 stage program address (SET_PIPELINE_PROGRAM_ADDRESS_A/B): Eden gets offset = low 32 bits and this base */
void edenvk_stage_addr(u32 ch, u32 stage, u64 addr) {
    if (!g) return;
    SwrTimedLock lock_{g->lk, "edenvk_stage_addr"};   // Eden isn't thread safe: the GPU thread, vi and nvdrv (map/unmap) all come here
    try {
    Chan& c = chan(ch);
    if (stage < 6) c.stage_hi[stage] = addr & ~0xFFFFFFFFull;
    const u32 off = static_cast<u32>(addr);
    const u32 moved = off + ((16 - (off & 31)) & 31);
    if (moved != off) g->moved[(addr & ~0xFFFFFFFFull) + moved] = addr;
    c.cs->payload->maxwell_3d.CallMethod(*g->sys, 0x801 + 16 * stage, moved, true);
    } catch (const std::exception& ex_) { swr_evk_exc(__func__, ex_.what()); } catch (...) { swr_evk_exc(__func__, "?"); }
}

/* Switch 2 DRAW_*_BEGIN_END */
void edenvk_draw(u32 ch, int indexed, u32 topology, u32 first, u32 count, u32 base_vertex, u32 base_instance, u32 instances) {
    if (!g) return;
    SwrTimedLock lock_{g->lk, "edenvk_draw"};   // Eden isn't thread safe: the GPU thread, vi and nvdrv (map/unmap) all come here
    try {
    Chan& c = chan(ch);
    auto& m3d = c.cs->payload->maxwell_3d;
    const auto topo = static_cast<Tegra::Engines::Maxwell3D::Regs::PrimitiveTopology>(topology);
    if (indexed)
        m3d.draw_manager.DrawIndex(m3d, topo, first, count, base_vertex, base_instance, instances ? instances : 1);
    else
        m3d.draw_manager.DrawArray(m3d, topo, first, count, base_instance, instances ? instances : 1);
    } catch (const std::exception& ex_) { swr_evk_exc(__func__, ex_.what()); } catch (...) { swr_evk_exc(__func__, "?"); }
}

/* Switch 2 compute: our front end converted the QMD 3.0 to the 2.x layout and gives the program's code base */
void edenvk_compute(u32 ch, const u32* qmd2, u64 code_base) {
    if (!g) return;
    SwrTimedLock lock_{g->lk, "edenvk_compute"};   // Eden isn't thread safe: the GPU thread, vi and nvdrv (map/unmap) all come here
    try {
    if (!code_base && !qmd2[8]) return;   // NVN's fence QMDs have no program, only releases (our front end writes them)
    Chan& c = chan(ch);
    c.ampere = 1;   // only Switch 2 launches come this way (a compute-only channel never sends 3D methods)
    auto& kc = c.cs->payload->kepler_compute;
    kc.CallMethod(*g->sys, 0x582, static_cast<u32>(code_base >> 32), true);
    kc.CallMethod(*g->sys, 0x583, static_cast<u32>(code_base), true);
    // the program start moved to 0 mod 32 (Eden's scheduling-word rule for compute), mapped back for the code read
    u32 q[64];
    std::memcpy(q, qmd2, sizeof q);
    const u32 moved = q[8] + ((32 - (q[8] & 31)) & 31);
    if (moved != q[8]) g->moved[code_base + moved] = code_base + q[8];
    q[8] = moved;
    {   // (starfox, debug) SWR_EVK_SKIP_SUATOM=1: don't run compute programs with a SUATOM (Ampere 0x593) in their first
        // 64 KB: Star Fox's clustered light injection (packed 10:10:10 light sums into the 58x33 froxel volumes, saturating
        // on overflow), suspected of whiting out the fleet scenes through the volumetric fog
        static const bool skip = getenv("SWR_EVK_SKIP_SUATOM") != nullptr;
        if (skip) {
            static std::unordered_map<u64, bool> has;
            const u64 prog = code_base + qmd2[8];
            auto it = has.find(prog);
            if (it == has.end()) {
                static std::vector<u8> code(0x10000);
                g->gmmu->ReadBlock(prog, code.data(), code.size());
                bool f = false;
                for (size_t i = 0; i + 16 <= code.size() && !f; i += 16) { u64 lo; std::memcpy(&lo, &code[i], 8); f = (lo & 0xFFF) == 0x593; }
                it = has.emplace(prog, f).first;
                if (f) logf_(1, "vulkan: compute program at %llx has SUATOM: skipped (SWR_EVK_SKIP_SUATOM)\n", (unsigned long long)prog);
            }
            if (it->second) return;
        }
    }
    // (starfox, docked) SWR_EVK_SKIP_NET (default on, =0 off): skip the docked temporal network's layers = compute programs with tensor ops
    // (HMMA) that bind no image (they work on buffers). Learned per program on its first dispatch, which still runs
    static const bool skip_net = [] { const char* e = getenv("SWR_EVK_SKIP_NET"); return !e || strcmp(e, "0"); }();   // default on (11-21): =0 runs the network
    static std::unordered_map<u64, int> net_layer;   // -1 unknown, 0 no, 1 yes
    const u64 swr_prog = code_base + qmd2[8];
    // The network's result is what the frame's resolve draw reads (the prepass's RGBA16F output). Skipped, that image
    // gets the scene colour instead: at the first skipped layer of a frame, blit the prepass's colour input (its first
    // 1920x1080-class sampled texture) into its same-size RGBA16F output
    // (11-21 night) Once per PREPASS, not once per present: a frame whose network ran with no present since the last one
    // got no blit, so its resolve post-processed a stale frame. And into EVERY same-size RGBA16F output of the prepass (it
    // rotates three of them; the last one in binding order was not always the one the resolve reads). Either left DLSS a
    // colour that did not match its jitter/motion: 1080p-blocky stretches (the tester). SWR_EVK_NET_BLIT_OLD=1 = the old rule
    static std::vector<std::array<u64, 4>> prev_images;
    static unsigned long long net_blit_present = ~0ull;
    static bool net_blit_due;
    static std::vector<std::array<u64, 4>> prepass_images;   // that prepass's images (other dispatches may come in between)
    static const bool blit_old = getenv("SWR_EVK_NET_BLIT_OLD") != nullptr;
    if (skip_net) {
        auto it = net_layer.find(swr_prog);
        if (it != net_layer.end() && it->second == 1) {
            extern unsigned long long swr_present_count;
            const bool due = blit_old ? net_blit_present != swr_present_count : net_blit_due;
            if (due && !prev_images.empty()) {
                net_blit_present = swr_present_count; net_blit_due = false;
                const auto& prev_images_ = blit_old ? prev_images : prepass_images;
                u64 src = 0, sw = 0, sh = 0; int nd = 0, nok = 0; u64 dst = 0;
                for (const auto& im : prev_images_) if ((im[3] >> 16) == 0 && !src && im[1] >= 640) { src = im[0]; sw = im[1]; sh = im[2]; }
                for (const auto& im : prev_images_) if ((im[3] >> 16) == 2 && (im[3] & 0xFFFF) == 16 && im[1] == sw && im[2] == sh) {
                    if (blit_old) { dst = im[0]; continue; }
                    ++nd; swr_blit_plain = 1;
                    nok += src && g->gpu->Renderer().ReadRasterizer()->SwrBlitByAddress(src, im[0]);
                    swr_blit_plain = 0; dst = im[0];
                }
                if (blit_old) { swr_blit_plain = 1; nd = 1; nok = src && dst && g->gpu->Renderer().ReadRasterizer()->SwrBlitByAddress(src, dst); swr_blit_plain = 0; }
                static int nl; if (nl < 4) { nl++; logf_(1, "vulkan: network skipped: scene %llx -> %d network output(s) (last %llx): %d copied\n", (unsigned long long)src, nd, (unsigned long long)dst, nok); }
            }
            return;
        }
    }
    kc.SwrLaunch(q);
    if (skip_net) {
        prev_images = swr_last_cs_images;
        bool col = false, out16 = false;   // a prepass (sampled colour + RGBA16F output): its network blit is due
        for (const auto& im : prev_images) { const u64 k = im[3] >> 16, f = im[3] & 0xFFFF; col |= k == 0 && im[1] >= 640; out16 |= k == 2 && f == 16; }
        if (col && out16) { net_blit_due = true; prepass_images = prev_images; }
    }
    {   // (starfox) DLSS's inputs: the docked prepass samples the scene colour (A8B8G8R8_SRGB), its depth (D32_FLOAT_S8_UINT)
        // and motion (R16G16_FLOAT) and writes RGBA16F; its c0+0x1b0/0x1b4 is the frame's jitter (render pixels, Lichii).
        // Kept for the game's upscale dispatch later in the same frame (memory starfox-dlss-plan-2026-11-21)
        u64 col = 0, dep = 0, mot = 0; bool out16 = false;
        for (const auto& im : swr_last_cs_images) {
            const u64 kind = im[3] >> 16, f = im[3] & 0xFFFF;
            if (kind == 0 && f == 51 && !col) col = im[0];
            if (kind == 0 && f == 111 && !dep) dep = im[0];
            if (kind == 0 && f == 46 && !mot) mot = im[0];
            if (kind == 2 && f == 16) out16 = true;
        }
        const auto& ld = kc.launch_description;
        if (col && dep && mot && out16 && (ld.const_buffer_enable_mask.Value() & 1) && ld.const_buffer_config[0].size.Value() >= 0x1e8) {
            u32 w[0x1e8 / 4] = {};
            g->gmmu->ReadBlock(ld.const_buffer_config[0].Address(), w, sizeof w);
            float jx, jy, ax, ay; std::memcpy(&jx, &w[0x1b0 / 4], 4); std::memcpy(&jy, &w[0x1b4 / 4], 4);
            std::memcpy(&ax, &w[0x1a0 / 4], 4); std::memcpy(&ay, &w[0x1a4 / 4], 4);
            float sx, sy, px, py; std::memcpy(&sx, &w[0x198 / 4], 4); std::memcpy(&sy, &w[0x19c / 4], 4);   // (the prepass's own motion scale)
            std::memcpy(&px, &w[0x1e0 / 4], 4); std::memcpy(&py, &w[0x1e4 / 4], 4);
            extern unsigned long long swr_present_count;
            swr_dlss_in = {col, dep, mot, jx, jy, sx, sy, swr_present_count, true};   // (sx, sy: -960, 540 docked: clip-space deltas -> pixels)
            {   // (11-24, debug) SWR_DLSS_C0_LOG=<from>-<to>: every prepass c0 word (up to 0x400 bytes) that changed since the last
                // prepass, jitter (0x1b0/0x1b4) left out: look for the game's history-reset word at camera cuts
                static int from = -1, to = -1;
                if (from < 0) { from = 0; to = -1; if (const char* e = getenv("SWR_DLSS_C0_LOG")) std::sscanf(e, "%d-%d", &from, &to); }
                if (to >= 0 && (int)swr_present_count >= from && (int)swr_present_count <= to) {
                    static u32 prev[0x100]; static bool have;
                    u32 cur[0x100] = {};
                    const u32 n = std::min<u32>(0x400, ld.const_buffer_config[0].size.Value()) / 4;
                    g->gmmu->ReadBlock(ld.const_buffer_config[0].Address(), cur, n * 4);
                    std::string o; char t[48];
                    for (u32 i = 0; i < n && have; ++i) {
                        if (i == 0x1b0 / 4 || i == 0x1b4 / 4 || cur[i] == prev[i]) continue;
                        float fa, fb; std::memcpy(&fa, &prev[i], 4); std::memcpy(&fb, &cur[i], 4);
                        std::snprintf(t, sizeof t, " %x:%08x->%08x(%.4g)", i * 4, prev[i], cur[i], fb); o += t;
                    }
                    logf_(1, "vulkan: prepass c0 present %llu (%u words):%s\n", swr_present_count, n, o.c_str());
                    std::memcpy(prev, cur, sizeof cur); have = true;
                }
            }
            {   // (11-21 night) the prepass's other per-frame values, logged when they change: c0+0x1e0/0x1e4 looks like a render
                // scale (1.0 seen); the text/Arwings go 1080p-soft at random (the tester) = dynamic resolution?
                static u32 last[8]; static int nch;
                const u32 now[8] = {w[0x1e0 / 4], w[0x1e4 / 4], w[0x1a0 / 4], w[0x1a4 / 4], w[0x198 / 4], w[0x19c / 4], w[0x1b8 / 4], w[0x1bc / 4]};
                if (std::memcmp(now, last, sizeof now) && nch < 400) {
                    ++nch; std::memcpy(last, now, sizeof now);
                    float f[8]; std::memcpy(f, now, sizeof f);
                    logf_(1, "vulkan: prepass c0 changed at present %llu: 1e0 %g %g | 1a0 %g %g | 198 %g %g | 1b8 %g %g\n", swr_present_count,
                          f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
                }
            }
            {   // the colour as the prepass reads it, for DLSS: the resolve draw overwrites this image before the upscale
                // SWR_DLSS_SNAP=1 (test only): the copy is BEFORE the resolve's post-processing (exposure, grading): too dark
                static const bool snap = [] { const char* e = getenv("SWR_DLSS_SNAP"); const char* u = getenv("SWR_EVK_UPSCALER");
                    return (e && *e == '1') && SwrNgxWanted() && !(u && (!strcmp(u, "fsr") || !strcmp(u, "native") || !strcmp(u, "bilinear"))); }();
                if (snap) g->gpu->Renderer().ReadRasterizer()->SwrDlssByAddress(col, 0, 0, 0, 0, 0, 0, 0, false, 51u);
            }
            static int nl; if (nl < 12) { nl++; logf_(1, "vulkan: DLSS inputs: colour %llx depth %llx motion %llx jitter %.4f %.4f (c0+1a0 %.6f %.6f, mv scale c0+198 %.6f %.6f, c0+1e0 %.6f %.6f) present %llu\n",
                (unsigned long long)col, (unsigned long long)dep, (unsigned long long)mot, jx, jy, ax, ay, sx, sy, px, py, swr_present_count); }
        }
    }
    if (skip_net && !net_layer.count(swr_prog)) {
        static std::vector<u8> code(0x40000);
        g->gmmu->ReadBlock(swr_prog, code.data(), code.size());
        bool hmma = false;
        for (size_t k = 0; k + 16 <= code.size() && !hmma; k += 16) { u64 lo; std::memcpy(&lo, &code[k], 8); hmma = (lo & 0xFFF) == 0x23c; }
        const int layer = hmma && swr_last_cs_images.empty() ? 1 : 0;
        net_layer[swr_prog] = layer;
        if (layer) logf_(1, "vulkan: compute program %llx = a network layer (tensor ops, no images): skipped from now on (SWR_EVK_SKIP_NET)\n", (unsigned long long)swr_prog);
    }
    {   // (starfox) SWR_DLSS_JITTER_LOG=1, part 2: any compute whose c0 is >= 0x27c bytes (the DLSS prepass family in
        // Lichii's notes: colour handle +0x278, jitter +0x1b0/+0x1b4 in input pixels)
        static const bool jl = getenv("SWR_DLSS_JITTER_LOG") != nullptr; static int nb;
        const auto& ld = kc.launch_description;
        if (jl && nb < 80 && (ld.const_buffer_enable_mask.Value() & 1) && ld.const_buffer_config[0].size.Value() >= 0x27c) {
            ++nb;
            u32 w[0x360 / 4] = {};
            g->gmmu->ReadBlock(ld.const_buffer_config[0].Address(), w, std::min<u32>(sizeof w, ld.const_buffer_config[0].size.Value()));
            float jx, jy; std::memcpy(&jx, &w[0x1b0 / 4], 4); std::memcpy(&jy, &w[0x1b4 / 4], 4);
            extern unsigned long long swr_present_count;
            logf_(0, "edenvk: bigc0 %llx present %llu size %x jitter %.4f %.4f | 278=%08x 290=%08x 298=%08x 328=%08x 348=%08x\n",
                  (unsigned long long)(code_base + qmd2[8]), swr_present_count, (unsigned)ld.const_buffer_config[0].size.Value(), jx, jy,
                  w[0x278 / 4], w[0x290 / 4], w[0x298 / 4], w[0x328 / 4], w[0x348 / 4]);
        }
    }
    {   // SWR_EVK_C0_DUMP=<program hex>[,<program hex>...]: the first 0x800 bytes of c0 of that compute program, 3 times
        // (to decode the NVN 2 driver's c0 layout: storage-buffer descriptors for global loads)
        static std::vector<u64> want; static int init; static std::unordered_map<u64, int> said;
        if (!init) { init = 1; const char* e = getenv("SWR_EVK_C0_DUMP"); while (e && *e) { char* t; const u64 v = strtoull(e, &t, 16); if (t == e) break; want.push_back(v); e = t; if (*e == ',') ++e; } }
        const u64 prog = code_base + qmd2[8];
        if (!want.empty() && std::find(want.begin(), want.end(), prog) != want.end() && said[prog] < 3) {
            ++said[prog];
            const auto& ld = kc.launch_description;
            for (u32 b = 0; b < 8; ++b) {
                if (!((ld.const_buffer_enable_mask.Value() >> b) & 1)) continue;
                logf_(0, "edenvk: c0dump %llx #%d c%u at %llx size %x\n", (unsigned long long)prog, said[prog], b,
                      (unsigned long long)ld.const_buffer_config[b].Address(), (unsigned)ld.const_buffer_config[b].size.Value());
            }
            // SWR_EVK_C0_DUMP_BANK=<n>: dump that constant buffer instead of c0
            static const u32 bank = [] { const char* e = getenv("SWR_EVK_C0_DUMP_BANK"); return e ? static_cast<u32>(atoi(e)) & 7u : 0u; }();
            if ((ld.const_buffer_enable_mask.Value() >> bank) & 1) {
                const u32 sz = std::min<u32>(0x800, ld.const_buffer_config[bank].size.Value());
                std::vector<u32> w(sz / 4);
                g->gmmu->ReadBlock(ld.const_buffer_config[bank].Address(), w.data(), sz);
                for (u32 i = 0; i < w.size(); i += 8) {
                    bool nz = false; for (u32 j = i; j < i + 8 && j < w.size(); ++j) nz |= w[j] != 0;
                    if (!nz) continue;
                    logf_(0, "edenvk: c0dump %llx +%03x:", (unsigned long long)prog, i * 4);
                    for (u32 j = i; j < i + 8 && j < w.size(); ++j) logf_(0, " %08x", w[j]);
                    logf_(0, "\n");
                }
            }
        }
    }
    if (swr_trace_on) {   // SWR_EVK_TRACE: the dispatch (its images, when its pipeline built)
        std::fprintf(stderr, "T compute %llx grid %ux%ux%u:", (unsigned long long)(code_base + qmd2[8]), q[12] & 0x7FFFFFFF, q[13] & 0xFFFF, q[13] >> 16);
        for (const auto& im : swr_last_cs_images) std::fprintf(stderr, " %s %llx %llux%llu f%llu;", (im[3] >> 16) == 0 ? "tex" : (im[3] >> 16) == 1 ? "img" : "OUT",
                                                              (unsigned long long)im[0], (unsigned long long)im[1], (unsigned long long)im[2], (unsigned long long)(im[3] & 0xFFFF));
        std::fprintf(stderr, "\n");
    }
    {   // (starfox) SWR_EVK_QMD_LOG=1: each compute program's launch sizes once (grid, block, shared/local memory)
        static const bool ql = getenv("SWR_EVK_QMD_LOG") != nullptr;
        static std::unordered_map<u64, int> seen;
        const u64 prog = code_base + qmd2[8];
        if (ql && seen.emplace(prog, 1).second) {
            const auto& ld = kc.launch_description;
            logf_(0, "edenvk: qmd %llx grid %ux%ux%u block %ux%ux%u shared %u (qmd2[17] %08x) local +%u -%u crs %u barriers %u\n",
                  (unsigned long long)prog, (unsigned)ld.grid_dim_x.Value(), (unsigned)ld.grid_dim_y.Value(), (unsigned)ld.grid_dim_z.Value(),
                  (unsigned)ld.block_dim_x.Value(), (unsigned)ld.block_dim_y.Value(), (unsigned)ld.block_dim_z.Value(),
                  (unsigned)ld.shared_alloc.Value(), qmd2[17], (unsigned)ld.local_pos_alloc.Value(), (unsigned)ld.local_neg_alloc.Value(),
                  (unsigned)ld.local_crs_alloc.Value(), (unsigned)ld.barrier_alloc.Value());
        }
    }
    {   // (starfox) DLSS stand-in, as on the OpenGL path: Star Fox's DLSS compute runs on tensor cores (HMMA, LDSM...)
        // that Eden can't translate, so its 1920x1080 output stayed black and so did everything presented from it.
        // After that dispatch, blit the frame it reads (SWR_DLSS_SRC, default 81311d2000, 1600x900) over its output
        // (SWR_DLSS_DST, default 81226f1000), scaled. The program is recognised by an HMMA (Ampere opcode 0x23c) in its
        // first 64 KB. SWR_NO_DLSS_STANDIN=1 turns it off
        // SWR_DLSS_DST is a comma list: the game alternates two 1920x1080 sRGB outputs (81226f1000 and 81118f1000, one
        // per frame); with only one filled, every other frame showed the UI over black (the tester 11-16: "vibrating").
        // Each address that has an image gets the copy
        static int off = -1; static u64 srcva; static std::vector<u64> dstvas; static bool want_dlss;
        if (off < 0) {
            // (starfox 11-21) the game's own upscale pass now runs correctly in Eden (handheld: clean, no bars), and the
            // stand-in's copy left horizontal black bars (the tester) - so it is off unless asked for:
            // SWR_EVK_UPSCALER=native (default) | fsr | bilinear | alt (texture_cache.h). Docked mode's native temporal
            // network is still broken (vertical stripes) either way
            // (starfox 11-21 evening) default "auto": NVIDIA's driver -> fsr (the game's network shows dashes there, worst
            // docked; cause still open, memory starfox-ndsr-dashes-2026-11-21), any other GPU -> native. Real DLSS replaces
            // the fsr stand-in on NVIDIA later
            const char* up = getenv("SWR_EVK_UPSCALER");
            const bool nv = g->gpu->Renderer().GetDeviceVendor() == "Nvidia";
            const bool autom = !up || !strcmp(up, "auto");
            // DLSS: asked for (dlss) or auto on NVIDIA's driver with NGX built in; used when the frame has the docked prepass's
            // inputs, FSR otherwise (handheld, the title's spatial pass)
            want_dlss = SwrNgxWanted() && ((up && !strcmp(up, "dlss")) || (autom && nv));
            off = getenv("SWR_NO_DLSS_STANDIN") != nullptr || (up && !strcmp(up, "native")) || (autom && !nv);
            // RCAS sharpening, hundredths of a stop (0 = sharpest, Eden 25). Handheld 100 (the tester: fur pixelated at 25);
            // docked 200 = the softest: the skipped temporal network leaves the 1080p frame aliased and RCAS made it brutal
            if (!off && !getenv("SWR_EVK_FSR_SHARP")) Settings::values.fsr_sharpening_slider.SetValue(g_opt_docked ? 200 : 100);
            std::snprintf(g_swr_upscale, sizeof g_swr_upscale, "%s", off ? "native" : autom ? "FSR" : up);
            logf_(1, "vulkan: upscale: %s%s\n", off ? "the game's own pass" : autom ? "fsr" : up, autom ? " (auto)" : "");
            const char* e = getenv("SWR_DLSS_SRC"); srcva = e ? strtoull(e, nullptr, 16) : 0x81311d2000ull;
            e = getenv("SWR_DLSS_DST"); const char* p = e ? e : "81226f1000,81118f1000";
            while (*p) { char* q; const u64 v = strtoull(p, &q, 16); if (q == p) break; dstvas.push_back(v); p = q; if (*p == ',') ++p; }
        }
        if (!off) {
            const u64 prog = code_base + qmd2[8];
            static std::unordered_map<u64, bool> is_dlss;
            auto it = is_dlss.find(prog);
            if (it == is_dlss.end()) {
                static std::vector<u8> code(0x40000);   // 256 KB: a DLSS variant may have its tensor ops further in
                g->gmmu->ReadBlock(prog, code.data(), code.size());
                bool hmma = false;
                for (size_t i = 0; i + 16 <= code.size() && !hmma; i += 16) {
                    u64 lo; std::memcpy(&lo, &code[i], 8);
                    hmma = (lo & 0xFFF) == 0x23c;
                }
                it = is_dlss.emplace(prog, hmma).first;
                {   // SWR_EVK_CS_LOG=1: every new compute program, with the present count, so a scene change shows
                    static const bool cl = getenv("SWR_EVK_CS_LOG") != nullptr; static int nn;
                    extern unsigned long long swr_present_count;
                    if (cl && nn < 300) { nn++; logf_(0, "edenvk: new compute program %llx (present %llu)%s\n", (unsigned long long)prog, swr_present_count, hmma ? " TENSOR" : ""); }
                }
                if (hmma) logf_(1, "vulkan: compute program at %llx has tensor-core ops: DLSS stand-in after it\n", (unsigned long long)prog);
            }
            {   // SWR_EVK_CS_LOG=1: the images of DLSS dispatches and of dispatches writing a big image
                static const bool cl = getenv("SWR_EVK_CS_LOG") != nullptr; static int nd, nb;
                bool big = false; for (const auto& im : swr_last_cs_images) if ((im[3] >> 16) == 2 && im[1] >= 1280) big = true;
                if (cl && ((it->second && nd < 4) || (big && nb < 12))) {
                    (it->second ? nd : nb)++;
                    logf_(0, "edenvk: compute %llx%s:", (unsigned long long)prog, it->second ? " (DLSS)" : "");
                    for (const auto& im : swr_last_cs_images) logf_(0, " [%s %llx %llux%llu f%llu]", (im[3] >> 16) == 0 ? "tex" : (im[3] >> 16) == 1 ? "img" : "OUT",
                                                                  (unsigned long long)im[0], (unsigned long long)im[1], (unsigned long long)im[2], (unsigned long long)(im[3] & 0xFFFF));
                    logf_(0, "\n");
                }
            }
            if (it->second) {   // (starfox) SWR_DLSS_JITTER_LOG=1: the DLSS prepass reads its jitter (input pixels) at c0+0x1b0/0x1b4
                // (Lichii docs/STARFOX_UPSCALE_STANDIN.md); colour/input/output handles at c0+0x278/0x328/0x348
                static const bool jl = getenv("SWR_DLSS_JITTER_LOG") != nullptr; static int nj;
                const auto& ld = kc.launch_description;
                if (jl && nj < 60 && (ld.const_buffer_enable_mask.Value() & 1)) {
                    ++nj;
                    u32 w[0x360 / 4] = {};
                    g->gmmu->ReadBlock(ld.const_buffer_config[0].Address(), w, std::min<u32>(sizeof w, ld.const_buffer_config[0].size.Value()));
                    float jx, jy; std::memcpy(&jx, &w[0x1b0 / 4], 4); std::memcpy(&jy, &w[0x1b4 / 4], 4);
                    extern unsigned long long swr_present_count;
                    logf_(0, "edenvk: dlss %llx present %llu jitter %.4f %.4f | c0 278=%08x 328=%08x 348=%08x 350=%08x\n", (unsigned long long)prog,
                          swr_present_count, jx, jy, w[0x278 / 4], w[0x328 / 4], w[0x348 / 4], w[0x350 / 4]);
                    if (nj <= 4) {   // the first few: every non-zero word of c0 (find the jitter pair when the layout differs)
                        std::string o; char t[40];
                        for (u32 i = 0; i < sizeof w / 4; ++i) if (w[i]) { float f; std::memcpy(&f, &w[i], 4); std::snprintf(t, sizeof t, " %x=%08x(%.3g)", i * 4, w[i], f); o += t; }
                        logf_(0, "edenvk: dlss c0 at %llx size %x:%s\n", (unsigned long long)ld.const_buffer_config[0].Address(), (unsigned)ld.const_buffer_config[0].size.Value(), o.c_str());
                        for (u32 b2 = 1; b2 < 8; ++b2) if ((ld.const_buffer_enable_mask.Value() >> b2) & 1) {
                            u32 v[0x400 / 4] = {};
                            g->gmmu->ReadBlock(ld.const_buffer_config[b2].Address(), v, std::min<u32>(sizeof v, ld.const_buffer_config[b2].size.Value()));
                            std::string o2; char t2[40];
                            for (u32 i = 0; i < std::min<u32>(sizeof v, ld.const_buffer_config[b2].size.Value()) / 4; ++i)
                                if (v[i]) { float f; std::memcpy(&f, &v[i], 4); std::snprintf(t2, sizeof t2, " %x=%08x(%.3g)", i * 4, v[i], f); o2 += t2; }
                            logf_(0, "edenvk: dlss c%u at %llx size %x:%s\n", b2, (unsigned long long)ld.const_buffer_config[b2].Address(), (unsigned)ld.const_buffer_config[b2].size.Value(), o2.c_str());
                        }
                    }
                }
            }
            if (it->second) {
                // the DLSS dispatch's own bindings: its biggest written image is the output, its biggest colour input
                // smaller than that the frame (cutscenes render elsewhere than 81311d2000). SWR_DLSS_SRC set = fixed addresses
                static const bool fixed = getenv("SWR_DLSS_SRC") != nullptr;
                u64 asrc = 0, adst = 0, sa = 0, da = 0; u32 adst_w = 0, adst_h = 0, adst_f = 0;
                for (const auto& im : swr_last_cs_images) if ((im[3] >> 16) == 2 && im[1] * im[2] > da) {
                    da = im[1] * im[2]; adst = im[0]; adst_w = static_cast<u32>(im[1]); adst_h = static_cast<u32>(im[2]); adst_f = static_cast<u32>(im[3] & 0xFFFF); }
                for (const auto& im : swr_last_cs_images) {
                    const u64 f = im[3] & 0xFFFF, a = im[1] * im[2];
                    const bool colour = f == 16 || f == 21 || f == 0 || f == 51 || f == 35;
                    if ((im[3] >> 16) != 2 && colour && a < da && a > sa) { sa = a; asrc = im[0]; }
                }
                // (11-21) the prepass's inputs are used once, at the next upscale, whatever the present count (it was required to be
                // the same present: a present landing between the two dropped that frame to FSR and broke DLSS's history)
                static unsigned dl_n, fb_n, fb_noin, fb_img; static auto dl_t = std::chrono::steady_clock::now();
                if (want_dlss && std::chrono::steady_clock::now() - dl_t > std::chrono::seconds(1)) {   // once a second: what ran
                    if (dl_n + fb_n) logf_(1, "vulkan: upscale last second: DLSS %u, fallback %u (no prepass inputs %u, images not found %u)\n", dl_n, fb_n, fb_noin, fb_img);
                    dl_n = fb_n = fb_noin = fb_img = 0; dl_t = std::chrono::steady_clock::now(); }
                if (want_dlss && !(swr_dlss_in.fresh && swr_present_count - swr_dlss_in.present <= 2)) ++fb_noin;
                if (!fixed && asrc && adst && want_dlss && swr_dlss_in.fresh && swr_present_count - swr_dlss_in.present <= 2 && !Vulkan::swr_dlss_failed.load()) {
                    swr_dlss_in.fresh = false;
                    // The motion scale is the prepass's own (c0+0x198/0x19c: clip-space deltas to pixels, -960/540 at 1080p): on
                    // Switch 2 the game's network IS DLSS, fed the way NVIDIA's DLSS wants. SWR_DLSS_MV / SWR_DLSS_JITTER=<sx>,<sy>:
                    // multipliers on top (tests)
                    static float mvx = 1.f, mvy = 1.f, jsx = 1.f, jsy = 1.f; static bool init_s;
                    if (!init_s) { init_s = true;
                        if (const char* e = getenv("SWR_DLSS_MV")) std::sscanf(e, "%f,%f", &mvx, &mvy);
                        if (const char* e = getenv("SWR_DLSS_JITTER")) std::sscanf(e, "%f,%f", &jsx, &jsy); }
                    static unsigned long long last = 0;
                    const bool reset = last + 4 < swr_present_count;
                    const bool ok = g->gpu->Renderer().ReadRasterizer()->SwrDlssByAddress(asrc, swr_dlss_in.depth, swr_dlss_in.motion, adst,
                        swr_dlss_in.jx * jsx, swr_dlss_in.jy * jsy, swr_dlss_in.mvx * mvx, swr_dlss_in.mvy * mvy, reset,
                        51u /* A8B8G8R8_SRGB */, 111u /* D32_FLOAT_S8_UINT */, 46u /* R16G16_FLOAT */,
                        adst_f, adst_w, adst_h);   // (the output exactly as the dispatch binds it)
                    if (!ok) ++fb_img;
                    static int nd; if (nd < 4) { nd++; logf_(1, "vulkan: DLSS %llx -> %llx (depth %llx motion %llx): %s\n", (unsigned long long)asrc,
                        (unsigned long long)adst, (unsigned long long)swr_dlss_in.depth, (unsigned long long)swr_dlss_in.motion, ok ? "recorded" : "an image is missing"); }
                    if (ok) { last = swr_present_count; ++dl_n; std::snprintf(g_swr_upscale, sizeof g_swr_upscale, "DLSS"); extern unsigned long long swr_dlss_count; ++swr_dlss_count; goto dlss_done; }
                }
                if (!fixed && asrc && adst) {
                    if (want_dlss) { ++fb_n; std::snprintf(g_swr_upscale, sizeof g_swr_upscale, "FSR"); }
                    const bool ok = g->gpu->Renderer().ReadRasterizer()->SwrBlitByAddress(asrc, adst);
                    static int na; if (na < 6) { na++; logf_(1, "vulkan: DLSS stand-in (bindings) %llx -> %llx: %s\n", (unsigned long long)asrc, (unsigned long long)adst, ok ? "copied" : "an image is missing"); }
                    extern unsigned long long swr_dlss_count; if (ok) { ++swr_dlss_count; goto dlss_done; }
                }
            }
            if (it->second && getenv("SWR_DLSS_SRC")) {   // fixed addresses only when asked for: after a network layer (no images)
                // this copied an old frame into the output mid-frame (the black bars the tester saw with the stand-in)
                static int nl; char said[160]; int sl = 0; said[0] = 0;
                for (const u64 dstva : dstvas) {
                    const bool ok = g->gpu->Renderer().ReadRasterizer()->SwrBlitByAddress(srcva, dstva);
                    if (sl < 140) sl += std::snprintf(said + sl, sizeof said - sl, " %llx:%s", (unsigned long long)dstva, ok ? "copied" : "none");
                }
                if (nl < 8) { nl++; logf_(1, "vulkan: DLSS stand-in from %llx ->%s\n", (unsigned long long)srcva, said); }
                extern unsigned long long swr_dlss_count; ++swr_dlss_count;
            }
            dlss_done:;
        }
    }
    } catch (const std::exception& ex_) { swr_evk_exc(__func__, ex_.what()); } catch (...) { swr_evk_exc(__func__, "?"); }
}

/* the end of a GPFIFO submission: CPU writes since the last one are invalidated first by the next draw (the
   rasterizer asks GatherGPUDirtyMemory), commands go to the host GPU, finished fences write their memory */
void edenvk_submit_begin(void) {
    if (!g) return;
    SwrTimedLock lock_{g->lk, "edenvk_submit_begin"};   // Eden isn't thread safe: the GPU thread, vi and nvdrv (map/unmap) all come here
    try {
    if (!g) return;
    swr_scan_now = true;
    g->gpu->InvalidateGPUCache();
    } catch (const std::exception& ex_) { swr_evk_exc(__func__, ex_.what()); } catch (...) { swr_evk_exc(__func__, "?"); }
}

void edenvk_submit_end(void) {
    if (!g) return;
    SwrTimedLock lock_{g->lk, "edenvk_submit_end"};   // Eden isn't thread safe: the GPU thread, vi and nvdrv (map/unmap) all come here
    try {
    if (!g) return;
    auto* r = g->gpu->Renderer().ReadRasterizer();
    // query and semaphore writes wait in Eden for the next fence (its puller would make one on a syncpoint or
    // semaphore method, which our front end handles): make it here and wait, so the memory is written before our
    // runtime increments the submit's syncpoint
    // (starfox) SWR_EVK_SUBMIT_STATS=1: time spent here (flush + the GPU wait) per 5 s, and submits counted
    static const bool st = getenv("SWR_EVK_SUBMIT_STATS") != nullptr;
    static u64 n_sub, t_flush, t_wait, t_last;
    const u64 a = st ? (u64)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
    r->SignalReference();
    r->FlushCommands();
    const u64 b = st ? (u64)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
    r->ReleaseFences(true);
    if (st) {
        const u64 c = (u64)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        n_sub++; t_flush += b - a; t_wait += c - b;
        if (!t_last) t_last = c;
        if (c - t_last > 5000000000ull) {
            std::fprintf(stderr, "edenvk submits: %llu in %.1f s, flush %.0f ms, GPU wait %.0f ms\n", (unsigned long long)n_sub, (c - t_last) / 1e9, t_flush / 1e6, t_wait / 1e6);
            n_sub = t_flush = t_wait = 0; t_last = c;
        }
    }
    } catch (const std::exception& ex_) { swr_evk_exc(__func__, ex_.what()); } catch (...) { swr_evk_exc(__func__, "?"); }
}

/* everything the GPU wrote back to guest memory before the CPU reads it (syncpoint waits, readbacks) */
void edenvk_sync(void) {
    if (!g) return;
    SwrTimedLock lock_{g->lk, "edenvk_sync"};   // Eden isn't thread safe: the GPU thread, vi and nvdrv (map/unmap) all come here
    try {
    if (!g) return;
    auto* r = g->gpu->Renderer().ReadRasterizer();
    r->FlushCommands();
    r->ReleaseFences(true);
    } catch (const std::exception& ex_) { swr_evk_exc(__func__, ex_.what()); } catch (...) { swr_evk_exc(__func__, "?"); }
}

void edenvk_present(u64 addr, u32 w, u32 h, u32 pitch, u32 layout, u32 bhl, u32 fmt, const int crop[4]) {
    if (!g) return;
    SwrTimedLock lock_{g->lk, "edenvk_present"};   // Eden isn't thread safe: the GPU thread, vi and nvdrv (map/unmap) all come here
    try {
    if (!g) return;
    (void)layout; (void)bhl;
    Tegra::FramebufferConfig f{};
    f.address = addr;
    f.offset = 0;
    f.width = w;
    f.height = h;
    f.stride = pitch >= w * 4 ? pitch / 4 : w;   // in pixels (nvnflinger's stride); we get bytes
    // Android formats 1..7 (vi); Switch 2's vi2 hands NVN format codes (152 = RGBA8): 4 bytes a pixel like our OpenGL path
    f.pixel_format = static_cast<Service::android::PixelFormat>(fmt >= 1 && fmt <= 7 ? fmt : 1);
    { static int n; if (n < 6) { n++; logf_(1, "vulkan: present %llx %ux%u pitch %u format %u layout %u\n", (unsigned long long)addr, w, h, pitch, fmt, layout); } }
    f.transform_flags = Service::android::BufferTransformFlags::Unset;
    if (crop && (crop[2] > crop[0]) && (crop[3] > crop[1])) f.crop_rect = Common::Rectangle<int>(crop[0], crop[1], crop[2], crop[3]);
    f.blending = Tegra::BlendMode::Opaque;
    {   // (starfox, debug) SWR_EVK_PRESENT_GVA=<hex GPU address> [SWR_EVK_PRESENT_WH=1600x900]: present that render target
        // instead (Star Fox: 81311d2000 = the 1600x900 sRGB frame before its DLSS pass, whose tensor ops Eden can't
        // translate, so the real window image comes out black). Must be an RGBA8-class image
        static u64 pg = ~0ull; static u32 pw = 1600, ph = 900;
        if (pg == ~0ull) { const char* e = getenv("SWR_EVK_PRESENT_GVA"); pg = e ? strtoull(e, nullptr, 16) : 0;
                           if (const char* wh = getenv("SWR_EVK_PRESENT_WH")) std::sscanf(wh, "%ux%u", &pw, &ph); }
        // SWR_EVK_PRESENT_CYCLE=<hex>:<w>x<h>,<hex>:<w>x<h>,0,... with SWR_EVK_PRESENT_CYCLE_EVERY=K: the presented target
        // steps through the list every K presents (0 = the game's own image), so with SWR_EVK_SHOT_EVERY=K the shots of
        // ONE run show each stage of the same moments (comparing stages across runs failed: timing shifts ~100 presents)
        {
            static std::vector<std::tuple<u64, u32, u32>> cyc; static int ci = -1, every = 0; static unsigned long long np;
            if (ci < 0) { ci = 0; const char* e = getenv("SWR_EVK_PRESENT_CYCLE"); const char* k = getenv("SWR_EVK_PRESENT_CYCLE_EVERY"); every = k ? atoi(k) : 15;
                while (e && *e) { char* q; const u64 a = strtoull(e, &q, 16); u32 cw = 1600, chh = 900; if (*q == ':') { std::sscanf(q + 1, "%ux%u", &cw, &chh); while (*q && *q != ',') ++q; }
                    cyc.emplace_back(a, cw, chh); e = q; if (*e == ',') ++e; else break; } }
            if (!cyc.empty() && every > 0) { ++np; const auto& t = cyc[(np / every) % cyc.size()]; pg = std::get<0>(t); pw = std::get<1>(t); ph = std::get<2>(t); }
        }
        if (pg) {
            if (const auto c = g->gmmu->GpuToCpuAddress(pg)) {
                f.address = *c; f.width = pw; f.height = ph; f.stride = pw; f.crop_rect = {};
                f.pixel_format = Service::android::PixelFormat::Rgba8888;
                static int n; if (n < 2) { n++; logf_(1, "vulkan: presenting %llx (cpu %llx) %ux%u instead\n", (unsigned long long)pg, (unsigned long long)*c, pw, ph); }
            }
        }
    }
    std::vector<Tegra::FramebufferConfig> layers{f};
    { // SWR_EVK_SHOT=N: what the renderer itself made at present N goes to evk_shot.ppm (the window may not show it under Xvfb)
        // (starfox) SWR_EVK_SHOT_EVERY=K: every K-th present instead, to evk_shot_<present>.ppm
        static int want = -2, every = 0, n;
        if (want == -2) { const char* e = getenv("SWR_EVK_SHOT"); want = e ? atoi(e) : -1;
                          const char* k = getenv("SWR_EVK_SHOT_EVERY"); every = k ? atoi(k) : 0; }
        ++n;
        {   // (starfox) SWR_EVK_WATCH=<hex gva>:<hex size>[,...]: every 30 presents, log one character per 64 KB page of that
            // guest memory (no GPU flush): '0' all zero, '.' entropy < 6.8 (plain BC data), '#' >= 6.8 (compressed-looking).
            // Do Star Fox's streamed textures finish decompressing late, or never?
            static std::vector<std::pair<u64, u64>> wl; static bool wp = false;
            if (!wp) { wp = true; if (const char* e = getenv("SWR_EVK_WATCH")) while (*e) {
                unsigned long long a = 0, s = 0; int used = 0;
                if (std::sscanf(e, "%llx:%llx%n", &a, &s, &used) < 2 || !used) break;
                wl.emplace_back(a, s); e += used; if (*e == ',') ++e; else break; } }
            {   // (starfox, debug) SWR_EVK_INVAL=<hex gva>:<hex size>: at every present, mark Eden's texture cache over that
                // range CPU-modified, so every texture there is re-read from guest memory before its next use. Stale cache
                // (missed CPU writes into Star Fox's 3 GB streaming pool 481c00000) vs memory rewritten under a live frame
                // Optional third field (decimal present): only once, at that present (bad-run test: does a stale texture heal?)
                static u64 ia = 0, is = 0; static int ipn = -1; static bool ip = false;
                if (!ip) { ip = true; if (const char* e = getenv("SWR_EVK_INVAL")) { unsigned long long a = 0, s = 0; int q = -1;
                    if (std::sscanf(e, "%llx:%llx:%d", &a, &s, &q) >= 2) { ia = a; is = s; ipn = q; } } }
                if (is && (ipn < 0 || ipn == n + 1)) if (const auto c = g->gmmu->GpuToCpuAddress(ia)) {
                    g->gpu->Renderer().ReadRasterizer()->InvalidateRegion(*c, is, VideoCommon::CacheType::TextureCache);
                    if (ipn >= 0) logf_(0, "edenvk: SWR_EVK_INVAL: texture cache over %llx+%llx invalidated at present %d\n", (unsigned long long)ia, (unsigned long long)is, ipn); }
            }
            if (!wl.empty() && n % 30 == 0) {
                static std::vector<u8> pg(65536);
                for (const auto& [a, s] : wl) {
                    std::string line;
                    for (u64 o = 0; o < s; o += 65536) {
                        g->gmmu->ReadBlockUnsafe(a + o, pg.data(), 65536);
                        u32 cnt[256] = {}; for (u8 b : pg) cnt[b]++;
                        double en = 0; for (u32 c : cnt) if (c) { const double p = c / 65536.0; en -= p * std::log2(p); }
                        line += cnt[0] == 65536 ? '0' : en >= 6.8 ? '#' : '.';
                    }
                    logf_(1, "watch %d %llx %s\n", n, (unsigned long long)a, line.c_str());
                }
            }
        }
        {   // (starfox) SWR_EVK_DUMP_IMAGE=<hex gva>:<w>x<h>:<present>[,...]: at that present, download the GPU image at that
            // address to guest memory, unswizzle it (4 bytes/pixel, block-linear, block height 2^4 GOBs) and write
            // dumpimg_<gva>_<present>.ppm (RGB from bytes 0-2) in the cwd. Full-resolution look at intermediate targets
            // ":h" after the present = RGBA16F (8 bytes/pixel, written as clamp(x)*255)
            static std::vector<std::tuple<u64, u32, u32, int, int>> dl; static bool parsed = false;
            if (!parsed) { parsed = true; if (const char* e = getenv("SWR_EVK_DUMP_IMAGE")) while (*e) {
                unsigned long long a = 0; unsigned w = 0, h = 0; int pn = 0, used = 0;
                if (std::sscanf(e, "%llx:%ux%u:%d%n", &a, &w, &h, &pn, &used) < 4 || !used) break;
                e += used; int half = 0; if (e[0] == ':' && (e[1] == 'h' || e[1] == 'u' || e[1] == 'b' || e[1] == 'c' || e[1] == 'r' || e[1] == 'm')) { half = e[1] == 'h' ? 1 : e[1] == 'u' ? 2 : e[1] == 'b' ? 3 : e[1] == 'r' ? 5 : e[1] == 'm' ? 6 : 4; e += 2; }
                dl.emplace_back(a, w, h, pn, half); if (*e == ',') ++e; else break; } }
            for (const auto& [a, w, h, pn, half] : dl) {
                if (pn != n + 1) continue;
                if (half == 3 || half == 4) {   // ":b": BC (16-byte 4x4 blocks), ":c": BC1/BC4 (8-byte blocks), w/h in pixels; unswizzle the block grid, write raw blocks
                    const u32 bw = (w + 3) / 4, bh = (h + 3) / 4;
                    const u32 bb = half == 4 ? 8 : 16;
                    const size_t bsz = Tegra::Texture::CalculateSize(true, bb, bw, bh, 1, 4, 0);
                    if (const auto c = g->gmmu->GpuToCpuAddress(a)) g->gpu->Renderer().ReadRasterizer()->FlushRegion(*c, bsz, VideoCommon::CacheType::All);
                    std::vector<u8> braw(bsz), blin(static_cast<size_t>(bw) * bh * bb);
                    g->gmmu->ReadBlockUnsafe(a, braw.data(), bsz);
                    Tegra::Texture::UnswizzleTexture(blin, braw, bb, bw, bh, 1, 4, 0);
                    char fb[96];
                    std::snprintf(fb, sizeof fb, "dumpbc_%llx_%d_lin.bin", (unsigned long long)a, pn);
                    if (std::FILE* f = std::fopen(fb, "wb")) { std::fwrite(blin.data(), 1, blin.size(), f); std::fclose(f); }
                    {   // raw: level 0 plus the same again (the rest of the mip chain fits in it)
                        std::vector<u8> chain(bsz * 2);
                        if (const auto c = g->gmmu->GpuToCpuAddress(a)) g->gpu->Renderer().ReadRasterizer()->FlushRegion(*c, chain.size(), VideoCommon::CacheType::All);
                        g->gmmu->ReadBlockUnsafe(a, chain.data(), chain.size());
                        std::snprintf(fb, sizeof fb, "dumpbc_%llx_%d_raw.bin", (unsigned long long)a, pn);
                        if (std::FILE* f = std::fopen(fb, "wb")) { std::fwrite(chain.data(), 1, chain.size(), f); std::fclose(f); }
                    }
                    continue;
                }
                const u32 bpp = half == 6 ? 1 : (half && half != 5) ? 8 : 4;   // :m = raw 1 byte/pixel (R8 masks)
                const size_t sz = Tegra::Texture::CalculateSize(true, bpp, w, h, 1, getenv("SWR_EVK_DUMP_BH") ? static_cast<u32>(atoi(getenv("SWR_EVK_DUMP_BH"))) : 4u, 0);
                if (const auto c = g->gmmu->GpuToCpuAddress(a)) g->gpu->Renderer().ReadRasterizer()->FlushRegion(*c, sz, VideoCommon::CacheType::All);
                std::vector<u8> raw(sz), lin(static_cast<size_t>(w) * h * bpp);
                g->gmmu->ReadBlockUnsafe(a, raw.data(), sz);
                static const u32 dbh = [] { const char* e = getenv("SWR_EVK_DUMP_BH"); return e ? static_cast<u32>(atoi(e)) : 4u; }();   // block height log2 (4K targets: 7?)
                Tegra::Texture::UnswizzleTexture(lin, raw, bpp, w, h, 1, dbh, 0);
                auto h2f = [](u16 v) -> float { const u32 s = (v >> 15) & 1, ex = (v >> 10) & 31, m = v & 1023;
                    float r = ex == 0 ? std::ldexp(static_cast<float>(m), -24) : ex == 31 ? 65504.0f : std::ldexp(static_cast<float>(m | 1024), static_cast<int>(ex) - 25);
                    return s ? -r : r; };
                if (half == 5 || half == 6) {   // ":r" (4 bytes/pixel) / ":m" (1 byte/pixel): the unswizzled bytes, dumpraw_<gva>_<present>.bin
                    char fr[96]; std::snprintf(fr, sizeof fr, "dumpraw_%llx_%d.bin", (unsigned long long)a, pn);
                    if (std::FILE* f = std::fopen(fr, "wb")) { std::fwrite(lin.data(), 1, lin.size(), f); std::fclose(f); }
                    continue;
                }
                char fn[96]; std::snprintf(fn, sizeof fn, "dumpimg_%llx_%d.ppm", (unsigned long long)a, pn);
                if (std::FILE* f = std::fopen(fn, "wb")) {
                    std::fprintf(f, "P6\n%u %u\n255\n", w, h);
                    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
                        if (!half) { std::fwrite(&lin[i * 4], 1, 3, f); continue; }
                        u8 px[3]; for (int k = 0; k < 3; ++k) { u16 v; std::memcpy(&v, &lin[i * 8 + k * 2], 2);
                            const float x = half == 2 ? v / 65535.0f : h2f(v); px[k] = static_cast<u8>(x <= 0 ? 0 : x >= 1 ? 255 : x * 255.0f + 0.5f); }
                        std::fwrite(px, 1, 3, f);
                    }
                    std::fclose(f);
                }
            }
        }
        {   // (starfox) SWR_PRESENT_LOG=1: "present N t=S" every 100 presents (lines up traces, shots and I/O stats)
            static const bool plog = getenv("SWR_PRESENT_LOG") != nullptr;
            static const auto t0 = std::chrono::steady_clock::now();
            if (plog && n % 100 == 0)
                std::fprintf(stderr, "present %d t=%.1f\n", n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        static int rfrom = -1, rto = 1 << 30;   // SWR_EVK_SHOT_RANGE=from-to: SHOT_EVERY only inside that present range
        if (rfrom < 0) { rfrom = 0; if (const char* r = getenv("SWR_EVK_SHOT_RANGE")) std::sscanf(r, "%d-%d", &rfrom, &rto); }
        const bool mark = swr_evk_shot_req != 0;
        if (mark) swr_trace_next = 1;   // F3 also traces the next frame (which textures the UI draws read)
        if (mark || (want >= 0 && n == want) || (every > 0 && n % every == 0 && n >= rfrom && n <= rto)) {
            swr_evk_shot_req = 0;
            static char name[64];
            if (mark) std::snprintf(name, sizeof name, "evk_mark_%05d.ppm", n);
            else if (every > 0) std::snprintf(name, sizeof name, "evk_shot_%05d.ppm", n); else std::snprintf(name, sizeof name, "evk_shot.ppm");
            static std::vector<u8> px;
            const auto lay = getenv("SWR_EVK_SHOT_FULL") ? Layout::DefaultFrameLayout(w, h) : g->window->GetFramebufferLayout();
            px.assign(static_cast<size_t>(lay.width) * lay.height * 4, 0);
            const u32 sw = lay.width, sh = lay.height;
            g->gpu->Renderer().RequestScreenshot(px.data(), [sw, sh, n](bool) {
                // (starfox) SWR_EVK_SHOT_MAG=1: log the shot's count of magenta garbage pixels (B > G+60, R > G+40, rows 11-89%:
                // the intermittent rainbow textures); =2: log only, the file only when the count is over 1500 (long batches on a small disk)
                static const int mag = [] { const char* e = getenv("SWR_EVK_SHOT_MAG"); return e ? atoi(e) : 0; }();
                if (mag) {
                    u32 cnt = 0;
                    for (u32 y = sh * 11 / 100; y < sh * 89 / 100; ++y) for (u32 x = 0; x < sw; ++x) {
                        const u8* p = &px[(static_cast<size_t>(y) * sw + x) * 4];   // BGRA
                        cnt += p[0] > p[1] + 60 && p[2] > p[1] + 40;
                    }
                    logf_(0, "edenvk: shot %d magenta %u (%ux%u)\n", n, cnt, sw, sh);
                    if (mag >= 2 && cnt <= 1500) return;
                }
                if (FILE* fo = fopen(name, "wb")) {
                    fprintf(fo, "P6\n%u %u\n255\n", sw, sh);
                    for (size_t i = 0; i < static_cast<size_t>(sw) * sh; ++i) { const u8 rgb[3]{px[i * 4 + 2], px[i * 4 + 1], px[i * 4]}; fwrite(rgb, 1, 3, fo); }   // BGRA
                    fclose(fo);
                }
                logf_(1, "vulkan: renderer screenshot saved (%s)\n", name);
            }, lay);
        }
    }
    {   // (starfox) DLSS stand-in copies per present, every 120 presents (the UI got drawn twice on frames without one)
        extern unsigned long long swr_dlss_count, swr_present_count; static unsigned long long np, last;
        ++swr_present_count;
        {   // SWR_EVK_TRACE: switch the trace on for the frame before each listed present
            static std::vector<unsigned long long> at; static int init;
            if (!init) { init = 1; if (const char* e = getenv("SWR_EVK_TRACE")) { const char* q = e; while (*q) { char* r; const unsigned long long v = strtoull(q, &r, 10); if (r == q) break; at.push_back(v); q = r; if (*q == ',') ++q; } } }
            if (swr_trace_on) { std::fprintf(stderr, "T === end of traced frame (present %llu: %llx %ux%u fmt %u)\n", swr_present_count, (unsigned long long)addr, w, h, fmt); swr_trace_on = 0; }
            for (const auto v : at) if (v == swr_present_count + 1) { swr_trace_on = 1; std::fprintf(stderr, "T === trace of the frame ending at present %llu\n", v); }
            if (swr_trace_next) { swr_trace_next = 0; swr_trace_on = 1; std::fprintf(stderr, "T === trace of the frame ending at present %llu (F3)\n", swr_present_count + 1); }
        }
        if (++np % 120 == 0 && getenv("SWR_EVK_DLSS_STATS")) { logf_(0, "edenvk: %llu DLSS stand-in copies in the last 120 presents\n", swr_dlss_count - last); last = swr_dlss_count; }
    }
    g->gpu->Renderer().Composite(layers);
    g->gpu->RendererFrameEndNotify();   // Composite already ticks the rasterizer's frame (caches, garbage collection)
    } catch (const std::exception& ex_) { swr_evk_exc(__func__, ex_.what()); } catch (...) { swr_evk_exc(__func__, "?"); }
}

/* Eden's shader environment: the Maxwell program sm86.c makes from an Ampere one (0 = read the guest code as is) */
int edenvk_shader_blob(u64 gpu_addr, int has_sph, const u8** data, size_t* size) {
    if (!g || !g->cur || !g->cur->ampere) { static int n; if (g && n < 10) { n++; logf_(1, "vulkan: program at %llx read as Maxwell (channel %u)\n", (unsigned long long)gpu_addr, g->cur_id); } return 0; }
    { auto it = g->moved.find(gpu_addr); if (it != g->moved.end()) gpu_addr = it->second; }
    const std::optional<DAddr> cpu = g->gmmu->GpuToCpuAddress(gpu_addr);
    if (!cpu) return 0;
    const u32 cap = 0x40000;
    std::vector<u8> code(cap);
    g->gmmu->ReadBlock(gpu_addr, code.data(), cap);
    u32 ol = 0, al = 0;
    unsigned char info[128]{};   // Sm86Info
    g_sm86_stage = 0;
    u8* low = sm86_lower(code.data(), cap, has_sph, &ol, &al, &info);
    if (!low) { logf_(0, "vulkan: Switch 2 program at %llx could not be lowered\n", (unsigned long long)gpu_addr); return 0; }
    const u64 h = fnv(code.data(), al ? al : cap);
    auto& b = g->blobs[*cpu];
    if (b.data.empty() || b.hash != h) {
        b.hash = h;
        b.data.assign(low, low + ol);
        b.has_sph = has_sph;
        { int tb; std::memcpy(&tb, info + 24, 4); b.tex_bank = tb; }   // Sm86Info.tex_bank
        b.nmap.assign(g_sm86_nmap ? g_sm86_nmap : nullptr, g_sm86_nmap ? g_sm86_nmap + g_sm86_nnmap : nullptr);
        b.rets.assign(g_sm86_rets, g_sm86_rets + (g_sm86_nrets < 64 ? g_sm86_nrets : 64));
        b.brxb.clear();
        for (u32 q = 0; q < g_sm86_nbrxb && q < 64; ++q) b.brxb.emplace_back(g_sm86_brxb_idx[q], g_sm86_brxb_base[q]);
        // sm86.c leaves 0 where an Ampere instruction needs nothing (our shader.c skips those): Eden wants a NOP there
        const size_t first = has_sph ? 10 : 0;
        u64* w = reinterpret_cast<u64*>(b.data.data());
        for (size_t i = first; i < b.data.size() / 8; ++i)
            if (((i - first) & 3) != 0 && w[i] == 0) w[i] = 0x50B0000000070F00ull;
    }
    free(low);
    { static int n; if (n < 40) { n++; logf_(1, "vulkan: Switch 2 %s program at %llx (cpu %llx): %u bytes, lowered %u\n", has_sph ? "graphics" : "compute",
        (unsigned long long)gpu_addr, (unsigned long long)*cpu, al, ol); } }
    if (getenv("SWR_EVK_DUMP")) { char fp[128]; snprintf(fp, sizeof fp, "evkdump/%llx_%s.bin", (unsigned long long)*cpu, has_sph ? "gfx" : "cs");
        if (FILE* f = fopen(fp, "wb")) { fwrite(b.data.data(), 1, b.data.size(), f); fclose(f); }
        // (starfox) the Ampere original too (program start, sm86 length): nvdisasm -b SM86 reads it
        snprintf(fp, sizeof fp, "evkdump/%llx_%s.sm86", (unsigned long long)gpu_addr, has_sph ? "gfx" : "cs");
        if (FILE* f = fopen(fp, "wb")) { fwrite(code.data(), 1, al ? al : cap, f); fclose(f); }
        logf_(1, "vulkan: blob %s\n", fp); }
    g->by_data[b.data.data()] = &b;
    *data = b.data.data();
    *size = b.data.size();
    return 1;
}

/* sm86.c's indirect branches for Eden's CFG. brx_word: the BRX's word in the blob. keys = what the register holds
   (Ampere byte offsets), targets = byte offsets in the blob */
int edenvk_brx(const u8* blob, u32 brx_word, int is_ret, u32 (*rd)(void*, u32, u32), void* ctx, u32* keys, u32* targets, int max) {
    if (!g) return -1;
    std::scoped_lock l_{g->lk};   // (starfox) pipeline-cache workers translate loaded programs on other threads
    auto it = g->by_data.find(blob);
    if (it == g->by_data.end()) return -1;
    const Glue::Blob& b = *it->second;
    const u32 hdr = b.has_sph ? 0 : 10;   // shader.c counts the 10 header words; compute blobs have none
    const u32 nwords = static_cast<u32>(b.data.size() / 8) + hdr;
    auto to_blob = [&](u32 t, u32* out) { if (t < 11 || t >= nwords) return false; *out = (t - hdr) * 8; return true; };
    int n = 0;
    if (is_ret) {
        for (u32 ai : b.rets) {
            if (ai >= b.nmap.size() || n >= max) continue;
            if (to_blob(b.nmap[ai], &targets[n])) { keys[n] = ai * 16; ++n; }
        }
        return n;
    }
    const u64* w = reinterpret_cast<const u64*>(b.data.data());
    const u32 i = brx_word + hdr;   // shader.c index
    const u32 ra = static_cast<u32>((w[brx_word] >> 8) & 0xFF);
    u32 base = 0;
    for (auto& [idx, bs] : b.brxb) if (idx == i) { base = bs; break; }
    for (u32 k = 1; k <= 64 && k < i; ++k) {   // the table load, as shader.c looks for it
        const u32 j = i - k;
        if (j < 11 || ((j - 10) & 3) == 0) continue;
        const u64 x = w[j - hdr];
        const bool ldc = (x >> 51) == 0x1DF2;   // LDC: 1110 1111 1001 0
        if (!ldc) { if (((x >> 0) & 0xFF) == ra) return -1; continue; }
        if ((x & 0xFF) != ra) continue;
        const u32 cidx = static_cast<u32>((x >> 36) & 31);
        const s32 coff = static_cast<s32>(static_cast<s16>((x >> 20) & 0xFFFF));
        for (u32 e = 0; e < 64 && n < max; ++e) {
            const u32 v = rd(ctx, cidx, static_cast<u32>(coff + static_cast<s32>(e) * 4));
            const u32 a = v + base;
            if ((a & 15) || a / 16 >= b.nmap.size() || (e && !v)) break;
            if (!to_blob(b.nmap[a / 16], &targets[n])) break;
            keys[n] = v;
            ++n;
        }
        return n ? n : -1;
    }
    return -1;
}

int edenvk_blob_texbank(const u8* blob) {
    if (!g) return -1;
    std::scoped_lock l_{g->lk};
    auto it = g->by_data.find(blob);
    return it == g->by_data.end() ? -1 : it->second->tex_bank;
}

u64 edenvk_stage_base(int stage, u64 base_addr) {
    if (!g || !g->cur || !g->cur->ampere || stage < 0 || stage >= 6) return base_addr;
    return g->cur->stage_hi[stage];
}

} // extern "C"

// (starfox) Eden's pipeline disk cache: a lowered Switch 2 program needs its sm86.c data (Ampere -> blob word map, RET
// points, BRX bases, texture bank) to be translated again from the file, so it is saved with the shader environment
// (shader_environment.cpp, "SWR2") and a loaded one is registered here like a live blob
namespace VideoCommon {   // (declared in video_core/shader_environment.cpp)
bool SwrBlobExport(const u8* blob, std::vector<u32>& meta) {
    if (!g) return false;
    std::scoped_lock l_{g->lk};   // Eden's serialization thread
    auto it = g->by_data.find(blob);
    if (it == g->by_data.end()) return false;
    const Glue::Blob& b = *it->second;
    meta.clear();
    meta.push_back(static_cast<u32>(b.has_sph)); meta.push_back(static_cast<u32>(b.tex_bank));
    meta.push_back(static_cast<u32>(b.nmap.size())); meta.insert(meta.end(), b.nmap.begin(), b.nmap.end());
    meta.push_back(static_cast<u32>(b.rets.size())); meta.insert(meta.end(), b.rets.begin(), b.rets.end());
    meta.push_back(static_cast<u32>(b.brxb.size())); for (auto& [i, bs] : b.brxb) { meta.push_back(i); meta.push_back(bs); }
    return true;
}
const u8* SwrBlobImport(const u8* data, size_t size, const std::vector<u32>& meta) {
    if (!g || meta.size() < 5) return nullptr;
    static std::mutex m; std::scoped_lock l{m};   // the loader's worker threads come here
    static std::list<Glue::Blob> loaded;
    Glue::Blob& b = loaded.emplace_back();
    b.hash = 0; b.data.assign(data, data + size);
    size_t k = 0;
    b.has_sph = static_cast<int>(meta[k++]); b.tex_bank = static_cast<int>(meta[k++]);
    const u32 nn = meta[k++]; if (k + nn > meta.size()) return nullptr; b.nmap.assign(meta.begin() + k, meta.begin() + k + nn); k += nn;
    if (k >= meta.size()) return nullptr;
    const u32 nr = meta[k++]; if (k + nr > meta.size()) return nullptr; b.rets.assign(meta.begin() + k, meta.begin() + k + nr); k += nr;
    if (k >= meta.size()) return nullptr;
    const u32 nb = meta[k++]; if (k + 2 * nb > meta.size()) return nullptr;
    for (u32 q = 0; q < nb; ++q) b.brxb.emplace_back(meta[k + 2 * q], meta[k + 2 * q + 1]);
    std::scoped_lock gl{g->lk};
    g->by_data[b.data.data()] = &b;
    return b.data.data();
}
} // namespace VideoCommon

