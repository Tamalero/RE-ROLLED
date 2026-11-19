#include <mutex>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <limits>

#include "common/assert.h"
#include "video_core/texture_cache/image_view_info.h"
#include "video_core/texture_cache/texture_cache_base.h"
#include "video_core/texture_cache/types.h"
#include "video_core/texture_cache/util.h"
#include "video_core/textures/texture.h"

namespace VideoCommon {

namespace {

using Tegra::Texture::TextureType;

constexpr u8 RENDER_TARGET_SWIZZLE = (std::numeric_limits<u8>::max)();

[[nodiscard]] u8 CastSwizzle(SwizzleSource source) {
    const u8 casted = static_cast<u8>(source);
    ASSERT(static_cast<SwizzleSource>(casted) == source);
    return casted;
}

} // Anonymous namespace

ImageViewInfo::ImageViewInfo(const TICEntry& config, s32 base_layer) noexcept
    : format{PixelFormatFromTIC(config)},
      x_source{CastSwizzle(config.x_source)},
      y_source{CastSwizzle(config.y_source)},
      z_source{CastSwizzle(config.z_source)},
      w_source{CastSwizzle(config.w_source)} {
    range.base = SubresourceBase{
        .level = static_cast<s32>(config.res_min_mip_level),
        .layer = base_layer,
    };
    range.extent.levels = config.res_max_mip_level - config.res_min_mip_level + 1;
    {   // (starfox) SWR_EVK_TIC_LOG=1: the mip fields of the first 80 views (blocky textures: views starting at a coarse mip?)
        static const bool log = std::getenv("SWR_EVK_TIC_LOG") != nullptr; static int said = 0;
        if (log && said < 80) {
            ++said;
            std::fprintf(stderr, "edenvk: tic %ux%u type %u maxmip %u resmin %u resmax %u minlodclamp %u miplodbias %u fmt %u | %016llx %016llx %016llx %016llx\n",
                         config.Width(), config.Height(), static_cast<u32>(config.texture_type.Value()), config.max_mip_level.Value(), config.res_min_mip_level.Value(),
                         config.res_max_mip_level.Value(), config.min_lod_clamp.Value(), config.mip_lod_bias.Value(), static_cast<u32>(PixelFormatFromTIC(config)),
                         (unsigned long long)config.raw[0], (unsigned long long)config.raw[1], (unsigned long long)config.raw[2], (unsigned long long)config.raw[3]);
        }
    }
    // SwitchRecomp: Switch 2's TICs leave the view's max level at 0 with a full mip chain (max_mip_level); the
    // runtime's OpenGL path always samples every level, and with one level here minified textures aliased badly
    // (starfox) SWR_EVK_TIC_NO_MIPFIX=1: keep the TIC's own level range (res_max 0 = level 0 only). the tester 11-19: forcing LOD 0
    // fixes Star Fox's corrupted "Skip (hold)" prompt, i.e. levels past 0 of some textures hold garbage the game never samples
    static const bool no_mipfix = std::getenv("SWR_EVK_TIC_NO_MIPFIX") != nullptr;
    if (!no_mipfix && config.res_max_mip_level == 0 && config.max_mip_level > config.res_min_mip_level) {
        range.extent.levels = config.max_mip_level - config.res_min_mip_level + 1;
    }
    {   // (starfox) SWR_EVK_TIC_LOG3=1: layout fields of every distinct big texture (>= 1024 wide or high): the Lylat
        // planet shows a static pixel-scale checker pattern = data read with the wrong block-linear layout?
        static const bool log3 = std::getenv("SWR_EVK_TIC_LOG3") != nullptr;
        if (log3 && (config.Width() >= 1024 || config.Height() >= 1024)) {
            static std::mutex m; static std::vector<u64> seen;
            std::scoped_lock l{m};
            const u64 a = config.Address();
            if (std::find(seen.begin(), seen.end(), a) == seen.end() && seen.size() < 400) {
                seen.push_back(a);
                std::fprintf(stderr, "edenvk: tic3 %llx %ux%ux%u type %u fmt %u hv %u bw %u bh %u bd %u tws %u maxmip %u resmin %u\n",
                             (unsigned long long)a, config.Width(), config.Height(), config.Depth(), static_cast<u32>(config.texture_type.Value()),
                             static_cast<u32>(PixelFormatFromTIC(config)), static_cast<u32>(config.header_version.Value()), config.block_width.Value(),
                             config.block_height.Value(), config.block_depth.Value(), config.tile_width_spacing.Value(), config.max_mip_level.Value(),
                             config.res_min_mip_level.Value());
            }
        }
    }
    {   // (starfox) the TIC's min_lod_clamp (4.8 fixed point): the hardware never samples a level finer than it. Streaming
        // engines raise it while the fine mips aren't loaded yet; Eden ignored it, so LOD-0 fetches read the empty top mip
        // (zeros: black lighting with the right handle, blocky/wrong elsewhere). SWR_EVK_TIC_CLAMP=1: the view starts at
        // ceil(clamp). SWR_EVK_TIC_LOG2=1: log distinct clamps in use
        static const bool clamp = std::getenv("SWR_EVK_TIC_CLAMP") != nullptr;
        static const bool log2 = std::getenv("SWR_EVK_TIC_LOG2") != nullptr;
        const u32 cl = config.min_lod_clamp.Value();
        if (log2 && cl) {
            static int said = 0;
            if (said < 120) { ++said; std::fprintf(stderr, "edenvk: tic clamp %ux%u fmt %u resmin %u levels %d minlodclamp %u (%.2f)\n", config.Width(), config.Height(),
                                                   static_cast<u32>(PixelFormatFromTIC(config)), config.res_min_mip_level.Value(), range.extent.levels, cl, cl / 256.0); }
        }
        const s32 want = static_cast<s32>((cl + 255) >> 8);
        if (clamp && want > range.base.level) {
            const s32 add = want - range.base.level;
            if (add < range.extent.levels) { range.base.level += add; range.extent.levels -= add; }
            else { range.base.level += range.extent.levels - 1; range.extent.levels = 1; }
        }
    }
    TextureType tex_type = config.texture_type;
    if (config.Depth() > 1 || base_layer != 0) {
        switch (tex_type) {
        case TextureType::Texture1D:
            tex_type = TextureType::Texture1DArray;
            break;
        case TextureType::Texture2D:
            tex_type = TextureType::Texture2DArray;
            break;
        case TextureType::TextureCubemap:
            tex_type = TextureType::TextureCubeArray;
            break;
        default:
            break;
        }
    }
    switch (tex_type) {
    case TextureType::Texture1D:
        ASSERT(config.Height() == 1);
        ASSERT(config.Depth() == 1);
        type = ImageViewType::e1D;
        break;
    case TextureType::Texture1DArray:
        ASSERT(config.Height() == 1);
        type = ImageViewType::e1DArray;
        range.extent.layers = config.Depth();
        break;
    case TextureType::Texture2D:
    case TextureType::Texture2DNoMipmap:
        ASSERT(config.Depth() == 1);
        type = config.normalized_coords ? ImageViewType::e2D : ImageViewType::Rect;
        break;
    case TextureType::Texture2DArray:
        type = ImageViewType::e2DArray;
        range.extent.layers = config.Depth();
        break;
    case TextureType::TextureCubemap:
        ASSERT(config.Depth() == 1);
        type = ImageViewType::Cube;
        range.extent.layers = 6;
        break;
    case TextureType::TextureCubeArray:
        type = ImageViewType::CubeArray;
        range.extent.layers = config.Depth() * 6;
        break;
    case TextureType::Texture3D:
        type = ImageViewType::e3D;
        break;
    case TextureType::Texture1DBuffer:
        type = ImageViewType::Buffer;
        break;
    default:
        ASSERT_MSG(false, "Invalid texture_type={}", static_cast<int>(tex_type));
        break;
    }
}

ImageViewInfo::ImageViewInfo(ImageViewType type_, PixelFormat format_,
                             SubresourceRange range_) noexcept
    : type{type_}, format{format_}, range{range_}, x_source{RENDER_TARGET_SWIZZLE},
      y_source{RENDER_TARGET_SWIZZLE}, z_source{RENDER_TARGET_SWIZZLE},
      w_source{RENDER_TARGET_SWIZZLE} {}

bool ImageViewInfo::IsRenderTarget() const noexcept {
    return x_source == RENDER_TARGET_SWIZZLE && y_source == RENDER_TARGET_SWIZZLE &&
           z_source == RENDER_TARGET_SWIZZLE && w_source == RENDER_TARGET_SWIZZLE;
}

} // namespace VideoCommon
