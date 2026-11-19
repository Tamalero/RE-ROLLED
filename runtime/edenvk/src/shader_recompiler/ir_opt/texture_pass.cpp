#include <vector>
#include <string>
#include <functional>
#include <cstdio>
#include <cstdlib>
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <optional>
#include "common/container/unordered_map.h"
#include <tuple>
#include <limits>
#include <boost/container/small_vector.hpp>

#include "common/settings.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/breadth_first_search.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::Optimization {
namespace {
struct TextureInst {
    ConstBufferAddr cbuf;
    IR::Inst* inst;
    IR::Block* block;
};

using TextureInstVector = boost::container::small_vector<TextureInst, 24>;

const IR::Block* ConditionalHeader(const IR::Block* body) {
    const auto predecessors{body->ImmPredecessors()};
    const auto successors{body->ImmSuccessors()};
    if (predecessors.size() != 1 || successors.size() != 1) return nullptr;
    const IR::Block* const header{predecessors[0]};
    const auto targets{header->ImmSuccessors()};
    if (targets.size() != 2 || targets[0] != body || targets[1] != successors[0] ||
        targets[1]->ImmPredecessors().size() != 2 || header->empty() ||
        header->back().GetOpcode() != IR::Opcode::ConditionRef) {
        return nullptr;
    }
    return header;
}

std::pair<IR::Value, bool> Condition(IR::Value value) {
    bool negated{};
    while (const IR::Inst* inst = value.TryInstRecursive()) {
        if (inst->GetOpcode() == IR::Opcode::LogicalNot) negated = !negated;
        else if (inst->GetOpcode() != IR::Opcode::ConditionRef) break;
        value = inst->Arg(0);
    }
    return {value.Resolve(), negated};
}

IR::Value ResolveConditionalPhi(IR::Value value, const IR::Block* block) {
    if (!value.Resolve().IsPhi() || !(block = ConditionalHeader(block))) return value;
    const auto [condition, negated]{Condition(block->back().Arg(0))};
    boost::container::small_vector<const IR::Block*, 16> visited;
    while (value.Resolve().IsPhi() && std::ranges::find(visited, block) == visited.end()) {
        visited.push_back(block);
        const IR::Inst* const phi{value.InstRecursive()};
        const auto predecessors{block->ImmPredecessors()};
        if (predecessors.size() == 1) {
            block = predecessors[0];
            continue;
        }
        if (predecessors.size() != 2 || phi->NumArgs() != 2) break;
        const IR::Block* body{predecessors[0]};
        const IR::Block* header{ConditionalHeader(body)};
        if (header != predecessors[1]) {
            body = predecessors[1];
            header = ConditionalHeader(body);
            if (header != predecessors[0]) break;
        }
        const auto [other_condition, other_negated]{Condition(header->back().Arg(0))};
        if (condition == other_condition && (phi->PhiBlock(0) == header || phi->PhiBlock(0) == body)) {
            const IR::Block* const incoming{negated == other_negated ? body : header};
            value = phi->Arg(phi->PhiBlock(0) == incoming ? 0 : 1);
        }
        block = header;
    }
    return value;
}

constexpr u32 DESCRIPTOR_SIZE = 8;
constexpr u32 DESCRIPTOR_SIZE_SHIFT = u32(std::countr_zero(DESCRIPTOR_SIZE));
constexpr u32 DESCRIPTOR_MAX_COUNT = 1024;

u32 DynamicDescriptorSizeShift(const IR::U32& dynamic_offset) {
    const IR::Inst* const inst = dynamic_offset.InstRecursive();
    if (!inst || inst->GetOpcode() != IR::Opcode::ShiftLeftLogical32)
        return DESCRIPTOR_SIZE_SHIFT;
    const IR::Value shift = inst->Arg(1);
    if (!shift.IsImmediate())
        return DESCRIPTOR_SIZE_SHIFT;
    const u32 size_shift = shift.U32();
    return size_shift >= DESCRIPTOR_SIZE_SHIFT && size_shift < 31 ? size_shift : DESCRIPTOR_SIZE_SHIFT;
}

u32 DynamicDescriptorCount(u32 base_offset, u32 size_shift, u32 max_descriptors) {
    auto const descriptor_limit = (std::max)(1U, max_descriptors);
    auto const max_cbuf_bytes = 16 * descriptor_limit;
    if (size_shift >= 31 || base_offset >= max_cbuf_bytes)
        return 1;
    auto const stride = 1U << size_shift;
    auto const available = max_cbuf_bytes - base_offset;
    if (available < DESCRIPTOR_SIZE)
        return 1;
    auto const available_count = 1U + (available - DESCRIPTOR_SIZE) / stride;
    return std::min(descriptor_limit, available_count);
}

u32 SaturatingSub(u32 lhs, u32 rhs) {
    return lhs > rhs ? lhs - rhs : 0;
}

template <typename T>
[[nodiscard]] u32 StaticDescriptorCount(T const& descriptors) noexcept {
    return std::accumulate(descriptors.cbegin(), descriptors.cend(), 0U, [](auto const& acc, auto const& e) {
        return acc + (e.count <= 1 ? e.count : 0);
    });
}

u32 DynamicSampledTextureCap(const Info& info, const HostTranslateInfo& host_info, u32 dynamic_arrays) {
    auto const sampled_limit = (std::max)(1U, std::min(host_info.max_per_stage_descriptor_sampled_images,
                                                       host_info.max_descriptor_set_sampled_images));
    auto const resource_limit = (std::max)(1U, host_info.max_per_stage_resources);
    if (dynamic_arrays > 0) {
        auto const sampled_static_count = StaticDescriptorCount(info.texture_buffer_descriptors) + StaticDescriptorCount(info.texture_descriptors);
        auto const resource_static_count =
            NumDescriptors(info.constant_buffer_descriptors)
            + NumDescriptors(info.storage_buffers_descriptors)
            + sampled_static_count + NumDescriptors(info.image_buffer_descriptors)
            + NumDescriptors(info.image_descriptors);
        auto const sampled_budget = SaturatingSub(sampled_limit, sampled_static_count);
        auto const resource_budget = SaturatingSub(resource_limit, resource_static_count);
        auto const sampled_cap = sampled_budget / dynamic_arrays;
        auto const resource_cap = resource_budget / dynamic_arrays;
        return (std::max)(1U, (std::min)(sampled_cap, resource_cap));
    }
    return (std::min)({DESCRIPTOR_MAX_COUNT, sampled_limit, resource_limit});
}

IR::Opcode IndexedInstruction(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::BindlessImageSampleImplicitLod:
    case IR::Opcode::BoundImageSampleImplicitLod:
        return IR::Opcode::ImageSampleImplicitLod;
    case IR::Opcode::BoundImageSampleExplicitLod:
    case IR::Opcode::BindlessImageSampleExplicitLod:
        return IR::Opcode::ImageSampleExplicitLod;
    case IR::Opcode::BoundImageSampleDrefImplicitLod:
    case IR::Opcode::BindlessImageSampleDrefImplicitLod:
        return IR::Opcode::ImageSampleDrefImplicitLod;
    case IR::Opcode::BoundImageSampleDrefExplicitLod:
    case IR::Opcode::BindlessImageSampleDrefExplicitLod:
        return IR::Opcode::ImageSampleDrefExplicitLod;
    case IR::Opcode::BindlessImageGather:
    case IR::Opcode::BoundImageGather:
        return IR::Opcode::ImageGather;
    case IR::Opcode::BindlessImageGatherDref:
    case IR::Opcode::BoundImageGatherDref:
        return IR::Opcode::ImageGatherDref;
    case IR::Opcode::BindlessImageFetch:
    case IR::Opcode::BoundImageFetch:
        return IR::Opcode::ImageFetch;
    case IR::Opcode::BoundImageQueryDimensions:
    case IR::Opcode::BindlessImageQueryDimensions:
        return IR::Opcode::ImageQueryDimensions;
    case IR::Opcode::BoundImageQueryLod:
    case IR::Opcode::BindlessImageQueryLod:
        return IR::Opcode::ImageQueryLod;
    case IR::Opcode::BoundImageGradient:
    case IR::Opcode::BindlessImageGradient:
        return IR::Opcode::ImageGradient;
    case IR::Opcode::BoundImageRead:
    case IR::Opcode::BindlessImageRead:
        return IR::Opcode::ImageRead;
    case IR::Opcode::BoundImageWrite:
    case IR::Opcode::BindlessImageWrite:
        return IR::Opcode::ImageWrite;
    case IR::Opcode::BoundImageAtomicIAdd32:
    case IR::Opcode::BindlessImageAtomicIAdd32:
        return IR::Opcode::ImageAtomicIAdd32;
    case IR::Opcode::BoundImageAtomicSMin32:
    case IR::Opcode::BindlessImageAtomicSMin32:
        return IR::Opcode::ImageAtomicSMin32;
    case IR::Opcode::BoundImageAtomicUMin32:
    case IR::Opcode::BindlessImageAtomicUMin32:
        return IR::Opcode::ImageAtomicUMin32;
    case IR::Opcode::BoundImageAtomicSMax32:
    case IR::Opcode::BindlessImageAtomicSMax32:
        return IR::Opcode::ImageAtomicSMax32;
    case IR::Opcode::BoundImageAtomicUMax32:
    case IR::Opcode::BindlessImageAtomicUMax32:
        return IR::Opcode::ImageAtomicUMax32;
    case IR::Opcode::BoundImageAtomicInc32:
    case IR::Opcode::BindlessImageAtomicInc32:
        return IR::Opcode::ImageAtomicInc32;
    case IR::Opcode::BoundImageAtomicDec32:
    case IR::Opcode::BindlessImageAtomicDec32:
        return IR::Opcode::ImageAtomicDec32;
    case IR::Opcode::BoundImageAtomicAnd32:
    case IR::Opcode::BindlessImageAtomicAnd32:
        return IR::Opcode::ImageAtomicAnd32;
    case IR::Opcode::BoundImageAtomicOr32:
    case IR::Opcode::BindlessImageAtomicOr32:
        return IR::Opcode::ImageAtomicOr32;
    case IR::Opcode::BoundImageAtomicXor32:
    case IR::Opcode::BindlessImageAtomicXor32:
        return IR::Opcode::ImageAtomicXor32;
    case IR::Opcode::BoundImageAtomicExchange32:
    case IR::Opcode::BindlessImageAtomicExchange32:
        return IR::Opcode::ImageAtomicExchange32;
    default:
        return IR::Opcode::Void;
    }
}

bool IsStorageImageOpcode(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::ImageRead:
    case IR::Opcode::ImageAtomicIAdd32:
    case IR::Opcode::ImageAtomicSMin32:
    case IR::Opcode::ImageAtomicUMin32:
    case IR::Opcode::ImageAtomicSMax32:
    case IR::Opcode::ImageAtomicUMax32:
    case IR::Opcode::ImageAtomicInc32:
    case IR::Opcode::ImageAtomicDec32:
    case IR::Opcode::ImageAtomicAnd32:
    case IR::Opcode::ImageAtomicOr32:
    case IR::Opcode::ImageAtomicXor32:
    case IR::Opcode::ImageAtomicExchange32:
    case IR::Opcode::ImageWrite:
        return true;
    default:
        return false;
    }
}

u32 DynamicSampledTextureArrayCount(const TextureInstVector& to_replace) {
    u32 count{};
    for (const TextureInst& inst : to_replace) {
        const auto flags{inst.inst->Flags<IR::TextureInstInfo>()};
        if (inst.cbuf.count > 1 && !IsStorageImageOpcode(IndexedInstruction(*inst.inst)) &&
            flags.type != TextureType::Buffer) {
            ++count;
        }
    }
    return count;
}

bool IsBindless(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::BindlessImageSampleImplicitLod:
    case IR::Opcode::BindlessImageSampleExplicitLod:
    case IR::Opcode::BindlessImageSampleDrefImplicitLod:
    case IR::Opcode::BindlessImageSampleDrefExplicitLod:
    case IR::Opcode::BindlessImageGather:
    case IR::Opcode::BindlessImageGatherDref:
    case IR::Opcode::BindlessImageFetch:
    case IR::Opcode::BindlessImageQueryDimensions:
    case IR::Opcode::BindlessImageQueryLod:
    case IR::Opcode::BindlessImageGradient:
    case IR::Opcode::BindlessImageRead:
    case IR::Opcode::BindlessImageWrite:
    case IR::Opcode::BindlessImageAtomicIAdd32:
    case IR::Opcode::BindlessImageAtomicSMin32:
    case IR::Opcode::BindlessImageAtomicUMin32:
    case IR::Opcode::BindlessImageAtomicSMax32:
    case IR::Opcode::BindlessImageAtomicUMax32:
    case IR::Opcode::BindlessImageAtomicInc32:
    case IR::Opcode::BindlessImageAtomicDec32:
    case IR::Opcode::BindlessImageAtomicAnd32:
    case IR::Opcode::BindlessImageAtomicOr32:
    case IR::Opcode::BindlessImageAtomicXor32:
    case IR::Opcode::BindlessImageAtomicExchange32:
        return true;
    case IR::Opcode::BoundImageSampleImplicitLod:
    case IR::Opcode::BoundImageSampleExplicitLod:
    case IR::Opcode::BoundImageSampleDrefImplicitLod:
    case IR::Opcode::BoundImageSampleDrefExplicitLod:
    case IR::Opcode::BoundImageGather:
    case IR::Opcode::BoundImageGatherDref:
    case IR::Opcode::BoundImageFetch:
    case IR::Opcode::BoundImageQueryDimensions:
    case IR::Opcode::BoundImageQueryLod:
    case IR::Opcode::BoundImageGradient:
    case IR::Opcode::BoundImageRead:
    case IR::Opcode::BoundImageWrite:
    case IR::Opcode::BoundImageAtomicIAdd32:
    case IR::Opcode::BoundImageAtomicSMin32:
    case IR::Opcode::BoundImageAtomicUMin32:
    case IR::Opcode::BoundImageAtomicSMax32:
    case IR::Opcode::BoundImageAtomicUMax32:
    case IR::Opcode::BoundImageAtomicInc32:
    case IR::Opcode::BoundImageAtomicDec32:
    case IR::Opcode::BoundImageAtomicAnd32:
    case IR::Opcode::BoundImageAtomicOr32:
    case IR::Opcode::BoundImageAtomicXor32:
    case IR::Opcode::BoundImageAtomicExchange32:
        return false;
    default:
        throw InvalidArgument("Invalid opcode {}", inst.GetOpcode());
    }
}

bool IsTextureInstruction(const IR::Inst& inst) {
    return IndexedInstruction(inst) != IR::Opcode::Void;
}
// Per-pass caches

static inline u32 ReadCbufCached(Environment& env, u32 index, u32 offset) {
    const CbufWordKey k{index, offset};
    if (auto it = env.cbuf_word_cache.find(k); it != env.cbuf_word_cache.end())
        return it->second;
    const u32 v = env.ReadCbufValue(index, offset);
    env.cbuf_word_cache.emplace(k, v);
    return v;
}

static inline u32 GetTextureHandleCached(Environment& env, const ConstBufferAddr& cbuf) {
    // Must all be uniquely different variables
    // If has secondary, then it will be cbuf.secondary_{index|offset}, else its 0.
    // So we can just hand it out the raw variable without using sec_idx or sec_off
    // because comparing 0 against 0 will yield true.
    const HandleKey hk{cbuf.index, cbuf.offset, cbuf.shift_left, cbuf.secondary_index, cbuf.secondary_offset, cbuf.secondary_shift_left, cbuf.count, cbuf.has_secondary};
    if (auto it = env.handle_cache.find(hk); it != env.handle_cache.end())
        return it->second;
    const u32 sec_idx = cbuf.has_secondary ? cbuf.secondary_index  : cbuf.index;
    const u32 sec_off = cbuf.has_secondary ? cbuf.secondary_offset : cbuf.offset;
    const u32 lhs = ReadCbufCached(env, cbuf.index, cbuf.offset) << cbuf.shift_left;
    const u32 rhs = ReadCbufCached(env, sec_idx, sec_off) << cbuf.secondary_shift_left;
    const u32 handle = lhs | rhs;
    env.handle_cache.emplace(hk, handle);
    return handle;
}

// Cached variants of existing helpers
static inline TextureType ReadTextureTypeCached(Environment& env, const ConstBufferAddr& cbuf) {
    return env.ReadTextureType(GetTextureHandleCached(env, cbuf));
}
static inline TexturePixelFormat ReadTexturePixelFormatCached(Environment& env,
                                                                const ConstBufferAddr& cbuf) {
    return env.ReadTexturePixelFormat(GetTextureHandleCached(env, cbuf));
}
static inline bool IsTexturePixelFormatIntegerCached(Environment& env,
                                                        const ConstBufferAddr& cbuf) {
    return env.IsTexturePixelFormatInteger(GetTextureHandleCached(env, cbuf));
}


std::optional<ConstBufferAddr> Track(const IR::Value& value, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block);
static inline std::optional<ConstBufferAddr> TrackCached(const IR::Value& v, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block) {
    if (const IR::Inst* key = v.TryInstRecursive()) {
        if (auto it = env.track_cache.find(key); it != env.track_cache.end()) return it->second;
        auto found = Track(v, env, host_info, block);
        if (found) env.track_cache.emplace(key, *found);
        return found;
    }
    return Track(v, env, host_info, block);
}

std::optional<ConstBufferAddr> TryGetConstBuffer(const IR::Inst* inst, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block);

std::optional<ConstBufferAddr> Track(const IR::Value& value, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block) {
    return IR::BreadthFirstSearch(value, [&env, &host_info, block](const IR::Inst* inst) {
        return TryGetConstBuffer(inst, env, host_info, block);
    }, [&](IR::Value operand) { return ResolveConditionalPhi(operand, block); });
}

std::optional<u32> TryGetConstant(IR::Value& value, Environment& env) {
    const IR::Inst* inst = value.InstRecursive();
    if (inst->GetOpcode() != IR::Opcode::GetCbufU32) {
        return std::nullopt;
    }
    const IR::Value index{inst->Arg(0)};
    const IR::Value offset{inst->Arg(1)};
    if (!index.IsImmediate()) {
        return std::nullopt;
    }
    if (!offset.IsImmediate()) {
        return std::nullopt;
    }
    const auto index_number = index.U32();
    if (index_number != 1) {
        return std::nullopt;
    }
    const auto offset_number = offset.U32();
    return ReadCbufCached(env, index_number, offset_number);
}

std::optional<ConstBufferAddr> TryGetConstBuffer(const IR::Inst* inst, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block) {
    switch (inst->GetOpcode()) {
    default:
        return std::nullopt;
    case IR::Opcode::BitwiseOr32: {
        std::optional lhs{TrackCached(inst->Arg(0), env, host_info, block)};
        std::optional rhs{TrackCached(inst->Arg(1), env, host_info, block)};
        if (!lhs || !rhs) {
            return std::nullopt;
        }
        if (lhs->has_secondary || rhs->has_secondary) {
            return std::nullopt;
        }
        if (lhs->count > 1 || rhs->count > 1) {
            return std::nullopt;
        }
        if (lhs->shift_left > 0 || lhs->index > rhs->index || lhs->offset > rhs->offset) {
            std::swap(lhs, rhs);
        }
        return ConstBufferAddr{
            .index = lhs->index,
            .offset = lhs->offset,
            .shift_left = lhs->shift_left,
            .secondary_index = rhs->index,
            .secondary_offset = rhs->offset,
            .secondary_shift_left = rhs->shift_left,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = true,
        };
    }
    case IR::Opcode::ShiftLeftLogical32: {
        const IR::Value shift{inst->Arg(1)};
        if (!shift.IsImmediate()) {
            return std::nullopt;
        }
        std::optional lhs{TrackCached(inst->Arg(0), env, host_info, block)};
        if (lhs) {
            lhs->shift_left = shift.U32();
        }
        return lhs;
    }
    case IR::Opcode::BitwiseAnd32: {
        IR::Value op1{inst->Arg(0)};
        IR::Value op2{inst->Arg(1)};
        if (op1.IsImmediate()) {
            std::swap(op1, op2);
        }
        if (!op2.IsImmediate() && !op1.IsImmediate()) {
            do {
                auto try_index = TryGetConstant(op1, env);
                if (try_index) {
                    op1 = op2;
                    op2 = IR::Value{*try_index};
                    break;
                }
                auto try_index_2 = TryGetConstant(op2, env);
                if (try_index_2) {
                    op2 = IR::Value{*try_index_2};
                    break;
                }
                return std::nullopt;
            } while (false);
        }
        std::optional lhs{TrackCached(op1, env, host_info, block)};
        if (lhs) {
            lhs->shift_left = static_cast<u32>(std::countr_zero(op2.U32()));
        }
        return lhs;
        break;
    }
    case IR::Opcode::GetCbufU32x2:
    case IR::Opcode::GetCbufU32:
        break;
    }
    const IR::Value index{inst->Arg(0)};
    const IR::Value offset{inst->Arg(1)};
    if (!index.IsImmediate()) {
        // Reading a bindless texture from variable indices is valid
        // but not supported here at the moment
        return std::nullopt;
    }
    if (offset.IsImmediate()) {
        return ConstBufferAddr{
            .index = index.U32(),
            .offset = offset.U32(),
            .shift_left = 0,
            .secondary_index = 0,
            .secondary_offset = 0,
            .secondary_shift_left = 0,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = false,
        };
    }
    IR::Inst* const offset_inst{offset.InstRecursive()};
    if (offset_inst->GetOpcode() != IR::Opcode::IAdd32) {
        return std::nullopt;
    }
    u32 base_offset{};
    IR::U32 dynamic_offset;
    if (offset_inst->Arg(0).IsImmediate()) {
        base_offset = offset_inst->Arg(0).U32();
        dynamic_offset = IR::U32{offset_inst->Arg(1)};
    } else if (offset_inst->Arg(1).IsImmediate()) {
        base_offset = offset_inst->Arg(1).U32();
        dynamic_offset = IR::U32{offset_inst->Arg(0)};
    } else {
        return std::nullopt;
    }
    auto const size_shift = DynamicDescriptorSizeShift(dynamic_offset);
    auto const sampled_limit = (std::max)(1U, (std::min)(host_info.max_per_stage_descriptor_sampled_images,
                                                         host_info.max_descriptor_set_sampled_images));
    auto const resource_limit = (std::max)(1U, host_info.max_per_stage_resources);
    return ConstBufferAddr{
        .index = index.U32(),
        .offset = base_offset,
        .shift_left = 0,
        .secondary_index = 0,
        .secondary_offset = 0,
        .secondary_shift_left = 0,
        .dynamic_offset = dynamic_offset,
        .count = DynamicDescriptorCount(base_offset, size_shift, (std::min)({DESCRIPTOR_MAX_COUNT, sampled_limit, resource_limit})),
        .has_secondary = false,
    };
}

TextureInst MakeInst(Environment& env, IR::Block* block, IR::Inst& inst, const HostTranslateInfo& host_info) {
    ConstBufferAddr addr;
    if (IsBindless(inst)) {
        const std::optional<ConstBufferAddr> track_addr{TrackCached(inst.Arg(0), env, host_info, block)};

        if (!track_addr) {
            // (starfox) a handle that can't be traced to a constant buffer used to drop the whole pipeline, and its draws
            // were skipped (Star Fox's cutscenes lost lights and glows). Now the texture comes from the bound texture
            // buffer's first handle slot: the draw runs, possibly with a wrong texture. SWR_EVK_BINDLESS_STRICT=1 = throw
            static const bool strict = std::getenv("SWR_EVK_BINDLESS_STRICT") != nullptr;
            if (strict) {
                throw NotImplementedException("Failed to track bindless texture constant buffer");
            }
            // (starfox) first try the inputs of the branch merges (Phi) the handle comes through: Star Fox's handles reach the
            // sampler as Phi(c2[0x220] | c2[0x5c0], <a float that lives in the same register on another path>) and Eden's
            // tracker stops at the merge. Take the first input that tracks to a constant buffer
            {
                std::vector<const IR::Inst*> seen;
                std::optional<ConstBufferAddr> found;
                std::vector<ConstBufferAddr> cands;
                int others = 0;
                // (starfox) SWR_EVK_BINDLESS_OR_PHI=1: also look through Phi(c2[t], x) | c2[s] (the OR outside the merge, Star Fox's
                // effect FS samples its fog volume that way): search the merge for the texture word, the cbuf operand of the OR
                // is the sampler word. Without it the search stops at the OR and the 3D fetch falls back to c<bound>[0]
                static const bool or_phi = std::getenv("SWR_EVK_BINDLESS_OR_PHI") != nullptr;
                const std::function<void(const IR::Value&, int, const ConstBufferAddr*)> search = [&](const IR::Value& v, int depth, const ConstBufferAddr* or_with) {
                    static const bool full = std::getenv("SWR_EVK_BINDLESS_DUMP") != nullptr;   // dump: walk every input
                    if ((!full && found && found->has_secondary) || depth > 10 || v.IsImmediate() || v.IsEmpty()) return;
                    const IR::Inst* in = v.InstRecursive();
                    if (std::find(seen.begin(), seen.end(), in) != seen.end()) return;
                    seen.push_back(in);
                    if (in->GetOpcode() == IR::Opcode::Phi) {
                        for (size_t i = 0; i < in->NumArgs(); ++i) search(in->Arg(i), depth + 1, or_with);
                        return;
                    }
                    if (or_phi && !or_with && in->GetOpcode() == IR::Opcode::BitwiseOr32) {
                        for (size_t s = 0; s < 2; ++s) {
                            const std::optional<ConstBufferAddr> c{TrackCached(in->Arg(s), env, host_info, block)};
                            if (c && !c->has_secondary && c->count <= 1 && !TrackCached(in->Arg(1 - s), env, host_info, block)) {
                                search(in->Arg(1 - s), depth + 1, &*c);
                                return;
                            }
                        }
                    }
                    // only handles from the bound texture-handle buffer (c2 for Star Fox), so a data value from another
                    // buffer (c6[0x3cc] in run texD) isn't taken for one; a texture+sampler pair is preferred
                    if (auto a = TryGetConstBuffer(in, env, host_info, block)) {
                        if (or_with) {   // pair it with the OR's cbuf word (same ordering rule as TryGetConstBuffer)
                            if (a->has_secondary || a->count > 1) { ++others; return; }
                            ConstBufferAddr lhs = *a, rhs = *or_with;
                            if (lhs.shift_left > 0 || lhs.index > rhs.index || lhs.offset > rhs.offset) std::swap(lhs, rhs);
                            a = ConstBufferAddr{.index = lhs.index, .offset = lhs.offset, .shift_left = lhs.shift_left,
                                                .secondary_index = rhs.index, .secondary_offset = rhs.offset,
                                                .secondary_shift_left = rhs.shift_left, .dynamic_offset = {}, .count = 1, .has_secondary = true};
                        }
                        cands.push_back(*a);
                        if (a->index == env.TextureBoundBuffer() && (a->has_secondary || !found)) found = a;
                    } else {
                        ++others;
                    }
                };
                search(inst.Arg(0), 0, nullptr);
                if (or_phi) {   // what the search saw, for every untraced handle (the OR-through-merge hunt)
                    static int no = 0;
                    if (no < 200) {
                        ++no;
                        std::string o;
                        for (const auto& c : cands) o += fmt::format(" c{}[{:#x}]{}", c.index, c.offset, c.has_secondary ? fmt::format("|c{}[{:#x}]", c.secondary_index, c.secondary_offset) : std::string{});
                        std::fprintf(stderr, "edenvk: or-phi search: %s type %u stage %d root %s, cands:%s, others %d\n",
                                     std::string(IR::NameOf(inst.GetOpcode())).c_str(), static_cast<u32>(inst.Flags<IR::TextureInstInfo>().type.Value()),
                                     static_cast<int>(env.ShaderStage()), std::string(IR::NameOf(inst.Arg(0).IsImmediate() ? IR::Opcode::Void : inst.Arg(0).InstRecursive()->GetOpcode())).c_str(), o.c_str(), others);
                    }
                }
                {   // SWR_EVK_BINDLESS_DUMP: every candidate behind the merges (one real handle, or several chosen at run time?)
                    static const bool dump = std::getenv("SWR_EVK_BINDLESS_DUMP") != nullptr; static int nc = 0;
                    if (dump && nc < 40) {
                        ++nc;
                        std::string o;
                        for (const auto& c : cands) o += fmt::format(" c{}[{:#x}]{}", c.index, c.offset, c.has_secondary ? fmt::format("|c{}[{:#x}]", c.secondary_index, c.secondary_offset) : std::string{});
                        std::fprintf(stderr, "edenvk: merge candidates (bound c%u):%s; %d non-handle inputs\n", env.TextureBoundBuffer(), o.c_str(), others);
                    }
                }
                // opt-in again (SWR_EVK_BINDLESS_PHI=1): with it the comm overlay/portrait renders, but some lighting passes
                // go black (runs texD/texE, even restricted to c2): the merge picks between different textures at run time,
                // so one static choice is wrong. The c<bound>[0] fallback keeps the lights. Proper fix: a descriptor array
                // indexed by the path taken
                static const bool use_phi = std::getenv("SWR_EVK_BINDLESS_PHI") != nullptr;
                // (11-18) SWR_EVK_BINDLESS_ONE=1: with ONE candidate behind the merge (c2[0x220]+sampler in Star Fox's lit
                // materials), take it instead of c<bound>[0]. Tested on the VM (oneNew vs oneOld): lit objects go BLACK with
                // it, so the candidate is the wrong texture there (the real handle is probably an OR of two cbuf words,
                // ULOP3 c2[0x5c0] | c2[0x228], which the tracker doesn't model). Opt-in for experiments only
                static const bool one_new = std::getenv("SWR_EVK_BINDLESS_ONE") != nullptr;
                // SWR_EVK_BINDLESS_ONE_MAX=N: only the first N such sites (bisecting which one turns lit objects black)
                static const int one_max = [] { const char* e = std::getenv("SWR_EVK_BINDLESS_ONE_MAX"); return e ? std::atoi(e) : 1 << 30; }();
                static int one_n = 0;
                // SWR_EVK_BINDLESS_ONE_OFFS=hex[,hex]: only candidates at these c<bound> offsets
                static const std::vector<u32> one_offs = [] { std::vector<u32> v; if (const char* e = std::getenv("SWR_EVK_BINDLESS_ONE_OFFS")) { while (*e) { char* q; v.push_back(static_cast<u32>(std::strtoul(e, &q, 16))); if (q == e) break; e = q; if (*e == ',') ++e; } } return v; }();
                const bool off_ok = one_offs.empty() || (found && std::find(one_offs.begin(), one_offs.end(), found->offset) != one_offs.end());
                // (starfox) SWR_EVK_BINDLESS_ONE_3D=1: the one-candidate rule for 3D textures only. Star Fox's effect shaders fetch
                // their fog/scattering volume through Phi(c2[0x220]|c2[0x5c0], x); the c<bound>[0] fallback is a 2D null texture
                // under a 3D fetch, garbage out (the white-out when the enemy fleet appears). 2D sites stay as they are
                static const bool one_3d = std::getenv("SWR_EVK_BINDLESS_ONE_3D") != nullptr;
                const bool is_3d = inst.Flags<IR::TextureInstInfo>().type.Value() == TextureType::Color3D;
                if (found && (one_new || (one_3d && is_3d)) && off_ok && cands.size() == 1 && one_n++ < one_max) {
                    // SWR_EVK_BINDLESS_ONE_ADJ=<signed bytes>: shift the picked texture word (11-18 test: the lit FS's
                    // screen-space mask is c2[0x210] = the AO output, the search reports c2[0x220])
                    static const int adj = [] { const char* e = std::getenv("SWR_EVK_BINDLESS_ONE_ADJ"); return e ? std::atoi(e) : 0; }();
                    if (adj) found->offset = static_cast<u32>(static_cast<s32>(found->offset) + adj);
                    static int s1 = 0;
                    if (s1 < 64) { ++s1; std::fprintf(stderr, "edenvk: bindless handle: the one candidate behind a merge #%d: c%u[0x%x]%s (%d non-handle inputs) %s type %u stage %d\n", one_n - 1, found->index, found->offset, found->has_secondary ? " (+ sampler)" : "", others,
                                                   std::string(IR::NameOf(inst.GetOpcode())).c_str(), static_cast<u32>(inst.Flags<IR::TextureInstInfo>().type.Value()), static_cast<int>(env.ShaderStage())); }
                    return TextureInst{.cbuf = *found, .inst = &inst, .block = block};
                }
                if (found && use_phi) {
                    static int sp = 0;
                    if (sp < 8) { ++sp; std::fprintf(stderr, "edenvk: bindless handle found behind a branch merge: c%u[0x%x]%s\n", found->index, found->offset, found->has_secondary ? " (+ sampler)" : ""); }
                    return TextureInst{.cbuf = *found, .inst = &inst, .block = block};
                }
            }
            static int said = 0;
            if (said < 8) { ++said; std::fprintf(stderr, "edenvk: bindless texture handle not traced: using c%u[0] instead\n", env.TextureBoundBuffer()); }
            {   // SWR_EVK_BINDLESS_DUMP=1: the IR chain that makes the handle (4 levels), so the pattern can be supported
                static const bool dump = std::getenv("SWR_EVK_BINDLESS_DUMP") != nullptr; static int nd = 0;
                if (dump && nd < 12) {
                    ++nd;
                    std::string out;
                    const std::function<void(const IR::Value&, int)> walk = [&](const IR::Value& v, int depth) {
                        if (v.IsEmpty()) { out += "?"; return; }
                        if (v.IsImmediate()) { out += v.Type() == IR::Type::U32 ? fmt::format("#{:x}", v.U32()) : std::string("#imm"); return; }
                        const IR::Inst* in = v.InstRecursive();
                        out += std::string(IR::NameOf(in->GetOpcode()));
                        if (depth >= 4) return;
                        out += "(";
                        for (size_t i = 0; i < in->NumArgs(); ++i) { if (i) out += ","; walk(in->Arg(i), depth + 1); }
                        out += ")";
                    };
                    walk(inst.Arg(0), 0);
                    std::fprintf(stderr, "edenvk: untraced handle = %s\n", out.c_str());
                }
            }
            addr = ConstBufferAddr{
                .index = env.TextureBoundBuffer(),
                .offset = 0,
                .shift_left = 0,
                .secondary_index = 0,
                .secondary_offset = 0,
                .secondary_shift_left = 0,
                .dynamic_offset = {},
                .count = 1,
                .has_secondary = false,
            };
        } else {
            addr = *track_addr;
        }
    } else {
        addr = ConstBufferAddr{
            .index = env.TextureBoundBuffer(),
            .offset = inst.Arg(0).U32(),
            .shift_left = 0,
            .secondary_index = 0,
            .secondary_offset = 0,
            .secondary_shift_left = 0,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = false,
        };
    }
    return TextureInst{
        .cbuf = addr,
        .inst = &inst,
        .block = block,
    };
}

u32 GetTextureHandle(Environment& env, const ConstBufferAddr& cbuf) {
    const u32 secondary_index{cbuf.has_secondary ? cbuf.secondary_index : cbuf.index};
    const u32 secondary_offset{cbuf.has_secondary ? cbuf.secondary_offset : cbuf.offset};
    const u32 lhs_raw{env.ReadCbufValue(cbuf.index, cbuf.offset) << cbuf.shift_left};
    const u32 rhs_raw{env.ReadCbufValue(secondary_index, secondary_offset)
                      << cbuf.secondary_shift_left};
    return lhs_raw | rhs_raw;
}

[[maybe_unused]] TextureType ReadTextureType(Environment& env, const ConstBufferAddr& cbuf) {
    return env.ReadTextureType(GetTextureHandle(env, cbuf));
}

[[maybe_unused]] TexturePixelFormat ReadTexturePixelFormat(Environment& env, const ConstBufferAddr& cbuf) {
    return env.ReadTexturePixelFormat(GetTextureHandle(env, cbuf));
}

[[maybe_unused]] bool IsTexturePixelFormatInteger(Environment& env, const ConstBufferAddr& cbuf) {
    return env.IsTexturePixelFormatInteger(GetTextureHandle(env, cbuf));
}

class Descriptors {
public:
    explicit Descriptors(TextureBufferDescriptors& texture_buffer_descriptors_,
                         ImageBufferDescriptors& image_buffer_descriptors_,
                         TextureDescriptors& texture_descriptors_,
                         ImageDescriptors& image_descriptors_)
        : texture_buffer_descriptors{texture_buffer_descriptors_},
          image_buffer_descriptors{image_buffer_descriptors_},
          texture_descriptors{texture_descriptors_}, image_descriptors{image_descriptors_} {}

    u32 Add(const TextureBufferDescriptor& desc) {
        return Add(texture_buffer_descriptors, desc, [&desc](const auto& existing) {
            return desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset &&
                   desc.shift_left == existing.shift_left &&
                   desc.secondary_cbuf_index == existing.secondary_cbuf_index &&
                   desc.secondary_cbuf_offset == existing.secondary_cbuf_offset &&
                   desc.secondary_shift_left == existing.secondary_shift_left &&
                   desc.count == existing.count && desc.size_shift == existing.size_shift &&
                   desc.has_secondary == existing.has_secondary;
        });
    }

    u32 Add(const ImageBufferDescriptor& desc) {
        const u32 index{Add(image_buffer_descriptors, desc, [&desc](const auto& existing) {
            return desc.format == existing.format && desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset && desc.count == existing.count &&
                   desc.size_shift == existing.size_shift;
        })};
        image_buffer_descriptors[index].is_written |= desc.is_written;
        image_buffer_descriptors[index].is_read |= desc.is_read;
        image_buffer_descriptors[index].is_integer |= desc.is_integer;
        return index;
    }

    u32 Add(const TextureDescriptor& desc) {
        const u32 index{Add(texture_descriptors, desc, [&desc](const auto& existing) {
            return desc.type == existing.type && desc.is_depth == existing.is_depth &&
                   desc.has_secondary == existing.has_secondary &&
                   desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset &&
                   desc.shift_left == existing.shift_left &&
                   desc.secondary_cbuf_index == existing.secondary_cbuf_index &&
                   desc.secondary_cbuf_offset == existing.secondary_cbuf_offset &&
                   desc.secondary_shift_left == existing.secondary_shift_left &&
                   desc.count == existing.count && desc.size_shift == existing.size_shift;
        })};
        // TODO: Read this from TIC
        texture_descriptors[index].is_multisample |= desc.is_multisample;
        texture_descriptors[index].is_integer |= desc.is_integer;
        return index;
    }

    u32 Add(const ImageDescriptor& desc) {
        const u32 index{Add(image_descriptors, desc, [&desc](const auto& existing) {
            return desc.type == existing.type && desc.format == existing.format &&
                   desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset && desc.count == existing.count &&
                   desc.size_shift == existing.size_shift;
        })};
        image_descriptors[index].is_written |= desc.is_written;
        image_descriptors[index].is_read |= desc.is_read;
        image_descriptors[index].is_integer |= desc.is_integer;
        return index;
    }

private:
    template <typename Descriptors, typename Descriptor, typename Func>
    static u32 Add(Descriptors& descriptors, const Descriptor& desc, Func&& pred) {
        // TODO: Handle arrays
        const auto it{std::ranges::find_if(descriptors, pred)};
        if (it != descriptors.end()) {
            return static_cast<u32>(std::distance(descriptors.begin(), it));
        }
        descriptors.push_back(desc);
        return static_cast<u32>(descriptors.size()) - 1;
    }

    TextureBufferDescriptors& texture_buffer_descriptors;
    ImageBufferDescriptors& image_buffer_descriptors;
    TextureDescriptors& texture_descriptors;
    ImageDescriptors& image_descriptors;
};

void PatchImageSampleImplicitLod(IR::Block& block, IR::Inst& inst) {
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    const auto info{inst.Flags<IR::TextureInstInfo>()};
    const IR::Value coord(inst.Arg(1));
    const IR::Value handle(ir.Imm32(0));
    const IR::U32 lod{ir.Imm32(0)};
    const IR::U1 skip_mips{ir.Imm1(true)};
    const IR::Value texture_size = ir.ImageQueryDimension(handle, lod, skip_mips, info);
    inst.SetArg(
        1, ir.CompositeConstruct(
               ir.FPMul(IR::F32(ir.CompositeExtract(coord, 0)),
                        ir.FPRecip(ir.ConvertUToF(32, 32, ir.CompositeExtract(texture_size, 0)))),
               ir.FPMul(IR::F32(ir.CompositeExtract(coord, 1)),
                        ir.FPRecip(ir.ConvertUToF(32, 32, ir.CompositeExtract(texture_size, 1))))));
}

bool IsPixelFormatSNorm(TexturePixelFormat pixel_format) {
    switch (pixel_format) {
    case TexturePixelFormat::A8B8G8R8_SNORM:
    case TexturePixelFormat::R8G8_SNORM:
    case TexturePixelFormat::R8_SNORM:
    case TexturePixelFormat::R16G16B16A16_SNORM:
    case TexturePixelFormat::R16G16_SNORM:
    case TexturePixelFormat::R16_SNORM:
        return true;
    default:
        return false;
    }
}

void PatchTexelFetch(IR::Block& block, IR::Inst& inst, TexturePixelFormat pixel_format) {
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    auto get_max_value = [pixel_format]() -> float {
        switch (pixel_format) {
        case TexturePixelFormat::A8B8G8R8_SNORM:
        case TexturePixelFormat::R8G8_SNORM:
        case TexturePixelFormat::R8_SNORM:
            return 1.f / (std::numeric_limits<char>::max)();
        case TexturePixelFormat::R16G16B16A16_SNORM:
        case TexturePixelFormat::R16G16_SNORM:
        case TexturePixelFormat::R16_SNORM:
            return 1.f / (std::numeric_limits<short>::max)();
        default:
            throw InvalidArgument("Invalid texture pixel format");
        }
    };

    const IR::Value new_inst{&*block.PrependNewInst(it, inst)};
    const IR::F32 x(ir.CompositeExtract(new_inst, 0));
    const IR::F32 y(ir.CompositeExtract(new_inst, 1));
    const IR::F32 z(ir.CompositeExtract(new_inst, 2));
    const IR::F32 w(ir.CompositeExtract(new_inst, 3));
    const IR::F16F32F64 max_value(ir.Imm32(get_max_value()));
    const IR::Value converted =
        ir.CompositeConstruct(ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(x)), max_value),
                              ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(y)), max_value),
                              ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(z)), max_value),
                              ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(w)), max_value));
    inst.ReplaceUsesWith(converted);
}
} // Anonymous namespace

// (starfox) bindless handles that reach a texture instruction through branch merges (Phi) holding several candidate
// handles — Star Fox's uber-shaders pick one of ~6 textures per material at run time, e.g.
// Phi(c2[0x218]|c2[0x5c8], c2[0x260]|c2[0x5c8], c2[0x250]|c2[0x5c0], c2[0x248], c6[0x3cc], <float on another path>).
// Eden's tracker can't follow a merge, and any single static pick is wrong for some materials (black lighting passes).
// Here each such instruction becomes one copy per candidate (with a constant, trackable handle) and the result whose
// handle equals the run-time handle is selected (the first candidate when none does). Writes and atomics are left alone.
// SWR_EVK_BINDLESS_NO_MULTI=1 turns it off
static int swr_stage;   // where SwrExpandOne is, for the error message
// Expands one instruction (see above); returns the copies (empty: not expanded, the caller does the usual MakeInst)
static std::vector<IR::Inst*> SwrExpandOne(Environment& env, IR::Block* block, IR::Inst* inst, const HostTranslateInfo& host_info) {
    static const bool off = std::getenv("SWR_EVK_BINDLESS_NO_MULTI") != nullptr;
    static int said = 0;
    if (off) return {};
    switch (inst->GetOpcode()) {
    case IR::Opcode::BindlessImageSampleImplicitLod: case IR::Opcode::BindlessImageSampleExplicitLod:
    case IR::Opcode::BindlessImageSampleDrefImplicitLod: case IR::Opcode::BindlessImageSampleDrefExplicitLod:
    case IR::Opcode::BindlessImageGather: case IR::Opcode::BindlessImageGatherDref:
    case IR::Opcode::BindlessImageFetch: case IR::Opcode::BindlessImageQueryDimensions:
    case IR::Opcode::BindlessImageQueryLod: case IR::Opcode::BindlessImageGradient:
        break;
    default:
        if (said < 24) { ++said; std::fprintf(stderr, "edenvk: merged handles: %s not expanded (opcode)\n", std::string(IR::NameOf(inst->GetOpcode())).c_str()); }
        return {};
    }
    // the residency query of a sparse sample (GetSparseFromOp) is handled below; anything else attached is not
    swr_stage = 1;
    IR::Inst* const orig_sparse = inst->GetAssociatedPseudoOperation(IR::Opcode::GetSparseFromOp);
    swr_stage = 2;
    // (no in-bounds query here: Eden keeps the sparse and in-bounds pseudo-ops in one union, so asking for the other
    // one throws "Invalid pseudo-instruction"; a sample has the sparse one only)
    std::vector<const IR::Inst*> seen;
    std::vector<ConstBufferAddr> cands;
    const std::function<void(const IR::Value&, int)> search = [&](const IR::Value& v, int depth) {
        if (depth > 12 || cands.size() >= 8 || v.IsImmediate() || v.IsEmpty()) return;
        const IR::Inst* in = v.InstRecursive();
        if (std::find(seen.begin(), seen.end(), in) != seen.end()) return;
        seen.push_back(in);
        if (in->GetOpcode() == IR::Opcode::Phi) {
            for (size_t i = 0; i < in->NumArgs(); ++i) search(in->Arg(i), depth + 1);
            return;
        }
        const auto a = TryGetConstBuffer(in, env, host_info, block);
        if (!a || a->count != 1) return;
        for (const auto& c : cands) {
            if (c.index == a->index && c.offset == a->offset && c.has_secondary == a->has_secondary &&
                c.secondary_index == a->secondary_index && c.secondary_offset == a->secondary_offset) return;
        }
        cands.push_back(*a);
    };
    swr_stage = 3;
    search(inst->Arg(0), 0);
    swr_stage = 4;
    const IR::Type type = inst->Type();
    size_t comps = 0;
    if (type == IR::Type::F32x4 || type == IR::Type::U32x4) comps = 4;
    else if (type == IR::Type::F32 || type == IR::Type::U32) comps = 1;
    if (cands.size() < 2 || !comps) {
        if (said < 24) { ++said; std::fprintf(stderr, "edenvk: merged handles: not expanded (%zu candidates, type %d)\n", cands.size(), static_cast<int>(type)); }
        return {};
    }
    const auto at = IR::Block::InstructionList::s_iterator_to(*inst);
    IR::IREmitter ir{*block, at};
    const IR::U32 runtime_handle{inst->Arg(0)};
    std::vector<IR::Inst*> copies;
    std::vector<IR::U1> matches;
    for (const auto& c : cands) {
        IR::U32 h{ir.GetCbuf(ir.Imm32(c.index), ir.Imm32(c.offset))};
        if (c.shift_left) h = IR::U32{ir.ShiftLeftLogical(h, ir.Imm32(c.shift_left))};
        if (c.has_secondary) {
            IR::U32 h2{ir.GetCbuf(ir.Imm32(c.secondary_index), ir.Imm32(c.secondary_offset))};
            if (c.secondary_shift_left) h2 = IR::U32{ir.ShiftLeftLogical(h2, ir.Imm32(c.secondary_shift_left))};
            h = ir.BitwiseOr(h, h2);
        }
        swr_stage = 5;
        const auto cit = block->PrependNewInst(at, *inst);
        swr_stage = 6;
        cit->SetArg(0, h);
        copies.push_back(&*cit);
        matches.push_back(ir.IEqual(runtime_handle, h));
    }
    IR::Value combined;
    if (comps == 1) {
        combined = IR::Value{copies[0]};
        for (size_t k = 1; k < copies.size(); ++k) combined = ir.Select(matches[k], IR::Value{copies[k]}, combined);
    } else {
        IR::Value e[4];
        for (size_t i = 0; i < 4; ++i) {
            e[i] = ir.CompositeExtract(IR::Value{copies[0]}, i);
            for (size_t k = 1; k < copies.size(); ++k) e[i] = ir.Select(matches[k], ir.CompositeExtract(IR::Value{copies[k]}, i), e[i]);
        }
        combined = ir.CompositeConstruct(e[0], e[1], e[2], e[3]);
    }
    swr_stage = 7;
    if (orig_sparse) {   // each copy gets its own residency query, selected like the colour
        IR::Value res{ir.GetSparseFromOp(IR::Value{copies[0]})};
        for (size_t k = 1; k < copies.size(); ++k) res = ir.Select(matches[k], IR::Value{ir.GetSparseFromOp(IR::Value{copies[k]})}, res);
        swr_stage = 8;
        orig_sparse->ReplaceUsesWith(res);
    }
    swr_stage = 9;
    inst->ReplaceUsesWith(combined);
    swr_stage = 10;
    static int done = 0;
    if (done < 24) { ++done; std::fprintf(stderr, "edenvk: merged handles: a texture instruction now picks among %zu handles at run time\n", copies.size()); }
    return copies;
}

void TexturePass(Environment& env, IR::Program& program, const HostTranslateInfo& host_info) {
    // reset per-pass caches
    env.cbuf_word_cache.clear();
    env.handle_cache.clear();
    env.track_cache.clear();
    TextureInstVector to_replace;
    for (IR::Block* const block : program.post_order_blocks) {
        env.track_cache.clear();
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsTextureInstruction(inst)) {
                continue;
            }
            if (IsBindless(inst) && !TrackCached(inst.Arg(0), env, host_info, block)) {
                // (starfox) a handle behind branch merges: one copy per candidate, chosen at run time
                std::vector<IR::Inst*> copies;
                try {
                    copies = SwrExpandOne(env, block, &inst, host_info);
                } catch (const std::exception& e) {
                    static int ne = 0;
                    if (ne < 12) { ++ne; std::fprintf(stderr, "edenvk: merged handles: expansion threw at stage %d: %s\n", swr_stage, e.what()); }
                    throw;
                }
                if (!copies.empty()) {
                    for (IR::Inst* const c : copies) to_replace.push_back(MakeInst(env, block, *c, host_info));
                    continue;
                }
            }
            to_replace.push_back(MakeInst(env, block, inst, host_info));
        }
    }
    // Sort instructions to visit textures by constant buffer index, then by offset
    std::ranges::sort(to_replace, [](const auto& a, const auto& b) {
        if (a.cbuf.index != b.cbuf.index) return a.cbuf.index < b.cbuf.index;
        return a.cbuf.offset < b.cbuf.offset;
    });
    Descriptors descriptors{
        program.info.texture_buffer_descriptors,
        program.info.image_buffer_descriptors,
        program.info.texture_descriptors,
        program.info.image_descriptors,
    };
    const u32 sampled_dynamic_cap = DynamicSampledTextureCap(program.info, host_info, DynamicSampledTextureArrayCount(to_replace));
    bool has_last_is_integer{false};
    u32 last_cbuf_index{};
    u32 last_cbuf_offset{};
    bool last_is_integer{false};
    const auto is_texture_pixel_format_integer{[&](const ConstBufferAddr& cbuf_addr) {
        if (has_last_is_integer && last_cbuf_index == cbuf_addr.index &&
            last_cbuf_offset == cbuf_addr.offset) {
            return last_is_integer;
        }
        last_is_integer = IsTexturePixelFormatIntegerCached(env, cbuf_addr);
        last_cbuf_index = cbuf_addr.index;
        last_cbuf_offset = cbuf_addr.offset;
        has_last_is_integer = true;
        return last_is_integer;
    }};
    for (TextureInst& texture_inst : to_replace) {
        // TODO: Handle arrays
        IR::Inst* const inst{texture_inst.inst};
        inst->ReplaceOpcode(IndexedInstruction(*inst));

        const auto& cbuf{texture_inst.cbuf};
        auto flags{inst->Flags<IR::TextureInstInfo>()};
        bool is_multisample{false};
        switch (inst->GetOpcode()) {
        case IR::Opcode::ImageQueryDimensions:
            flags.type.Assign(ReadTextureTypeCached(env, cbuf));
            inst->SetFlags(flags);
            break;
        case IR::Opcode::ImageSampleImplicitLod:
            if (flags.type != TextureType::Color2D) {
                break;
            }
            if (ReadTextureTypeCached(env, cbuf) == TextureType::Color2DRect) {
                PatchImageSampleImplicitLod(*texture_inst.block, *texture_inst.inst);
            }
            break;
        case IR::Opcode::ImageFetch:
            if (flags.type == TextureType::Color2D || flags.type == TextureType::Color2DRect ||
                flags.type == TextureType::ColorArray2D) {
                is_multisample = !inst->Arg(4).IsEmpty();
            } else {
                inst->SetArg(4, IR::U32{});
            }
            if (flags.type != TextureType::Color1D) {
                break;
            }
            if (ReadTextureTypeCached(env, cbuf) == TextureType::Buffer) {
                // Replace with the bound texture type only when it's a texture buffer
                // If the instruction is 1D and the bound type is 2D, don't change the code and let
                // the rasterizer robustness handle it
                // This happens on Fire Emblem: Three Houses
                flags.type.Assign(TextureType::Buffer);
            }
            break;
        default:
            break;
        }
        u32 index;
        u32 size_shift = cbuf.count > 1 ? DynamicDescriptorSizeShift(cbuf.dynamic_offset) : DESCRIPTOR_SIZE_SHIFT;
        u32 count = cbuf.count;
        switch (inst->GetOpcode()) {
        case IR::Opcode::ImageRead:
        case IR::Opcode::ImageAtomicIAdd32:
        case IR::Opcode::ImageAtomicSMin32:
        case IR::Opcode::ImageAtomicUMin32:
        case IR::Opcode::ImageAtomicSMax32:
        case IR::Opcode::ImageAtomicUMax32:
        case IR::Opcode::ImageAtomicInc32:
        case IR::Opcode::ImageAtomicDec32:
        case IR::Opcode::ImageAtomicAnd32:
        case IR::Opcode::ImageAtomicOr32:
        case IR::Opcode::ImageAtomicXor32:
        case IR::Opcode::ImageAtomicExchange32:
        case IR::Opcode::ImageWrite: {
            if (cbuf.has_secondary) {
                throw NotImplementedException("Unexpected separate sampler");
            }
            const bool is_written{inst->GetOpcode() != IR::Opcode::ImageRead};
            const bool is_read{inst->GetOpcode() != IR::Opcode::ImageWrite};
            const bool is_integer{is_texture_pixel_format_integer(cbuf)};
            if (flags.type == TextureType::Buffer) {
                index = descriptors.Add(ImageBufferDescriptor{
                    .format = flags.image_format,
                    .is_written = is_written,
                    .is_read = is_read,
                    .is_integer = is_integer,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .count = count,
                    .size_shift = size_shift,
                });
            } else {
                index = descriptors.Add(ImageDescriptor{
                    .type = flags.type,
                    .format = flags.image_format,
                    .is_written = is_written,
                    .is_read = is_read,
                    .is_integer = is_integer,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .count = count,
                    .size_shift = size_shift,
                });
            }
            break;
        }
        default:
            if (flags.type == TextureType::Buffer) {
                index = descriptors.Add(TextureBufferDescriptor{
                    .has_secondary = cbuf.has_secondary,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .shift_left = cbuf.shift_left,
                    .secondary_cbuf_index = cbuf.secondary_index,
                    .secondary_cbuf_offset = cbuf.secondary_offset,
                    .secondary_shift_left = cbuf.secondary_shift_left,
                    .count = count,
                    .size_shift = size_shift,
                });
            } else {
                count = std::min(count, sampled_dynamic_cap);
                const bool is_integer{is_texture_pixel_format_integer(cbuf)};
                index = descriptors.Add(TextureDescriptor{
                    .type = flags.type,
                    .is_depth = flags.is_depth != 0,
                    .is_multisample = is_multisample,
                    .is_integer = is_integer,
                    .has_secondary = cbuf.has_secondary,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .shift_left = cbuf.shift_left,
                    .secondary_cbuf_index = cbuf.secondary_index,
                    .secondary_cbuf_offset = cbuf.secondary_offset,
                    .secondary_shift_left = cbuf.secondary_shift_left,
                    .count = count,
                    .size_shift = size_shift,
                });
                flags.is_integer.Assign(is_integer ? 1 : 0);
            }
            break;
        }
        flags.descriptor_index.Assign(index);
        inst->SetFlags(flags);

        if (count > 1) {
            const auto insert_point{IR::Block::InstructionList::s_iterator_to(*inst)};
            IR::IREmitter ir{*texture_inst.block, insert_point};
            const IR::U32 shift{ir.Imm32(size_shift)};
            inst->SetArg(0, ir.UMin(ir.ShiftRightLogical(cbuf.dynamic_offset, shift), ir.Imm32(count - 1)));
        } else {
            inst->SetArg(0, IR::Value{});
        }

        if (!host_info.support_snorm_render_buffer && inst->GetOpcode() == IR::Opcode::ImageFetch &&
            flags.type == TextureType::Buffer) {
            const auto pixel_format = ReadTexturePixelFormatCached(env, cbuf);
            if (IsPixelFormatSNorm(pixel_format)) {
                PatchTexelFetch(*texture_inst.block, *texture_inst.inst, pixel_format);
            }
        }
    }
}

void JoinTextureInfo(Info& base, Info& source) {
    Descriptors descriptors{
        base.texture_buffer_descriptors,
        base.image_buffer_descriptors,
        base.texture_descriptors,
        base.image_descriptors,
    };
    for (auto& desc : source.texture_buffer_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.image_buffer_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.texture_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.image_descriptors) {
        descriptors.Add(desc);
    }
}

} // namespace Shader::Optimization
