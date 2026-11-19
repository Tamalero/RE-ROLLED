// SPDX-FileCopyrightText: SwitchRecomp (starfox) additions to Eden's Maxwell translator
// SPDX-License-Identifier: GPL-3.0-or-later
// PRMT (byte permute), index mode: Rd = 4 bytes picked from {Rc:Ra}. Each 4-bit field i of the selector picks byte
// (field & 7) of the 8 bytes (Ra = bytes 0-3, Rc = 4-7); bit 3 replaces the byte with its sign (0xFF or 0x00).
// Eden had no PRMT at all, so every Switch 2 program using it (lowered from Ampere by sm86.c) failed to build and its
// draws were skipped (Star Fox's cockpit cutscene). The other modes (F4E, B4E, RC8, ECL, ECR, RC16) are not lowered.

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
void PRMT(TranslatorVisitor& v, u64 insn, const IR::U32& sel, const IR::U32& src_c) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_a_reg;
        BitField<48, 3, u64> mode;
    } const prmt{insn};
    if (prmt.mode != 0) {
        throw NotImplementedException("PRMT mode {}", prmt.mode.Value());
    }
    const IR::U32 src_a{v.X(prmt.src_a_reg)};
    if (sel.IsImmediate()) {
        // A constant selector (no sign replication) becomes masks, left/right shifts and ORs: Eden's bindless texture
        // tracker follows OR / AND-mask / left-shift chains, and Star Fox builds texture handles this way (texture and
        // sampler ids merged by PRMT); the generic form below hid their constant-buffer origin ("Failed to track")
        const u32 s{sel.U32()};
        bool replicate{false};
        for (u32 i = 0; i < 4; ++i) replicate |= ((s >> (i * 4)) & 8) != 0;
        if (!replicate) {
            // terms keyed by (source, signed shift in bytes): output byte i takes source byte k -> shift (i - k)
            u32 masks[2][7]{};
            for (u32 i = 0; i < 4; ++i) {
                const u32 n{(s >> (i * 4)) & 7};
                const u32 src{n >> 2}, k{n & 3};
                masks[src][static_cast<s32>(i) - static_cast<s32>(k) + 3] |= 0xFFu << (k * 8);
            }
            IR::U32 result{};
            bool first{true};
            for (u32 src = 0; src < 2; ++src) {
                for (s32 d = 0; d < 7; ++d) {
                    if (!masks[src][d]) continue;
                    const IR::U32 base{src == 0 ? src_a : src_c};
                    IR::U32 term{masks[src][d] == 0xFFFFFFFFu ? base : v.ir.BitwiseAnd(base, v.ir.Imm32(masks[src][d]))};
                    const s32 shift{(d - 3) * 8};
                    if (shift > 0) term = IR::U32{v.ir.ShiftLeftLogical(term, v.ir.Imm32(static_cast<u32>(shift)))};
                    else if (shift < 0) term = IR::U32{v.ir.ShiftRightLogical(term, v.ir.Imm32(static_cast<u32>(-shift)))};
                    result = first ? term : v.ir.BitwiseOr(result, term);
                    first = false;
                }
            }
            v.X(prmt.dest_reg, first ? v.ir.Imm32(0) : result);
            return;
        }
    }
    IR::U32 result{v.ir.Imm32(0)};
    for (u32 i = 0; i < 4; ++i) {
        const IR::U32 field{v.ir.BitFieldExtract(sel, v.ir.Imm32(i * 4), v.ir.Imm32(4), false)};
        const IR::U32 index{v.ir.BitwiseAnd(field, v.ir.Imm32(7))};
        const IR::U1 from_c{v.ir.IGreaterThanEqual(index, v.ir.Imm32(4), false)};
        const IR::U32 src{IR::U32{v.ir.Select(from_c, src_c, src_a)}};
        const IR::U32 shift{v.ir.ShiftLeftLogical(v.ir.BitwiseAnd(index, v.ir.Imm32(3)), v.ir.Imm32(3))};
        const IR::U32 byte{v.ir.BitFieldExtract(src, shift, v.ir.Imm32(8), false)};
        const IR::U1 replicate{v.ir.INotEqual(v.ir.BitwiseAnd(field, v.ir.Imm32(8)), v.ir.Imm32(0))};
        const IR::U1 negative{v.ir.INotEqual(v.ir.BitwiseAnd(byte, v.ir.Imm32(0x80)), v.ir.Imm32(0))};
        const IR::U32 sign{IR::U32{v.ir.Select(negative, v.ir.Imm32(0xFF), v.ir.Imm32(0))}};
        const IR::U32 out{IR::U32{v.ir.Select(replicate, sign, byte)}};
        result = v.ir.BitFieldInsert(result, out, v.ir.Imm32(i * 8), v.ir.Imm32(8));
    }
    v.X(prmt.dest_reg, result);
}
} // Anonymous namespace

void TranslatorVisitor::PRMT_reg(u64 insn) {
    PRMT(*this, insn, GetReg20(insn), GetReg39(insn));
}

void TranslatorVisitor::PRMT_rc(u64 insn) {
    PRMT(*this, insn, GetReg39(insn), GetCbuf(insn));
}

void TranslatorVisitor::PRMT_cr(u64 insn) {
    PRMT(*this, insn, GetCbuf(insn), GetReg39(insn));
}

void TranslatorVisitor::PRMT_imm(u64 insn) {
    PRMT(*this, insn, GetImm20(insn), GetReg39(insn));
}

} // namespace Shader::Maxwell
