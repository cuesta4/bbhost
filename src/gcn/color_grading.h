#pragma once

#include "gcn/half.h"

namespace gcn {

// ColorGrading.ppo (ed4c7668) after the final YEBIS export. Retain the
// intermediate UNORM8 conversion, sample at the centres of the 16³ table,
// pass the frame's alpha through and round the second export toward zero.
inline spv::Id grade_output(spv::Module& m, spv::Id color, spv::Id lut, bool native_rtz) {
    using namespace spv;
    const Id f = m.type_float(32), v3 = m.type_vector(f, 3), v4 = m.type_vector(f, 4);
    const Id u = m.type_int(32, false);
    const Id packed = m.ext_inst(u, GlslPackUnorm4x8, {color});
    const Id rgba = m.ext_inst(v4, GlslUnpackUnorm4x8, {packed});
    const Id rgb = m.emit(OpVectorShuffle, v3, {rgba, rgba, 0, 1, 2});
    const Id bias = m.const_f32(0.5f / 16);
    const Id scale = m.const_f32(15.0f / 16);
    const Id xyz = m.ext_inst(v3, GlslFma, {rgb, m.const_composite(v3, {scale, scale, scale}), m.const_composite(v3, {bias, bias, bias})});
    const Id sample = m.emit(OpImageSampleExplicitLod, v4, {lut, xyz, 2, m.const_f32(0.0f)});
    const Id graded = m.emit(OpVectorShuffle, v4, {sample, rgba, 0, 1, 2, 7});
    const Id zero = m.const_f32(0.0f);
    const Id positive = m.ext_inst(v4, GlslFMax, {graded, m.const_composite(v4, {zero, zero, zero, zero})});
    if (native_rtz) return m.emit(OpFConvert, v4, {m.emit(OpFConvert, m.type_vector(m.type_float(16), 4), {positive})});
    const SpvScalarTypes types{m.type_bool(), u, m.type_int(32, true), f};
    std::vector<Id> result;
    for (unsigned i = 0; i < 4; ++i) result.push_back(emit_rtz_half(m, types, m.emit(OpCompositeExtract, f, {positive, i})));
    return m.emit(OpCompositeConstruct, v4, result);
}

}  // namespace gcn
