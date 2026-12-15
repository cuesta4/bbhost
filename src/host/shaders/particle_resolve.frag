#version 460
// Rebuilds 2x2 VRS particle fields at 1x1: quarter-texel bilinear fast path on
// smooth depth, joint bilateral (4 exact taps) across depth silhouettes.
// Compiled offline (tools/build_shaders.sh) into particle_resolve_frag.spv.h.
layout(set = 0, binding = 0) uniform texture2D fx0;
layout(set = 0, binding = 1) uniform texture2D fx1;
layout(set = 0, binding = 2) uniform texture2D depth_tex;
layout(set = 0, binding = 3) uniform sampler linear_clamp;

layout(push_constant) uniform Params {
    vec4 bounds;      // min + 0.5, max - 0.5
    ivec4 bounds_i;   // min, max - 1
    vec2 inv_size;    // 1 / textureSize
    uint flags;       // bit 0: two targets, bit 1: depth-aware, bit 2: reverse-Z
    uint pad0;
    uvec4 pad1;       // 64 bytes total (matches gcn::kUserPushBytes)
} pc;

layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;

float depth_proxy(float z, bool rev) { return rev ? z : (1.0 - z); }

float depth_weight(float zc, float zn) {
    float rel = abs(zc - zn) / max(max(zc, zn), 1e-4);
    if (rel > 0.025) return 0.0;
    float r = rel * 80.0;  // rel=0.0125 -> w=0.5; rel>0.025 -> 0 (zero silhouette bleed)
    return 1.0 / (1.0 + r * r);
}

bool empty_sample(vec4 v) {
    return v.a <= 0.0 && max(max(abs(v.r), abs(v.g)), abs(v.b)) <= 0.0;
}

void main() {
    const vec2 pf = gl_FragCoord.xy;
    const ivec2 p = ivec2(pf);
    const ivec2 step_i = (p & 1) * 2 - 1;  // -1 on even, +1 on odd
    const vec2 sgn = vec2(step_i);
    const bool two = (pc.flags & 1u) != 0u;
    const bool use_depth = (pc.flags & 2u) != 0u;
    const bool rev = (pc.flags & 4u) != 0u;

    bool edge = false;
    if (use_depth) {
        const vec2 uv_g = clamp(pf + sgn * 0.5, pc.bounds.xy, pc.bounds.zw) * pc.inv_size;
        vec4 zd = textureGather(sampler2D(depth_tex, linear_clamp), uv_g, 0);
        if (!rev) zd = 1.0 - zd;
        const float zlo = min(min(zd.x, zd.y), min(zd.z, zd.w));
        const float zhi = max(max(zd.x, zd.y), max(zd.z, zd.w));
        edge = (zhi - zlo) > 0.01 * max(zhi, 1e-4);
    }

    vec4 f0;
    vec4 f1 = vec4(0.0);
    if (!edge) {
        const vec2 uv = clamp(pf + sgn * 0.25, pc.bounds.xy, pc.bounds.zw) * pc.inv_size;
        f0 = textureLod(sampler2D(fx0, linear_clamp), uv, 0.0);
        if (two) f1 = textureLod(sampler2D(fx1, linear_clamp), uv, 0.0);
    } else {
        const ivec2 q00 = clamp(p, pc.bounds_i.xy, pc.bounds_i.zw);
        const ivec2 q10 = clamp(p + ivec2(step_i.x, 0), pc.bounds_i.xy, pc.bounds_i.zw);
        const ivec2 q01 = clamp(p + ivec2(0, step_i.y), pc.bounds_i.xy, pc.bounds_i.zw);
        const ivec2 q11 = clamp(p + step_i, pc.bounds_i.xy, pc.bounds_i.zw);
        const float z00 = depth_proxy(texelFetch(sampler2D(depth_tex, linear_clamp), q00, 0).r, rev);
        const float z10 = depth_proxy(texelFetch(sampler2D(depth_tex, linear_clamp), q10, 0).r, rev);
        const float z01 = depth_proxy(texelFetch(sampler2D(depth_tex, linear_clamp), q01, 0).r, rev);
        const float z11 = depth_proxy(texelFetch(sampler2D(depth_tex, linear_clamp), q11, 0).r, rev);
        const float w00 = 0.5625;
        const float w10 = 0.1875 * depth_weight(z00, z10);
        const float w01 = 0.1875 * depth_weight(z00, z01);
        const float w11 = 0.0625 * depth_weight(z00, z11);
        const float inv_w = 1.0 / (w00 + w10 + w01 + w11);
        f0 = (texelFetch(sampler2D(fx0, linear_clamp), q00, 0) * w00 +
              texelFetch(sampler2D(fx0, linear_clamp), q10, 0) * w10 +
              texelFetch(sampler2D(fx0, linear_clamp), q01, 0) * w01 +
              texelFetch(sampler2D(fx0, linear_clamp), q11, 0) * w11) * inv_w;
        if (two) {
            f1 = (texelFetch(sampler2D(fx1, linear_clamp), q00, 0) * w00 +
                  texelFetch(sampler2D(fx1, linear_clamp), q10, 0) * w10 +
                  texelFetch(sampler2D(fx1, linear_clamp), q01, 0) * w01 +
                  texelFetch(sampler2D(fx1, linear_clamp), q11, 0) * w11) * inv_w;
        }
    }

    f0.a = clamp(f0.a, 0.0, 1.0);
    if (two) f1.a = clamp(f1.a, 0.0, 1.0);
    if (empty_sample(f0) && (!two || empty_sample(f1))) discard;
    out0 = f0;
    out1 = f1;
}
