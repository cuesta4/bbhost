#version 450
#include "yebis.glsl"

// 4eb5a42f's bright pass on every source texel the output pixel covers,
// averaged by coverage. Thresholding one filtered sample made a small light's
// glare flicker as it crossed the coarser grid.
vec4 bright(vec4 x) {
    vec3 c = x.rgb * a.xyz;
    float l = fma(c.r, 1.0 / 3.0, fma(c.g, 1.0 / 3.0, c.b * (1.0 / 3.0)));
    float t = max(l - a.w, 0.0);
    float k = t + sqrt(fma(t, t + b.w, 1.0)) - 1.0;
    return vec4(clamp(c / (l + 2.384185791015625e-7) * k * b.xyz, 0.0, 64000.0), x.a);
}

void main() {
    vec2 size = vec2(textureSize(sampler2D(image0, s0), 0));
    vec2 p = uv.xy * size, r = max(0.5 * fwidth(uv.xy) * size, vec2(1e-3));
    vec2 lo = p - r, hi = p + r;
    ivec2 i0 = ivec2(floor(lo)), i1 = min(ivec2(ceil(hi)) - 1, i0 + 7), top = ivec2(size) - 1;
    vec4 sum = vec4(0);
    float area = 0.0;
    for (int y = i0.y; y <= i1.y; ++y) {
        float wy = min(hi.y, float(y + 1)) - max(lo.y, float(y));
        for (int x = i0.x; x <= i1.x; ++x) {
            float w = wy * (min(hi.x, float(x + 1)) - max(lo.x, float(x)));
            sum += w * bright(texelFetch(sampler2D(image0, s0), clamp(ivec2(x, y), ivec2(0), top), 0));
            area += w;
        }
    }
    color = exportHalf(sum / area);
}
