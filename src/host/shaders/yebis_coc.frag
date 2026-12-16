#version 450
#include "yebis.glsl"

// ccbf44a6 + the alpha export of fbe7c4b6.
void main() {
    vec3 scene = textureLod(sampler2D(image0, s0), uv.xy, 0).rgb;
    float depth = textureLod(sampler2D(image1, s1), uv.xy, 0).r;
    vec2 lensUV = vec2(fma(depth, a.x, a.y), a.z);
    float lens = textureLod(sampler2D(image2, s2), lensUV, 0).r;
    color = exportHalf(vec4(max(scene, vec3(0)), fma(lens, a.w, b.x)));
}
