#version 450
#include "yebis.glsl"
layout(location=1) in vec4 blurUV;

// Both composite variants, followed by the alpha export of bf368417.
void main() {
    vec4 sharp = textureLod(sampler2D(image0, s0), uv.xy, 0);
    vec3 blur = textureLod(sampler2D(image1, s1), blurUV.xy, 0).rgb;
    float depth = textureLod(sampler2D(image2, s2), uv.xy + b.xy, 0).r;
    float t = fma(sharp.a, a.x, a.y);
    vec3 rgb = b.z > 0 ? fma(vec3(clamp(2 - t, 0, 1)), sharp.rgb - blur, blur)
                       : fma(vec3(clamp(t, 0, 1)), blur - sharp.rgb, sharp.rgb);
    color = exportHalf(vec4(rgb, fma(depth, a.z, a.w)));
}
