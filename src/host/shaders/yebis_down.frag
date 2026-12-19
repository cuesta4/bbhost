#version 450
#include "yebis.glsl"
// 4b766f62's 2:1 reduction of a glare level. Its one bilinear tap is a 2x2 box,
// and the coarse levels it made let a light's energy hop between their texels as
// the light moved: the wide glow pulsed. Jimenez's 13 taps (five 2x2 boxes,
// weights summing to 1) keep the energy and hold it still.
vec4 tap(vec2 p) { return textureLod(sampler2D(image0, s0), p, 0.0); }
void main() {
    vec2 t = 1.0 / vec2(textureSize(sampler2D(image0, s0), 0)), p = uv.xy;
    vec4 c = tap(p) * 0.125;
    c += (tap(p + t * vec2(-1, -1)) + tap(p + t * vec2(1, -1)) + tap(p + t * vec2(-1, 1)) + tap(p + t * vec2(1, 1))) * 0.125;
    c += (tap(p + t * vec2(-2, 0)) + tap(p + t * vec2(2, 0)) + tap(p + t * vec2(0, -2)) + tap(p + t * vec2(0, 2))) * 0.0625;
    c += (tap(p + t * vec2(-2, -2)) + tap(p + t * vec2(2, -2)) + tap(p + t * vec2(-2, 2)) + tap(p + t * vec2(2, 2))) * 0.03125;
    color = exportHalf(c * a);
}
