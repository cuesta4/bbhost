// The unused vertex_formats region of the pixel stage's StageParams.
layout(std140, set=1, binding=0) uniform Params {
    layout(offset=288) vec4 a;
    vec4 b;
};
layout(set=1, binding=16) uniform texture2D image0;
layout(set=1, binding=17) uniform texture2D image1;
layout(set=1, binding=18) uniform texture2D image2;
layout(set=1, binding=48) uniform sampler s0;
layout(set=1, binding=49) uniform sampler s1;
layout(set=1, binding=50) uniform sampler s2;
layout(location=0) in vec4 uv;
layout(location=0) out vec4 color;

// Match gcn::emit_rtz_half on the original compressed exports.
vec4 exportHalf(vec4 v) {
    uvec4 bits = floatBitsToUint(v);
    uvec4 mag = bits & 0x7fffffffu;
    uvec4 finite = min(mag, 0x477fe000u) & 0xffffe000u;
    return uintBitsToFloat((bits & 0x80000000u) | mix(finite, mag, greaterThanEqual(mag, uvec4(0x7f800000u))));
}
