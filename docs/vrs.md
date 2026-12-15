# 2x2 shading (VRS)

Measured on an RTX 3060 at 3840x2160.

| Use | Switch | Default | Status |
|---|---|---|---|
| Two full-size lighting passes | `BBHOST_LIGHTING_VRS=1` | off | ~0.8 ms gain, visibly worse image (deferred to Tier 2 attachment VRS) |
| Particle draws | `BBHOST_PARTICLE_VRS=0` turns it off | on | ~1.6 ms raw gain; now rendered through filtered 2x2 -> 1x1 RGB-only resolve |

## Filtered particle VRS (`host/particle_vrs.cpp`)

Eligible particle draws (shader objects, blended Over or Additive, no `discard` or
depth/stencil writes, single-layer scene + optional glow) render at 2x2 into
private full-size `RGBA16F` scratch fields while keeping 1x1 hardware depth
testing against the scene depth:

- **Strict gating:** alpha-tested cutouts (`OpKill` / `OpDemoteToHelperInvocation`),
  depth/stencil writers, alpha-to-coverage, refraction/distortion draws that sample a
  full-size scene color copy, and unsupported blend modes stay at 1x1.
- **Unified Over + Additive accumulation & optimal layouts:** both Over and Additive
  draws accumulate in the same premultiplied `RGBA16F` field (kept in
  `COLOR_ATTACHMENT_OPTIMAL` -> `SHADER_READ_ONLY_OPTIMAL` for GPU fast-clear and DCC
  compression). Soft-particle ribbons/trails that bind the depth snapshot also join an
  already-open fx batch instead of splitting it.
- **Depth-aware 1x1 resolve (`particle_resolve.frag`):** samples the `fx` field first
  so untouched pixels hit DCC zero-clear and `discard` immediately without reading
  `depth_tex`. On covered pixels, uses the quarter-texel bilinear tap on smooth depth
  and reuses the `textureGather` depth quad for a 4-tap joint bilateral upsample (hard
  cutoff >2.5% relative depth) across silhouettes. Writes **RGB only**
  (`colorWriteMask = RGB`) to leave scene alpha untouched.
- **Half-res 2x2 farthest-depth copy (`depth_coarse.comp`) & sampler LOD fix:** once
  per depth-snapshot write, a single `textureGather` compute pass writes each 2x2
  block's farthest depth into a `W/2 x H/2` `R32_SFLOAT` copy (whose texel centers
  land on the exact 2x2 VRS block centers) and binds it in place of the scene depth
  snapshot for 2x2 soft-particle draws. That prevents shared linear samplers
  (`g_ClampLinearSampler` used for both sprite color and scene depth) from averaging
  foreground character/foliage depth into background fog blocks, cuts coarse-depth
  VRAM and cache footprint by 4x, and allows `-1.0` mip LOD bias on sprite samplers.
- **Diagnostics:** logs `gpu: particle VRS (...)` at the first batch, after 100
  batches, and on exit — including `revZ`, coarse-depth build/read counts, fallback
  count, and skipped non-identity scene-alpha writes.
