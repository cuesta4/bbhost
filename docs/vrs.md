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
- **Unified Over + Additive accumulation:** both Over and Additive draws accumulate
  in the same premultiplied `RGBA16F` field without splitting the batch.
- **Depth-aware 1x1 resolve (`particle_resolve.frag`):** uses a single quarter-texel
  bilinear tap on smooth depth and switches to a 4-tap depth-weighted joint bilateral
  upsample (with hard cutoff across >2.5% relative depth discontinuities) across depth
  silhouettes so fog and smoke do not bleed over characters or foliage. Writes **RGB
  only** (`colorWriteMask = RGB`) to leave scene alpha untouched.
- **2x2 farthest-depth copy (`depth_coarse.comp`) & sampler LOD fix:** once per
  depth-snapshot write, a compute pass writes each 2x2 block's farthest depth to all 4
  pixels of a private `R32_SFLOAT` copy and binds it in place of the scene depth
  snapshot for 2x2 soft-particle draws. That prevents shared linear samplers
  (`g_ClampLinearSampler` used for both sprite color and scene depth) from averaging
  foreground character/foliage depth into background fog blocks and punching 2x2 holes,
  while allowing `-1.0` mip LOD bias on sprite samplers (including shared sprite+depth
  samplers) to counter doubled 2x2 implicit-LOD derivatives.
- **Diagnostics:** logs `gpu: particle VRS (...)` at the first batch, after 100
  batches, and on exit — including `revZ`, coarse-depth build/read counts, fallback
  count, and skipped non-identity scene-alpha writes.
