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
  depth/stencil writers, alpha-to-coverage, and unsupported blend modes stay at 1x1.
- **Unified Over + Additive accumulation:** both Over and Additive draws accumulate
  in the same premultiplied `RGBA16F` field without splitting the batch.
- **Depth-aware 1x1 resolve (`particle_resolve.frag`):** uses a single quarter-texel
  bilinear tap on smooth depth and switches to a 4-tap depth-weighted joint bilateral
  upsample across depth silhouettes so smoke does not bleed over characters or
  foliage. Writes **RGB only** (`colorWriteMask = RGB`) to leave scene alpha untouched.
- **Sampler fixes under 2x2:** sprite atlases get a `-1.0` mip LOD bias to counter
  doubled implicit-LOD derivatives; soft-particle depth snapshot reads use hardware
  `VK_SAMPLER_REDUCTION_MODE_MIN`/`MAX` (farthest depth in the 2x2 block) when
  `samplerFilterMinmax` is supported.
- **Diagnostics:** logs `gpu: particle VRS (...)` at the first batch, after 100
  batches, and on exit — including how many eligible draws had non-identity scene
  alpha writes skipped, to verify whether RGB-only resolve needs adjustment.
