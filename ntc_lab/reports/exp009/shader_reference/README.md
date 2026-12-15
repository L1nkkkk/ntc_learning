# EXP-009 Shader Reference

Files:
- fntc_g2_sca.hlsl: HLSL reference for B0/B1 dual texture, D1_Bias, G2 Original, G2 Scalar, G2-SCA4, G2-SCA8, G2-PerGroup8, G2-Full, G2-SharedGain.
- fntc_g2_sca.glsl: GLSL 450 reference for the same architecture family.
- g2_sca_benchmark_webgl2.html: mobile-capable WebGL2 fragment shader benchmark harness (uncompressed RGBA8 feature texture; GPU timer via EXT_disjoint_timer_query_webgl2 when available).

Key runtime contract:
- All mip sampling uses explicit LOD (SampleLevel / textureLod). Do NOT use implicit trilinear Sample() for grouped architectures because it mixes odd/even physical mip roles.
- Group mapping: X_k = concat(G_{2k}, G_{2k+1}).
- Even LOD 2k: T = W X_k + b. Odd LOD 2k+1: T = W (s odot X_k) + b.
- Intra-group continuous (lambda=2k+t): scaleA = mad(t, deltaScaleA, 1); scaleB = mad(t, deltaScaleB, 1); A*=scaleA; B*=scaleB; one Affine Decoder.
- Cross-group continuous (lambda=2k+1+t): Z = (1-t)(s odot X_k) + t X_{k+1}; one Affine Decoder.
- Clamp[0,1] and Normal normalize are applied only after the Affine Decoder.
- UNORM feature read: if trained coords are z=q/256-255/512 and GPU read is r=q/255, then z=(r-0.5)*255/256. Apply channel modulation after centering; do not absorb scale-dependent offsets into a fixed bias.
- Boundary at 1x1 tail: clamp_last (default in EXP-009) or zero; both are documented in code.

Measurement boundary:
- HLSL/GLSL shaders are reference implementations (not compiled against a production engine here).
- Local RTX 5060 has no native hardware ASTC TMU (textureCompressionASTC_LDR=false); native mobile ASTC hardware timing is UNMEASURED.
- task6_benchmark.csv is PyTorch CUDA uncompressed feature-grid timing, NOT native ASTC TMU timing.
