/* EXP-004 Interactive FNTC Dataflow & Staged Compression Textbook Engine
 * Driven strictly by real exported PyTorch & official ARM astcenc v5.3.0 artifacts (`fntc_data.json`).
 * Computes exact texel-center circular repeat bilinear sampling, 8->C GEMV, Hard-Swish,
 * Method A (decode-then-filter) vs Method B (filter-latent-then-decode), and backprop in pure JS.
 */
(function (rootScope) {
  "use strict";

  // -------------------- Exact Mathematical Kernel (Verified vs PyTorch) --------------------
  function decodeF32(b64) {
    let u8;
    if (typeof atob === "function") {
      const bin = atob(b64);
      u8 = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    } else {
      u8 = Uint8Array.from(Buffer.from(b64, "base64"));
    }
    const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const out = new Float32Array(u8.byteLength / 4);
    for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }

  function applyActivation(x, name) {
    if (name === "affine") return x;
    if (name === "leaky_relu") return x >= 0 ? x : 0.01 * x;
    if (name === "hard_gelu") {
      const g = Math.min(1.0, Math.max(0.0, (x + 1.5) / 3.0));
      return x * g;
    }
    // Default hard_swish: x * clamp(x + 3, 0, 6) / 6
    const s = Math.min(6.0, Math.max(0.0, x + 3.0)) / 6.0;
    return x * s;
  }

  function applyActivationDeriv(x, name) {
    if (name === "affine") return 1.0;
    if (name === "leaky_relu") return x >= 0 ? 1.0 : 0.01;
    if (name === "hard_gelu") {
      if (x <= -1.5) return 0.0;
      if (x >= 1.5) return 1.0;
      return (2.0 * x + 1.5) / 3.0;
    }
    if (x <= -3.0) return 0.0;
    if (x >= 3.0) return 1.0;
    return (2.0 * x + 3.0) / 6.0;
  }

  function samplePatchBilinear(patchData, patchH, patchW, ch, fullResH, fullResW, u, v) {
    const uw = ((u % 1.0) + 1.0) % 1.0;
    const vw = ((v % 1.0) + 1.0) % 1.0;
    const posX = uw * fullResW - 0.5;
    const posY = vw * fullResH - 0.5;
    const ix0 = Math.floor(posX);
    const iy0 = Math.floor(posY);
    const fx = posX - ix0;
    const fy = posY - iy0;
    const x0 = Math.max(0, Math.min(patchW - 2, ((ix0 % fullResW) + fullResW) % fullResW));
    const y0 = Math.max(0, Math.min(patchH - 2, ((iy0 % fullResH) + fullResH) % fullResH));
    const x1 = x0 + 1;
    const y1 = y0 + 1;

    const w00 = (1 - fx) * (1 - fy);
    const w10 = fx * (1 - fy);
    const w01 = (1 - fx) * fy;
    const w11 = fx * fy;

    function getVec(iy, ix) {
      const off = (iy * patchW + ix) * ch;
      const arr = new Float64Array(ch);
      for (let k = 0; k < ch; k++) arr[k] = patchData[off + k];
      return arr;
    }
    const v00 = getVec(y0, x0);
    const v10 = getVec(y0, x1);
    const v01 = getVec(y1, x0);
    const v11 = getVec(y1, x1);
    const z = new Float64Array(ch);
    for (let k = 0; k < ch; k++) {
      z[k] = w00 * v00[k] + w10 * v10[k] + w01 * v01[k] + w11 * v11[k];
    }
    return {
      posX, posY, x0, y0, x1, y1, fx, fy,
      weights: { w00, w10, w01, w11 },
      corners: { v00, v10, v01, v11 },
      z
    };
  }

  function decodeLatent8(z8, W, b, activation = "hard_swish") {
    const outDim = b.length;
    const h = new Float64Array(outDim);
    const raw = new Float64Array(outDim);
    const clamped = new Float64Array(outDim);
    const contrib = [];
    for (let i = 0; i < outDim; i++) {
      let acc = b[i];
      const rowC = [];
      const rowW = W[i];
      for (let j = 0; j < 8; j++) {
        const term = rowW[j] * z8[j];
        rowC.push(term);
        acc += term;
      }
      contrib.push(rowC);
      h[i] = acc;
      raw[i] = applyActivation(acc, activation);
      clamped[i] = Math.min(1.0, Math.max(0.0, raw[i]));
    }
    return { h, raw, clamped, contrib };
  }

  function forwardAndCompareFilterOrder(g0Patch, g1Patch, fullRes0, fullRes1, W, b, u, v, activation = "hard_swish") {
    const p0H = fullRes0 === 512 ? 65 : 65;
    const p1H = fullRes1 === 512 ? 65 : 33;
    const s0 = samplePatchBilinear(g0Patch, 65, 65, 4, fullRes0, fullRes0, u, v);
    const s1 = samplePatchBilinear(g1Patch, p1H, p1H, 4, fullRes1, fullRes1, u, v);
    const z8 = new Float64Array(8);
    for (let k = 0; k < 4; k++) {
      z8[k] = s0.z[k];
      z8[4 + k] = s1.z[k];
    }
    // Method B: Hardware-equivalent filter latent first, then single decode
    const methodB = decodeLatent8(z8, W, b, activation);

    // Method A: Decode the 4 native base texel centers around UV at fullRes0, then bilinear blend outputs
    const uw = ((u % 1.0) + 1.0) % 1.0;
    const vw = ((v % 1.0) + 1.0) % 1.0;
    const posX = uw * fullRes0 - 0.5;
    const posY = vw * fullRes0 - 0.5;
    const x0 = Math.max(0, Math.min(63, Math.floor(posX)));
    const y0 = Math.max(0, Math.min(63, Math.floor(posY)));
    const fx = posX - Math.floor(posX);
    const fy = posY - Math.floor(posY);
    const weights = [
      (1 - fx) * (1 - fy),
      fx * (1 - fy),
      (1 - fx) * fy,
      fx * fy
    ];
    const cornerCoords = [
      [x0, y0], [x0 + 1, y0], [x0, y0 + 1], [x0 + 1, y0 + 1]
    ];
    const outDim = b.length;
    const methodA_clamped = new Float64Array(outDim);
    for (let cIdx = 0; cIdx < 4; cIdx++) {
      const [cx, cy] = cornerCoords[cIdx];
      const uc = (cx + 0.5) / fullRes0;
      const vc = (cy + 0.5) / fullRes0;
      const cs0 = samplePatchBilinear(g0Patch, 65, 65, 4, fullRes0, fullRes0, uc, vc);
      const cs1 = samplePatchBilinear(g1Patch, p1H, p1H, 4, fullRes1, fullRes1, uc, vc);
      const cz8 = new Float64Array(8);
      for (let k = 0; k < 4; k++) { cz8[k] = cs0.z[k]; cz8[4 + k] = cs1.z[k]; }
      const dec = decodeLatent8(cz8, W, b, activation);
      for (let i = 0; i < outDim; i++) {
        methodA_clamped[i] += weights[cIdx] * dec.clamped[i];
      }
    }
    return { s0, s1, z8, methodB, methodA_clamped };
  }

  rootScope.__FNTC_MATH__ = {
    decodeF32,
    applyActivation,
    applyActivationDeriv,
    samplePatchBilinear,
    decodeLatent8,
    forwardAndCompareFilterOrder
  };

  if (typeof document === "undefined") return;

  // -------------------- UI Controller --------------------
  const PIPELINE_NODES = [
    {
      id: "pbr", step: "1", title: "PBR Textures", sub: "9/10 ch Native",
      kind: "real",
      eq: "T(u,v) = [Albedo_sRGB(3), Normal_GL(3), Rough(1), AO(1), Height(1)]",
      body: "复用 EXP-003 真实 CC0 PBR 材质，严格选取原生完整 9 通道与 10 通道金属材质，不人为补零制造假联合增益。"
    },
    {
      id: "grid", step: "2", title: "Feature Textures", sub: "2 × RGBA8 Grids",
      kind: "real",
      eq: "Quality: (H,W,4)+(H,W,4)  |  Performance: (H,W,4)+(H/2,W/2,4)",
      body: "砍掉多层金字塔与三角波位置编码，压缩为两张标准 4 通道纹理：Grid 0 全分辨率承载高频细节，Grid 1 在 Performance 下减半分辨率以节省 37.5% 存储。"
    },
    {
      id: "bilinear", step: "3", title: "Bilinear Sampling", sub: "Wrap Repeat",
      kind: "real",
      eq: "pos = mod(uv, 1)·R − 0.5,  z_k = ∑ w_ab G_k[x_a, y_b]",
      body: "采用 texel-center circular repeat（等价 align_corners=False + Wrap 寻址），与 GPU TMU 硬件双线性插值公式严格对齐。"
    },
    {
      id: "latent", step: "4", title: "8D Latent Vector", sub: "z ∈ [-0.498, 0.5]⁸",
      kind: "real",
      eq: "z = [z_0..z_3 (Grid 0), z_4..z_7 (Grid 1)] ∈ R⁸",
      body: "两张纹理采样结果直接拼成 8 维线性数值向量，无任何物理通道硬绑定。训练期通过 STE 量化 + 余弦退火噪声将其约束到 256 个均匀格点。"
    },
    {
      id: "decoder", step: "5", title: "8→9 Decoder + Hard-Swish", sub: "81 params / 72 MACs",
      kind: "real",
      eq: "h = W·z + b,  ŷ = clamp(h · clamp(h + 3, 0, 6) / 6, 0, 1)",
      body: "单层 8×9 矩阵乘法仅 72 MACs/texel + Hard-Swish 无超越函数激活（1 条 MAD 指令 + 截断），消除移动端 MLP 推理瓶颈。"
    },
    {
      id: "loss", step: "6", title: "Loss & Backprop", sub: "STE + Wrap Tie",
      kind: "real",
      eq: "L = mean((ŷ_ste − y)²),  ∂L/∂G[corner] += w_ab · ∂L/∂z",
      body: "端到端反向传播同时优化 8×9 矩阵与两张特征纹理；输出侧用 STE [0,1] 截断避免 Hard-Swish 负下冲死区，每 16 步约束 Wrap 接缝。"
    },
    {
      id: "rgba8", step: "7", title: "RGBA8 Quantize", sub: "step = 1/256",
      kind: "real",
      eq: "u8 = round((x + 255/512)·256),  x̂ = u8/256 − 255/512",
      body: "阶段 2：将 FP32 网格双射量化为标准 R8G8B8A8_UNORM 纹理落盘。实测 QAT 训练后 RGBA8 相比 FP32 仅损失 < 0.2 dB！"
    },
    {
      id: "astc", step: "8", title: "ASTC Compression", sub: "4×4 / 6×6 / 8×8 (-cl)",
      kind: "real",
      eq: "astcenc -cl (Linear LDR)  →  .astc (16B/block)  →  astcenc -dl",
      body: "阶段 3–5：调用 ARM 官方 astcenc v5.3.0 线性模式 (-cl) 块压缩。未做 ASTC 感知训练时，高对比度特征网格在块压缩下产生显著额外失真（~11–14 dB）。"
    },
    {
      id: "sampling", step: "9", title: "Sampling & Mipmap", sub: "Software Ref Sim",
      kind: "sim",
      eq: "Method A (Decode→Filter)  vs  Method B (Filter Latent→Decode)",
      body: "【软件参考模拟】本机 RTX 5060 不支持硬件 ASTC_LDR 采样；通过软件参考实现对比：先解码再过滤 vs 硬件等价先过滤潜在特征再解码，验证非线性与 Mip 偏差。"
    },
    {
      id: "recon", step: "10", title: "Material Recon", sub: "PSNR/SSIM/Normal°",
      kind: "real",
      eq: "Rate-Distortion: FNTC vs Direct ASTC (packed/per-map) vs EXP-003",
      body: "从磁盘实际导出的资产字节彻底重新加载解码并评估分属性指标与总字节开销，生成公平统一口径的 Rate-Distortion 对比。"
    }
  ];

  let DATA = null;
  const state = {
    arch: "fntc",          // fntc | ntc_compare
    material: "stone_paving070",
    preset: "quality",     // quality | performance
    ckpt: "3500",
    stage: "astc6x6",      // fp32 | rgba8 | astc4x4 | astc6x6 | astc8x8
    astcBlock: "6x6",      // 4x4 | 6x6 | 8x8
    filterOrder: "method_b", // method_b | method_a
    mipLevel: 0,           // 0..4
    pxX: 24.4,             // sub-texel coordinate inside [1..62] of real 512x512 top-left patch
    pxY: 18.7,
    activeNode: "decoder",
    gemvCh: 0,
    hswishProbeX: -0.8,
    mapVis: "albedo"
  };

  function el(id) { return document.getElementById(id); }

  function renderPipelineStrip() {
    const strip = el("pipeNodes");
    if (!strip) return;
    strip.innerHTML = "";
    PIPELINE_NODES.forEach((n, idx) => {
      if (idx > 0) {
        const arr = document.createElement("span");
        arr.className = "pipe-arr";
        arr.textContent = "→";
        strip.appendChild(arr);
      }
      const btn = document.createElement("button");
      btn.className = "pipe-node" + (state.activeNode === n.id ? " on" : "");
      const badge = n.kind === "sim"
        ? '<span class="tag-sim">软件模拟</span>'
        : '<span class="tag-real">实测</span>';
      btn.innerHTML =
        `<div class="pn-top"><span class="pn-s">${n.step}</span><b>${n.title}</b>${badge}</div>` +
        `<div class="pn-sub">${n.sub}</div>`;
      btn.onclick = () => { state.activeNode = n.id; renderPipelineStrip(); };
      strip.appendChild(btn);
    });
    const cur = PIPELINE_NODES.find((x) => x.id === state.activeNode) || PIPELINE_NODES[0];
    el("tdTitle").textContent = `Step ${cur.step} · ${cur.title}`;
    el("tdTag").textContent = cur.kind === "sim" ? "【软件参考模拟 · 无硬件 ASTC TMU】" : "【真实导出实验数据驱动】";
    el("tdTag").className = cur.kind === "sim" ? "badge sim" : "badge real";
    el("tdEq").textContent = cur.eq;
    el("tdBody").textContent = cur.body;
  }

  function getActiveRecords() {
    const mat = DATA.materials[state.material];
    const pr = mat.presets[state.preset];
    // For early checkpoints (0, 350, 1400), available stages are fp32, rgba8, astc6x6
    let ckptObj = pr.checkpoints[state.ckpt] || pr.checkpoints[String(Object.keys(pr.checkpoints).pop())];
    let stg = state.stage;
    if (!ckptObj.stages[stg]) {
      stg = stg.startsWith("astc") ? "astc6x6" : "fp32";
    }
    return { mat, pr, ckptObj, stageKey: stg, stageObj: ckptObj.stages[stg] };
  }

  function renderTopBannerAndArchCompare() {
    const { mat, pr, ckptObj, stageKey, stageObj } = getActiveRecords();
    const m = stageObj.metrics;
    el("kpiBpp").textContent = `${m.bpp_package.toFixed(2)} bpp`;
    el("kpiRatio").textContent = `${m.compression_ratio_package.toFixed(2)}×`;
    el("kpiPsnr").textContent = `${m.channel_weighted_psnr.toFixed(2)} dB`;
    el("kpiNormal").textContent = `${m.normal_ang_mean_deg.toFixed(2)}° / ${m.normal_ang_p95_deg.toFixed(2)}°`;
    el("kpiLatentMse").textContent = m.latent_mse > 0 ? m.latent_mse.toExponential(2) : "0 (FP32)";

    // Arch comparison drawer (NTC Model D vs FNTC)
    const archBox = el("archCompareBox");
    if (!archBox) return;
    const modelDRows = (DATA.task5_rd_summary || []).filter(
      (r) => r.size === 512 && r.method_family === "exp003_model_d"
    );
    const md8 = modelDRows.find((r) => r.block_or_stage === "fp32_b8");
    const fntcSummary = (DATA.task5_rd_summary || []).filter(
      (r) => r.size === 512 && r.method_family === `fntc_${state.preset}` && r.block_or_stage === state.astcBlock
    )[0];

    if (state.arch === "ntc_compare") {
      archBox.style.display = "grid";
      archBox.innerHTML = `
        <div class="arch-card">
          <h4>EXP-003 NTC Model D (参考教学基线)</h4>
          <ul>
            <li><b>网格</b>：3 级多分辨率 FP32 网格（例如 32²/64²/128² × 2ch）</li>
            <li><b>位置编码</b>：无（原版 RTXNTC 为 12D 三角波编码）</li>
            <li><b>解码器</b>：<code>6 → 66 → 66 → 9</code> 2 隐藏层 ReLU MLP（~9,400 参数）</li>
            <li><b>单纹素计算量</b>：~10,758 MACs / texel</li>
            <li><b>512² @ 8 bpp 均值</b>：<code>${md8 ? md8.bpp_total_mean.toFixed(2) : "8.00"} bpp</code> → <b>${md8 ? md8.channel_weighted_psnr_mean.toFixed(2) : "--"} dB</b>（法线 ${md8 ? md8.normal_ang_mean_deg_mean.toFixed(2) : "--"}°）</li>
          </ul>
        </div>
        <div class="arch-card hl">
          <h4>EXP-004 FNTC (${state.preset.toUpperCase()} + ${state.astcBlock})</h4>
          <ul>
            <li><b>网格</b>：2 张标准 4 通道纹理（<code>${pr.grid0_shape.slice(0,2).join("×")}</code> + <code>${pr.grid1_shape.slice(0,2).join("×")}</code>）</li>
            <li><b>位置编码</b>：0 维（完全移除 PE）</li>
            <li><b>解码器</b>：<code>8 → ${mat.channels}</code> 单层矩阵 + Hard-Swish（<b>${mat.channels * 9} 参数</b>）</li>
            <li><b>单纹素计算量</b>：<b>${8 * mat.channels} MACs</b> / texel（解码计算缩减 >130×）</li>
            <li><b>512² @ ${state.astcBlock} 均值</b>：<code>${fntcSummary ? fntcSummary.bpp_total_mean.toFixed(2) : m.bpp_package.toFixed(2)} bpp</code> → <b>${fntcSummary ? fntcSummary.channel_weighted_psnr_mean.toFixed(2) : m.channel_weighted_psnr.toFixed(2)} dB</b>（法线 ${fntcSummary ? fntcSummary.normal_ang_mean_deg_mean.toFixed(2) : m.normal_ang_mean_deg.toFixed(2)}°）</li>
          </ul>
        </div>`;
    } else {
      archBox.style.display = "none";
    }
  }

  function renderStorageBreakdown() {
    const { mat, stageObj } = getActiveRecords();
    const m = stageObj.metrics;
    const total = Math.max(1, m.total_package_bytes);
    const pFeat = (100 * m.feature_container_bytes) / total;
    const pDec = (100 * m.decoder_file_bytes) / total;
    const pMeta = (100 * m.metadata_bytes) / total;
    el("storageBreakdown").innerHTML = `
      <div class="sb-bar">
        <span style="width:${pFeat.toFixed(2)}%;background:#4C72B0" title="Feature Textures"></span>
        <span style="width:${Math.max(1, pDec).toFixed(2)}%;background:#55A868" title="Decoder .npz"></span>
        <span style="width:${Math.max(1, pMeta).toFixed(2)}%;background:#ffb454" title="Metadata"></span>
      </div>
      <div class="sb-legend mono">
        <span><i style="background:#4C72B0"></i>Feature Texture: <b>${m.feature_container_bytes.toLocaleString()} B</b> (${pFeat.toFixed(2)}%, payload ${m.feature_payload_bytes.toLocaleString()} B)</span>
        <span><i style="background:#55A868"></i>Decoder (.npz): <b>${m.decoder_file_bytes} B</b> (raw ${m.decoder_payload_bytes} B)</span>
        <span><i style="background:#ffb454"></i>Metadata: <b>${m.metadata_bytes} B</b></span>
        <span>Raw U8 (${mat.size}²×${mat.channels}): <b>${m.raw_uncompressed_bytes.toLocaleString()} B</b> → 总包 <b>${m.total_package_bytes.toLocaleString()} B</b> (<b>${m.bpp_package.toFixed(3)} bpp</b>, ${m.compression_ratio_package.toFixed(2)}×)</span>
      </div>`;
  }

  function renderTextureAndLatentInteractive() {
    const { mat, pr, ckptObj, stageKey, stageObj } = getActiveRecords();
    const sz = mat.size; // 512
    const u = (state.pxX + 0.5) / sz;
    const v = (state.pxY + 0.5) / sz;

    // Decode binary patches
    if (!stageObj._g0) stageObj._g0 = decodeF32(stageObj.g0_patch65_f32_b64);
    if (!stageObj._g1) stageObj._g1 = decodeF32(stageObj.g1_patch_f32_b64);
    if (!mat._gt65) mat._gt65 = decodeF32(mat.gt_patch65_f32_b64);

    // Also compute FP32 baseline at exact same UV to show FP32 -> RGBA8 -> ASTC drift!
    const fp32Stage = ckptObj.stages.fp32;
    if (!fp32Stage._g0) fp32Stage._g0 = decodeF32(fp32Stage.g0_patch65_f32_b64);
    if (!fp32Stage._g1) fp32Stage._g1 = decodeF32(fp32Stage.g1_patch_f32_b64);

    const res0 = pr.grid0_shape[0];
    const res1 = pr.grid1_shape[0];
    const res_fp = forwardAndCompareFilterOrder(
      fp32Stage._g0, fp32Stage._g1, res0, res1, ckptObj.decoder_W, ckptObj.decoder_b, u, v, "hard_swish"
    );
    const res_cur = forwardAndCompareFilterOrder(
      stageObj._g0, stageObj._g1, res0, res1, ckptObj.decoder_W, ckptObj.decoder_b, u, v, "hard_swish"
    );
    const gtSamp = samplePatchBilinear(mat._gt65, 65, 65, mat.channels, sz, sz, u, v).z;

    // Update previews (gracefully fall back to albedo if current material lacks e.g. metallic)
    const mv = mat.gt_urls[state.mapVis] ? state.mapVis : "albedo";
    el("imgGtMap").src = mat.gt_urls[mv];
    el("imgReconMap").src = stageObj.map_urls[mv];
    el("imgDirectAstc").src = mat.direct_astc6x6.map_urls[mv];
    el("imgGrid0Rgb").src = stageObj.grid_preview_urls.grid0_rgb;
    el("imgGrid0A").src = stageObj.grid_preview_urls.grid0_a;
    el("imgGrid1Rgb").src = stageObj.grid_preview_urls.grid1_rgb;
    el("imgGrid1A").src = stageObj.grid_preview_urls.grid1_a;

    el("uvReadout").textContent = `Patch px=(${state.pxX.toFixed(1)}, ${state.pxY.toFixed(1)}) / 512  →  UV=(${u.toFixed(5)}, ${v.toFixed(5)})`;

    // Draw zoomed 6x6 texel neighborhood for Grid 0 and Grid 1
    function drawZoomGrid(cvId, patchData, pSize, fullRes, trace) {
      const cv = el(cvId);
      if (!cv) return;
      const ctx = cv.getContext("2d");
      ctx.clearRect(0, 0, cv.width, cv.height);
      const startX = Math.max(0, Math.min(pSize - 6, trace.x0 - 2));
      const startY = Math.max(0, Math.min(pSize - 6, trace.y0 - 2));
      const cell = cv.width / 6;
      for (let dy = 0; dy < 6; dy++) {
        for (let dx = 0; dx < 6; dx++) {
          const ix = startX + dx, iy = startY + dy;
          const off = (iy * pSize + ix) * 4;
          const r = Math.min(255, Math.max(0, Math.round((patchData[off] + 0.5) * 255)));
          const g = Math.min(255, Math.max(0, Math.round((patchData[off + 1] + 0.5) * 255)));
          const b = Math.min(255, Math.max(0, Math.round((patchData[off + 2] + 0.5) * 255)));
          ctx.fillStyle = `rgb(${r},${g},${b})`;
          ctx.fillRect(dx * cell, dy * cell, cell - 1, cell - 1);
          const isC = (ix === trace.x0 || ix === trace.x1) && (iy === trace.y0 || iy === trace.y1);
          if (isC) {
            ctx.strokeStyle = "#ffb454";
            ctx.lineWidth = 2;
            ctx.strokeRect(dx * cell + 1, dy * cell + 1, cell - 3, cell - 3);
          }
        }
      }
      const sx = (trace.posX - startX + 0.5) * cell;
      const sy = (trace.posY - startY + 0.5) * cell;
      ctx.strokeStyle = "#00f0ff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx, sy, 4.5, 0, Math.PI * 2);
      ctx.stroke();
    }
    drawZoomGrid("cvGrid0Zoom", stageObj._g0, 65, res0, res_cur.s0);
    drawZoomGrid("cvGrid1Zoom", stageObj._g1, res1 === 512 ? 65 : 33, res1, res_cur.s1);

    el("grid0WeightsText").textContent =
      `Grid 0 (${res0}²): 4角(${res_cur.s0.x0},${res_cur.s0.y0})..(${res_cur.s0.x1},${res_cur.s0.y1}) | ` +
      `w=[${res_cur.s0.weights.w00.toFixed(3)}, ${res_cur.s0.weights.w10.toFixed(3)}, ${res_cur.s0.weights.w01.toFixed(3)}, ${res_cur.s0.weights.w11.toFixed(3)}]`;
    el("grid1WeightsText").textContent =
      `Grid 1 (${res1}²): 4角(${res_cur.s1.x0},${res_cur.s1.y0})..(${res_cur.s1.x1},${res_cur.s1.y1}) | ` +
      `w=[${res_cur.s1.weights.w00.toFixed(3)}, ${res_cur.s1.weights.w10.toFixed(3)}, ${res_cur.s1.weights.w01.toFixed(3)}, ${res_cur.s1.weights.w11.toFixed(3)}]`;

    // 8D Latent Vector comparison (Current Stage vs FP32)
    const latBox = el("latent8Box");
    latBox.innerHTML = "";
    for (let j = 0; j < 8; j++) {
      const val = res_cur.z8[j];
      const valFp = res_cur ? res_fp.z8[j] : val;
      const diff = val - valFp;
      const pct = Math.min(100, Math.max(0, ((val + 0.5) / 1.0) * 100));
      const row = document.createElement("div");
      row.className = "lat-row";
      row.innerHTML =
        `<span class="mono">z[${j}] (${j < 4 ? "G0" : "G1"}.${["R","G","B","A"][j % 4]})</span>` +
        `<div class="lat-bar"><i style="left:${Math.min(50, pct)}%;width:${Math.abs(pct - 50)}%;background:${val >= 0 ? "#4ec9a0" : "#f2777a"}"></i></div>` +
        `<span class="mono">${val >= 0 ? "+" : ""}${val.toFixed(4)} <small class="dim">(ΔFP32: ${diff >= 0 ? "+" : ""}${diff.toFixed(4)})</small></span>`;
      latBox.appendChild(row);
    }

    // GEMV 8 -> C Expansion for selected output channel
    const chTabs = el("gemvChTabs");
    chTabs.innerHTML = "";
    mat.channel_names.forEach((cname, i) => {
      const b = document.createElement("button");
      b.className = "chip" + (state.gemvCh === i ? " on" : "");
      b.textContent = cname;
      b.onclick = () => { state.gemvCh = i; renderTextureAndLatentInteractive(); };
      chTabs.appendChild(b);
    });
    const ci = Math.min(state.gemvCh, mat.channels - 1);
    const contribs = res_cur.methodB.contrib[ci];
    const bias = ckptObj.decoder_b[ci];
    const hVal = res_cur.methodB.h[ci];
    const yRaw = res_cur.methodB.raw[ci];
    const yClamp = res_cur.methodB.clamped[ci];
    const maxAbsTerm = Math.max(0.05, ...contribs.map((x) => Math.abs(x)), Math.abs(bias));

    const gemvBox = el("gemvExpandBox");
    let gemvHtml = `<div class="gemv-eq mono">h[${mat.channel_names[ci]}] = ∑(W[${ci},j]·z[j]) + b[${ci}] = <b>${hVal.toFixed(4)}</b> → HardSwish = <b>${yRaw.toFixed(4)}</b> → clamp[0,1] = <b>${yClamp.toFixed(4)}</b> (GT=${gtSamp[ci].toFixed(4)})</div>`;
    for (let j = 0; j < 8; j++) {
      const wv = ckptObj.decoder_W[ci][j];
      const zv = res_cur.z8[j];
      const term = contribs[j];
      const barW = (Math.abs(term) / maxAbsTerm) * 100;
      gemvHtml += `<div class="gemv-row mono">
        <span>W[${ci},${j}]=${wv >= 0 ? "+" : ""}${wv.toFixed(3)} × z[${j}]=${zv >= 0 ? "+" : ""}${zv.toFixed(3)}</span>
        <div class="gbar"><i style="width:${barW.toFixed(1)}%;background:${term >= 0 ? "#6ea8fe" : "#f2777a"}"></i></div>
        <span>${term >= 0 ? "+" : ""}${term.toFixed(4)}</span>
      </div>`;
    }
    gemvHtml += `<div class="gemv-row mono"><span>Bias b[${ci}]</span><div class="gbar"><i style="width:${((Math.abs(bias)/maxAbsTerm)*100).toFixed(1)}%;background:#ffb454"></i></div><span>${bias >= 0 ? "+" : ""}${bias.toFixed(4)}</span></div>`;
    gemvBox.innerHTML = gemvHtml;

    // Interactive Hard-Swish Canvas Plot (all real channel points + draggable probe x)
    drawHardSwishPlot(res_cur.methodB.h, res_cur.methodB.raw, mat.channel_names, ci);

    // Filter Order Comparison (Method A vs Method B live output table)
    const fTbl = el("filterOrderTable");
    let fHtml = `<tr><th>Channel</th><th>GT (Bilinear)</th><th>Method B (Filter→Decode)</th><th>Method A (Decode→Filter)</th><th>|A − B|</th></tr>`;
    let sumSqAB = 0;
    for (let i = 0; i < mat.channels; i++) {
      const vb = res_cur.methodB.clamped[i];
      const va = res_cur.methodA_clamped[i];
      const d = Math.abs(va - vb);
      sumSqAB += d * d;
      const hl = (state.filterOrder === "method_b" ? "style='color:#6ea8fe;font-weight:700'" : "");
      const hlA = (state.filterOrder === "method_a" ? "style='color:#4ec9a0;font-weight:700'" : "");
      fHtml += `<tr>
        <td>${mat.channel_names[i]}</td>
        <td>${gtSamp[i].toFixed(4)}</td>
        <td ${hl}>${vb.toFixed(4)}</td>
        <td ${hlA}>${va.toFixed(4)}</td>
        <td>${d.toExponential(2)}</td>
      </tr>`;
    }
    fTbl.innerHTML = fHtml;
    el("filterOrderSummary").textContent =
      `当前 UV 实时过滤顺序差异 RMS(|Method A − Method B|) = ${Math.sqrt(sumSqAB / mat.channels).toExponential(3)}（软件计算结果）`;
  }

  function drawHardSwishPlot(hVals, yVals, cnames, activeCh) {
    const cv = el("cvHardSwish");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const xmin = -4.0, xmax = 4.0, ymin = -0.7, ymax = 2.0;
    const tx = (x) => ((x - xmin) / (xmax - xmin)) * (W - 50) + 35;
    const ty = (y) => H - 25 - ((y - ymin) / (ymax - ymin)) * (H - 40);

    // Valid [0,1] output band
    ctx.fillStyle = "rgba(78, 201, 160, 0.08)";
    ctx.fillRect(tx(xmin), ty(1.0), tx(xmax) - tx(xmin), ty(0.0) - ty(1.0));
    // Axes
    ctx.strokeStyle = "#2b3240"; ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(tx(xmin), ty(0)); ctx.lineTo(tx(xmax), ty(0));
    ctx.moveTo(tx(0), ty(ymin)); ctx.lineTo(tx(0), ty(ymax));
    ctx.stroke();

    function plotCurve(fn, col, dash) {
      ctx.strokeStyle = col; ctx.lineWidth = dash ? 1.3 : 2.2;
      ctx.setLineDash(dash ? [4, 4] : []);
      ctx.beginPath();
      for (let i = 0; i <= 160; i++) {
        const x = xmin + (i / 160) * (xmax - xmin);
        const y = fn(x);
        if (i === 0) ctx.moveTo(tx(x), ty(y));
        else ctx.lineTo(tx(x), ty(y));
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }
    plotCurve((x) => applyActivation(x, "affine"), "#5c6675", true);
    plotCurve((x) => applyActivation(x, "leaky_relu"), "#55A868", true);
    plotCurve((x) => applyActivation(x, "hard_gelu"), "#ffb454", true);
    plotCurve((x) => applyActivation(x, "hard_swish"), "#6ea8fe", false);

    // Real channel operating points from current UV
    for (let i = 0; i < hVals.length; i++) {
      const px = tx(Math.min(xmax, Math.max(xmin, hVals[i])));
      const py = ty(Math.min(ymax, Math.max(ymin, yVals[i])));
      ctx.fillStyle = i === activeCh ? "#ffb454" : "#dfe3ea";
      ctx.beginPath();
      ctx.arc(px, py, i === activeCh ? 5 : 3.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Pedagogical probe x
    const hx = state.hswishProbeX;
    const hy = applyActivation(hx, "hard_swish");
    const hd = applyActivationDeriv(hx, "hard_swish");
    ctx.fillStyle = "#f2777a";
    ctx.beginPath(); ctx.arc(tx(hx), ty(hy), 5.5, 0, Math.PI * 2); ctx.fill();
    el("hswishProbeReadout").textContent =
      `演示探针 x=${hx.toFixed(2)} → HardSwish(x)=${hy.toFixed(4)}, 导数=${hd.toFixed(4)} | 当前通道 ${cnames[activeCh]} 实测 h=${hVals[activeCh].toFixed(3)} → y_raw=${yVals[activeCh].toFixed(3)}`;
  }

  function renderMipAndBackpropAndRD() {
    const { mat, ckptObj } = getActiveRecords();
    // 1. Mip level comparison (Software reference simulation)
    const mipObj = mat.mip_assets_quality_astc6x6[String(state.mipLevel)];
    if (mipObj) {
      el("imgMipGt").src = mipObj.urls.gt;
      el("imgMipA").src = mipObj.urls.method_a;
      el("imgMipB").src = mipObj.urls.method_b;
      const mr = mipObj.metrics;
      const note = state.preset === "performance" ? " [注: Mip缩略图展示Quality+ASTC6×6实测资产；左表随当前预设实时更新]" : "";
      el("mipMetricsText").textContent =
        `Mip ${state.mipLevel} (${mr.resolution}×${mr.resolution}, ASTC 6×6 软件参考模拟): ` +
        `Method A PSNR=${mr.method_a_psnr_vs_gt.toFixed(2)} dB (${mr.method_a_normal_deg.toFixed(2)}°)  |  ` +
        `Method B PSNR=${mr.method_b_psnr_vs_gt.toFixed(2)} dB (${mr.method_b_normal_deg.toFixed(2)}°)  |  ` +
        `|A−B| Normal Diff=${mr.ab_normal_ang_mean_deg.toFixed(3)}°${note}`;
    }

    // 2. Backprop Trace Snapshot
    const tr = ckptObj.sample_trace;
    if (tr) {
      el("bpTraceSummary").innerHTML =
        `<div>样本 UV=(${tr.u}, ${tr.v}) | 当前 MSE Loss = <b>${tr.mse_loss.toExponential(4)}</b></div>` +
        `<div class="mono" style="margin-top:4px">∂L/∂z (回传至8D特征): [${tr.grads.dL_dz.map((v) => v.toFixed(4)).join(", ")}]</div>` +
        `<div class="mono" style="margin-top:3px">Grid 0 角点梯度 g00: [${tr.grads.grid0_corners.g00.map((v) => v.toExponential(2)).join(", ")}]</div>`;
    }

    // 3. Linked RD Curve Canvas (Direct ASTC vs EXP-003 Model D vs FNTC Quality/Perf @ 512^2)
    const cv = el("cvRdCurve");
    if (!cv || !DATA.task5_rd_summary) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    const rows = DATA.task5_rd_summary.filter((r) => r.size === 512 && r.method_family !== "exp003_model_d_fp16");
    if (!rows.length) return;
    const minB = 0, maxB = 30, minP = 22, maxP = 43;
    const tx = (b) => 48 + ((Math.min(maxB, Math.max(minB, b)) - minB) / (maxB - minB)) * (W - 70);
    const ty = (p) => H - 32 - ((Math.min(maxP, Math.max(minP, p)) - minP) / (maxP - minP)) * (H - 52);

    ctx.strokeStyle = "#242a35"; ctx.lineWidth = 1;
    for (let p = 24; p <= 42; p += 3) {
      ctx.beginPath(); ctx.moveTo(48, ty(p)); ctx.lineTo(W - 20, ty(p)); ctx.stroke();
      ctx.fillStyle = "#8b93a3"; ctx.font = "11px monospace"; ctx.fillText(p + "dB", 6, ty(p) + 4);
    }
    for (let b = 0; b <= 28; b += 4) {
      ctx.beginPath(); ctx.moveTo(tx(b), 20); ctx.lineTo(tx(b), H - 32); ctx.stroke();
      ctx.fillStyle = "#8b93a3"; ctx.fillText(b + "bpp", tx(b) - 12, H - 14);
    }

    const families = [
      ["direct_astc_packed", "#4ec9a0", "Direct ASTC (packed)"],
      ["direct_astc_per_map", "#98df8a", "Direct ASTC (per-map)"],
      ["exp003_model_d", "#b589d6", "EXP-003 Model D (FP32)"],
      ["fntc_quality", "#6ea8fe", "FNTC Quality (ASTC)"],
      ["fntc_performance", "#ffb454", "FNTC Performance (ASTC)"]
    ];
    families.forEach(([fam, col, lbl]) => {
      const pts = rows.filter((r) => r.method_family === fam).sort((a, b) => a.bpp_total_mean - b.bpp_total_mean);
      if (!pts.length) return;
      ctx.strokeStyle = col; ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach((pt, idx) => {
        const x = tx(pt.bpp_total_mean), y = ty(pt.channel_weighted_psnr_mean);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      pts.forEach((pt) => {
        const x = tx(pt.bpp_total_mean), y = ty(pt.channel_weighted_psnr_mean);
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(x, y, 4.5, 0, Math.PI * 2); ctx.fill();
      });
    });

    // Highlight current selected operating point
    const curM = getActiveRecords().stageObj.metrics;
    if (curM.bpp_package <= maxB) {
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(tx(curM.bpp_package), ty(curM.channel_weighted_psnr), 8, 0, Math.PI * 2); ctx.stroke();
    }
  }

  function renderAll() {
    if (!DATA) return;
    renderPipelineStrip();
    renderTopBannerAndArchCompare();
    renderStorageBreakdown();
    renderTextureAndLatentInteractive();
    renderMipAndBackpropAndRD();
  }

  function bindControls() {
    el("selMaterial").onchange = (e) => { state.material = e.target.value; state.gemvCh = 0; renderAll(); };
    el("selMapVis").onchange = (e) => { state.mapVis = e.target.value; renderAll(); };
    el("rngPxX").oninput = (e) => { state.pxX = parseFloat(e.target.value); renderAll(); };
    el("rngPxY").oninput = (e) => { state.pxY = parseFloat(e.target.value); renderAll(); };
    el("rngHswishProbe").oninput = (e) => {
      state.hswishProbeX = parseFloat(e.target.value);
      renderTextureAndLatentInteractive();
    };

    document.querySelectorAll("[data-arch]").forEach((btn) => {
      btn.onclick = () => {
        state.arch = btn.dataset.arch;
        document.querySelectorAll("[data-arch]").forEach((b) => b.classList.toggle("on", b === btn));
        renderAll();
      };
    });
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.onclick = () => {
        state.preset = btn.dataset.preset;
        document.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("on", b === btn));
        renderAll();
      };
    });
    document.querySelectorAll("[data-ckpt]").forEach((btn) => {
      btn.onclick = () => {
        state.ckpt = btn.dataset.ckpt;
        document.querySelectorAll("[data-ckpt]").forEach((b) => b.classList.toggle("on", b === btn));
        renderAll();
      };
    });
    document.querySelectorAll("[data-stage]").forEach((btn) => {
      btn.onclick = () => {
        state.stage = btn.dataset.stage;
        if (state.stage.startsWith("astc")) {
          state.astcBlock = state.stage.replace("astc", "");
          document.querySelectorAll("[data-block]").forEach((b) => b.classList.toggle("on", b.dataset.block === state.astcBlock));
        }
        document.querySelectorAll("[data-stage]").forEach((b) => b.classList.toggle("on", b === btn));
        renderAll();
      };
    });
    document.querySelectorAll("[data-block]").forEach((btn) => {
      btn.onclick = () => {
        state.astcBlock = btn.dataset.block;
        state.stage = "astc" + state.astcBlock;
        document.querySelectorAll("[data-block]").forEach((b) => b.classList.toggle("on", b === btn));
        document.querySelectorAll("[data-stage]").forEach((b) => b.classList.toggle("on", b.dataset.stage === state.stage));
        renderAll();
      };
    });
    document.querySelectorAll("[data-forder]").forEach((btn) => {
      btn.onclick = () => {
        state.filterOrder = btn.dataset.forder;
        document.querySelectorAll("[data-forder]").forEach((b) => b.classList.toggle("on", b === btn));
        renderAll();
      };
    });
    document.querySelectorAll("[data-mip]").forEach((btn) => {
      btn.onclick = () => {
        state.mipLevel = parseInt(btn.dataset.mip, 10);
        document.querySelectorAll("[data-mip]").forEach((b) => b.classList.toggle("on", b === btn));
        renderAll();
      };
    });
  }

  window.addEventListener("DOMContentLoaded", () => {
    bindControls();
    fetch("fntc_data.json")
      .then((r) => r.json())
      .then((doc) => {
        DATA = doc;
        const sel = el("selMaterial");
        sel.innerHTML = "";
        Object.keys(DATA.materials).forEach((k) => {
          const opt = document.createElement("option");
          opt.value = k;
          opt.textContent = `${k} (${DATA.materials[k].channels} ch)`;
          sel.appendChild(opt);
        });
        sel.value = state.material;
        el("loadBanner").style.display = "none";
        renderAll();
      })
      .catch((err) => {
        el("loadBanner").textContent = "加载 fntc_data.json 失败（请通过本地 HTTP 服务打开，或先运行 exp004 task6 导出）：" + err;
      });
  });
})(typeof window !== "undefined" ? window : globalThis);
