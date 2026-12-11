/* EXP-003 Interactive NTC Dataflow Textbook Engine
 * Runs REAL PyTorch-exported Model D & Model A weights in pure JS:
 *   PBR Textures -> UV Sampling -> Feature Grid -> Bilinear Interp ->
 *   Latent Vector -> MLP -> Reconstructed Material -> Loss -> Backpropagation
 * No simulated numbers: all forward activations, bilinear weights, losses, and gradients
 * are computed directly from exported fp32 checkpoints & lossless GT textures.
 */
(function () {
  "use strict";

  const NODE_THEORY = [
    {
      id: "pbr",
      step: "1",
      title: "PBR Textures",
      subtitle: "T ∈ R^(H×W×C)",
      formula: "T(u, v) = [Albedo_sRGB(3), Normal_GL(3), Roughness(1), ...]^T ∈ [0, 1]^C",
      intuition: "同一表面像素 (u, v) 处的全部材质属性构成一个 C 维共生向量。石块/灰浆、木节/年轮或金属螺栓边界会在多个通道中同步跳变。",
      ntc: "NVIDIA NTC (§3.1, TextureSet.cpp) 将最多 16 个纹理通道打包为统一多通道张量，禁止对标量通道做独立 min-max 拉伸以保留物理含义。",
      nodeLink: "../../knowledge/01_multi_channel_representation.md"
    },
    {
      id: "uv",
      step: "2",
      title: "UV Sampling",
      subtitle: "x = 2u - 1 ∈ [-1, 1]^2",
      formula: "u = (p_x + 0.5) / W,  v = (p_y + 0.5) / H,  g = ((x + 1) / 2) * (G_l - 1)",
      intuition: "像素中心坐标先对齐 [0, 1]^2，再线性映射到第 l 层特征网格的连续索引 g ∈ [0, G_l - 1]^2。多张贴图共用同一个空间查询坐标。",
      ntc: "RTXNTC (FeatureGridDevice.h) 针对不同 Mip 组映射到整数纹理网格边界，支持硬件/着色器内随机访问任意单一纹素。",
      nodeLink: "../../knowledge/06_differentiable_grid_interpolation.md"
    },
    {
      id: "grid",
      step: "3",
      title: "Feature Grid",
      subtitle: "G^(l) ∈ R^(G_l×G_l×C_g)",
      formula: "i_0 = clamp(floor(g), 0, G_l - 2),  Corners = {(i_0x+a, i_0y+b)}_{a,b∈{0,1}}",
      intuition: "Model D 将绝大部分存储预算（约 75%）放在多分辨率可学习特征网格上；所有材质通道共享同一组空间边界表征，无需为每张图重复存储几何轮廓。",
      ntc: "RTXNTC SDK v0.10.1 使用高/低两级特征网格（高分双线性、低分 4 邻域拼接）并量化压缩；EXP-003 采用 fp32 多分辨率双线性网格以隔离联合表达效应。",
      nodeLink: "../../knowledge/05_parameter_sharing.md"
    },
    {
      id: "bilinear",
      step: "4",
      title: "Bilinear Interp",
      subtitle: "∑ w_ab · G[corner_ab]",
      formula: "f = g - i_0;  w_00=(1-fx)(1-fy), w_10=fx(1-fy), w_01=(1-fx)fy, w_11=fx·fy",
      intuition: "4 个邻域角点按亚像素偏移 (fx, fy) 做线性凸组合（权重之和恒为 1）。插值本身连续可微，使后续损失梯度能准确按 w_ab 回写给这 4 个网格节点。",
      ntc: "双线性核在空域为三角形核（频域 sinc²，并非严格带限，见 ERRATA.md §E-1），为非线性 MLP 提供分片双线性的连续特征输入。",
      nodeLink: "../../knowledge/06_differentiable_grid_interpolation.md"
    },
    {
      id: "latent",
      step: "5",
      title: "Latent Vector z",
      subtitle: "z ∈ R^(L·C_g)",
      formula: "z(u, v) = concat_{l=0..L-1} z^(l)(u, v) ∈ R^d",
      intuition: "潜向量 z 的每个维度都没有预设物理含义，而是各材质通道共同使用的局部表面状态编码——信息瓶颈迫使共享通道把跨属性相关性压缩进紧凑向量中。",
      ntc: "SIGGRAPH 2023 NTC (§4.1) 将高频插值特征、低频邻域特征与三角位置编码拼为 16–64 维潜向量送入 MLP。",
      nodeLink: "../../knowledge/04_latent_space.md"
    },
    {
      id: "mlp",
      step: "6",
      title: "MLP Decoder",
      subtitle: "z → [W]×2 → ŷ ∈ R^C",
      formula: "h^(k) = ReLU(W^(k) h^(k-1) + b^(k)),   ŷ = W^(3) h^(2) + b^(3)",
      intuition: "两层 ReLU 隐藏层将低维潜空间划分为大量局部线性区域，对同一套网格特征施加跨通道非线性解码（例如从局部材质类型同时预测反照率、粗糙度与法线）。",
      ntc: "RTXNTC (MlpDesc.h) 固定 2 隐藏层宽 64（INT8 Cooperative Vector 加速）；EXP-003 Model D 使用 fp32 2 隐藏层多输出 ReLU MLP。",
      nodeLink: "../../knowledge/07_multi_output_mlp.md"
    },
    {
      id: "recon",
      step: "7",
      title: "Reconstructed",
      subtitle: "ŷ vs y (Per-Map)",
      formula: "PSNR_c = 10 log10(1 / MSE_c),   θ_norm = arccos(clip(n_gt · n̂_unit, -1, 1))",
      intuition: "联合输出需按语义分门别类评估：Albedo 看 sRGB/Linear PSNR，Normal 必须检查单位归一化前的向量长度偏差与测地角误差，标量图看 MAE/PSNR。",
      ntc: "EXP-003 §7 严禁只用一个混合平均 PSNR 掩盖某一材质属性的退化（例如标量图或法线高频失真）。",
      nodeLink: "../../knowledge/01_multi_channel_representation.md"
    },
    {
      id: "loss",
      step: "8",
      title: "Multi-Target Loss",
      subtitle: "L = (1/C) ∑ w_c (ŷ_c - y_c)²",
      formula: "L = ∑_{m=1}^M L_m,   L_m = (1/C) ∑_{c∈m} w_c (ŷ_c - y_c)²",
      intuition: "默认通道均权（paper Eq.1）使 3 通道 Albedo/Normal 在总损失中天然拥有单通道 Roughness 3 倍的话语权，可能引发主次通道之间的损失主导或竞争。",
      ntc: "EXP-003 额外对比了 equal_map 加权与每张贴图在共享参数上的梯度范数和成对梯度余弦相似度。",
      nodeLink: "../../knowledge/08_multi_objective_loss_and_gradient_competition.md"
    },
    {
      id: "backprop",
      step: "9",
      title: "Backpropagation",
      subtitle: "∂L/∂W & w_ab · ∂L/∂z",
      formula: "g_z = ∑_m ∂L_m/∂z,   ∂L/∂G[corner_ab] += w_ab · g_z^(l)",
      intuition: "反向传播沿计算图将各贴图误差逐层传递到共享 MLP 权重与潜向量 z，再按双线性权重 w_ab 分摊回写到 4 个相邻格点，实现端到端联合更新。",
      ntc: "RTXNTC (Optimizer.cu) 在像素批次上原子累加网格梯度并由 Adam 更新（网格学习率通常为 MLP 的 10×）。",
      nodeLink: "../../knowledge/09_autodiff_and_computation_graph.md"
    }
  ];

  // -------------------- Binary & Linear Math Helpers --------------------
  function decodeF32(b64) {
    const bin = atob(b64);
    const len = bin.length;
    const buf = new ArrayBuffer(len);
    const u8 = new Uint8Array(buf);
    for (let i = 0; i < len; i++) u8[i] = bin.charCodeAt(i);
    const view = new DataView(buf);
    const out = new Float32Array(len / 4);
    for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }

  function decodeModelWeights(wObj) {
    if (wObj._decoded) return wObj._decoded;
    function decBranch(src) {
      return {
        config: src.config,
        grids: src.grids.map((g) => ({
          shape: g.shape,
          data: decodeF32(g.data_f32_b64)
        })),
        layers: src.layers.map((ly) => ({
          weightShape: ly.weight_shape,
          weight: decodeF32(ly.weight_f32_b64),
          biasShape: ly.bias_shape,
          bias: decodeF32(ly.bias_f32_b64)
        }))
      };
    }
    const dec = wObj.arch === "model_d"
      ? { arch: "model_d", branch: decBranch(wObj) }
      : { arch: "model_a_prop", branches: wObj.branches.map(decBranch) };
    wObj._decoded = dec;
    return dec;
  }

  function sampleGridLevel(gridObj, xNorm, yNorm) {
    const [res, , ch] = gridObj.shape;
    const data = gridObj.data;
    const gx = Math.min(Math.max((xNorm + 1.0) * 0.5 * (res - 1), 0.0), res - 1.0);
    const gy = Math.min(Math.max((yNorm + 1.0) * 0.5 * (res - 1), 0.0), res - 1.0);
    const i0x = Math.min(Math.floor(gx), res - 2);
    const i0y = Math.min(Math.floor(gy), res - 2);
    const i1x = i0x + 1;
    const i1y = i0y + 1;
    const fx = gx - i0x;
    const fy = gy - i0y;
    const w00 = (1 - fx) * (1 - fy);
    const w10 = fx * (1 - fy);
    const w01 = (1 - fx) * fy;
    const w11 = fx * fy;

    function sliceCorner(iy, ix) {
      const off = (iy * res + ix) * ch;
      const arr = new Float64Array(ch);
      for (let k = 0; k < ch; k++) arr[k] = data[off + k];
      return arr;
    }
    const v00 = sliceCorner(i0y, i0x);
    const v10 = sliceCorner(i0y, i1x);
    const v01 = sliceCorner(i1y, i0x);
    const v11 = sliceCorner(i1y, i1x);
    const z = new Float64Array(ch);
    for (let k = 0; k < ch; k++) {
      z[k] = w00 * v00[k] + w10 * v10[k] + w01 * v01[k] + w11 * v11[k];
    }
    return {
      res, ch, gx, gy, i0x, i0y, i1x, i1y, fx, fy,
      weights: { w00, w10, w01, w11 },
      corners: { v00, v10, v01, v11 },
      z
    };
  }

  function runBranchForwardAndGrad(branch, xNorm, yNorm, targetVec, mapSpecs) {
    // 1. Sample all grid levels
    const gridLevels = branch.grids.map((g) => sampleGridLevel(g, xNorm, yNorm));
    const totalIn = gridLevels.reduce((s, lv) => s + lv.ch, 0);
    const zAll = new Float64Array(totalIn);
    let ptr = 0;
    for (const lv of gridLevels) {
      zAll.set(lv.z, ptr);
      ptr += lv.ch;
    }

    // 2. MLP forward layer by layer
    const layersInfo = [];
    let cur = zAll;
    const preActs = [];
    const inputs = [];
    for (let li = 0; li < branch.layers.length; li++) {
      const ly = branch.layers[li];
      const [outD, inD] = ly.weightShape;
      const W = ly.weight;
      const b = ly.bias;
      const linearOut = new Float64Array(outD);
      for (let r = 0; r < outD; r++) {
        let sum = b[r];
        const rowOff = r * inD;
        for (let c = 0; c < inD; c++) sum += W[rowOff + c] * cur[c];
        linearOut[r] = sum;
      }
      inputs.push(cur);
      preActs.push(linearOut);
      const isHidden = li < branch.layers.length - 1;
      layersInfo.push({
        layerIdx: li,
        type: "Linear",
        inDim: inD,
        outDim: outD,
        input: cur,
        output: linearOut,
        weightNorm: Math.sqrt(W.reduce((s, v) => s + v * v, 0)),
        bias: b
      });
      if (isHidden) {
        const reluOut = new Float64Array(outD);
        const mask = new Uint8Array(outD);
        let activeCnt = 0;
        for (let r = 0; r < outD; r++) {
          if (linearOut[r] > 0) {
            reluOut[r] = linearOut[r];
            mask[r] = 1;
            activeCnt++;
          }
        }
        layersInfo.push({
          layerIdx: li,
          type: "ReLU",
          inDim: outD,
          outDim: outD,
          input: linearOut,
          output: reluOut,
          mask,
          activeCount: activeCnt
        });
        cur = reluOut;
      } else {
        cur = linearOut;
      }
    }
    const pred = cur;
    const totalOutCh = pred.length;

    // 3. Backward helper for an arbitrary output gradient vector gOut
    function backpropFromOutput(gOut) {
      let g = gOut;
      const linearWeightGradNorms = [];
      const linearBiasGrads = [];
      for (let li = branch.layers.length - 1; li >= 0; li--) {
        const ly = branch.layers[li];
        const [outD, inD] = ly.weightShape;
        if (li < branch.layers.length - 1) {
          // Through ReLU
          const pre = preActs[li];
          const gPre = new Float64Array(outD);
          for (let r = 0; r < outD; r++) gPre[r] = pre[r] > 0 ? g[r] : 0.0;
          g = gPre;
        }
        const inp = inputs[li];
        let gW2 = 0.0;
        for (let r = 0; r < outD; r++) {
          const gr = g[r];
          for (let c = 0; c < inD; c++) {
            const dw = gr * inp[c];
            gW2 += dw * dw;
          }
        }
        linearWeightGradNorms[li] = Math.sqrt(gW2);
        linearBiasGrads[li] = g;

        const gIn = new Float64Array(inD);
        const W = ly.weight;
        for (let r = 0; r < outD; r++) {
          const gr = g[r];
          const rowOff = r * inD;
          for (let c = 0; c < inD; c++) gIn[c] += W[rowOff + c] * gr;
        }
        g = gIn;
      }
      return { gradLatent: g, linearWeightGradNorms, linearBiasGrads };
    }

    let totalGrad = null;
    let mapGradLatents = null;
    let totalLoss = 0.0;
    const perChLoss = new Float64Array(totalOutCh);

    if (targetVec) {
      const gTotalOut = new Float64Array(totalOutCh);
      for (let c = 0; c < totalOutCh; c++) {
        const diff = pred[c] - targetVec[c];
        perChLoss[c] = (diff * diff) / totalOutCh;
        totalLoss += perChLoss[c];
        gTotalOut[c] = (2.0 / totalOutCh) * diff;
      }
      totalGrad = backpropFromOutput(gTotalOut);

      // Attach per-layer grad norms & corner gradients
      for (const linfo of layersInfo) {
        if (linfo.type === "Linear") {
          linfo.gradWeightNorm = totalGrad.linearWeightGradNorms[linfo.layerIdx];
          linfo.gradOutput = totalGrad.linearBiasGrads[linfo.layerIdx];
        }
      }

      if (mapSpecs && mapSpecs.length > 0) {
        mapGradLatents = {};
        for (const ms of mapSpecs) {
          const gmOut = new Float64Array(totalOutCh);
          for (let c = ms.start_ch; c < ms.start_ch + ms.num_ch; c++) {
            gmOut[c] = gTotalOut[c];
          }
          mapGradLatents[ms.name] = backpropFromOutput(gmOut).gradLatent;
        }
      }
    }

    // Split latent gradient per level -> 4 corner gradients
    if (totalGrad) {
      let off = 0;
      for (const lv of gridLevels) {
        const gzLv = totalGrad.gradLatent.slice(off, off + lv.ch);
        off += lv.ch;
        lv.gradZ = gzLv;
        lv.cornerGrads = {};
        for (const [wk, ck] of [["w00", "g00"], ["w10", "g10"], ["w01", "g01"], ["w11", "g11"]]) {
          const w = lv.weights[wk];
          const gArr = new Float64Array(lv.ch);
          for (let k = 0; k < lv.ch; k++) gArr[k] = w * gzLv[k];
          lv.cornerGrads[ck] = gArr;
        }
      }
    }

    return { gridLevels, zAll, layersInfo, pred, perChLoss, totalLoss, totalGrad, mapGradLatents };
  }

  // -------------------- Image Loading & Pixel Extraction --------------------
  function loadImageData(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const cv = document.createElement("canvas");
        cv.width = img.width;
        cv.height = img.height;
        const ctx = cv.getContext("2d");
        ctx.drawImage(img, 0, 0);
        const id = ctx.getImageData(0, 0, img.width, img.height);
        resolve({ img, width: img.width, height: img.height, data: id.data });
      };
      img.onerror = reject;
      img.src = src;
    });
  }

  function readTargetAtPixel(mat, gtImages, px, py) {
    const out = new Float64Array(mat.num_channels);
    for (const ms of mat.maps) {
      const im = gtImages[ms.name];
      const idx = (py * im.width + px) * 4;
      for (let c = 0; c < ms.num_ch; c++) {
        out[ms.start_ch + c] = im.data[idx + c] / 255.0;
      }
    }
    return out;
  }

  function fmt(x, d = 4) {
    if (!Number.isFinite(x)) return "—";
    return Number(x).toFixed(d);
  }

  function vecChips(arr, maxShow = 12) {
    const vals = Array.from(arr);
    const slice = vals.slice(0, maxShow);
    const chips = slice.map((v) => {
      const cls = v >= 0 ? "pos" : "neg";
      return `<span class="vchip ${cls}">${v >= 0 ? "+" : ""}${v.toFixed(3)}</span>`;
    }).join("");
    return chips + (vals.length > maxShow ? `<span class="vchip dim">+${vals.length - maxShow}d</span>` : "");
  }

  window.__EXP003_MATH__ = { decodeModelWeights, sampleGridLevel, runBranchForwardAndGrad };
  // -------------------- Main Interactive Lab Controller --------------------
  window.mountExp003Lab = async function mountExp003Lab(rootEl, options) {
    const opts = options || {};
    const prefix = opts.dataPrefix || "docs/explainer/exp003_data/";
    const matsDict = window.EXP003_MATERIALS || {};
    const matNames = Object.keys(matsDict);
    if (!matNames.length) {
      rootEl.innerHTML = `<div class="note warn"><div class="t">数据加载提示</div><p>未检测到 <code>window.EXP003_MATERIALS</code>，请先运行 <code>exp003 --phases exp003c</code> 生成导出的真实材质与检查点文件。</p></div>`;
      return;
    }

    const state = {
      matName: matNames[0],
      archMode: "compare", // "model_d" | "model_a_prop" | "compare"
      ckptStep: "1500",
      px: matsDict[matNames[0]].default_pixel ? matsDict[matNames[0]].default_pixel[0] : 128,
      py: matsDict[matNames[0]].default_pixel ? matsDict[matNames[0]].default_pixel[1] : 128,
      activeNode: "bilinear",
      gridLevelIdx: 2,
      inspectBranchIdx: 0,
      gtCache: {},     // matName -> { mapName -> ImageData }
      reconCache: {}   // matName|arch|step|mapName -> ImageData
    };

    rootEl.innerHTML = `
      <div class="lab-shell">
        <div class="lab-toolbar">
          <div class="tb-group">
            <label>PBR 材质</label>
            <select id="labMatSel"></select>
          </div>
          <div class="tb-group">
            <label>训练 Checkpoint</label>
            <div class="strip compact" id="labCkptTabs"></div>
          </div>
          <div class="tb-group">
            <label>表达架构对比</label>
            <div class="strip compact" id="labArchTabs">
              <button class="chip" data-arch="model_d">Model D (联合 NTC)</button>
              <button class="chip" data-arch="model_a_prop">Model A (独立 per-map)</button>
              <button class="chip on" data-arch="compare">并排对比 (D vs A)</button>
            </div>
          </div>
          <div class="tb-group uv-readout">
            <label>UV 像素位置 <span class="mono" id="labUvText">(128, 128)</span></label>
            <div style="display:flex;gap:8px;align-items:center">
              <span class="mono dim" style="font-size:11px">X</span>
              <input type="range" id="labSliderX" min="0" max="255" value="128" style="width:95px">
              <span class="mono dim" style="font-size:11px">Y</span>
              <input type="range" id="labSliderY" min="0" max="255" value="128" style="width:95px">
            </div>
          </div>
        </div>

        <!-- Dataflow Pipeline Bar -->
        <div class="pipe-wrap">
          <div class="pipe-hint">点击任意算法节点查看数学公式、源码对应与直观解释 · 在下方任意贴图上移动/点击即可实时同步全链路真值计算</div>
          <div class="pipe-nodes" id="labPipeNodes"></div>
          <div class="theory-drawer" id="labTheoryDrawer"></div>
        </div>

        <!-- Stage 1 & 7: PBR Textures (GT vs Recon vs Error) with synced UV marker -->
        <div class="lab-panel">
          <div class="lp-head">
            <div><span class="badge">STEP 1 & 7</span> <b>多通道 PBR 贴图同步采样与重建误差热力图</b></div>
            <div class="mono dim" id="labMatMeta" style="font-size:12px"></div>
          </div>
          <div id="labMapsGrid" class="maps-grid"></div>
        </div>

        <!-- Stage 2-5: Feature Grid + Bilinear Interpolation + Latent Vector -->
        <div class="lab-split2">
          <div class="lab-panel">
            <div class="lp-head">
              <div><span class="badge">STEP 2–4</span> <b>Feature Grid 访问与双线性插值（真实权重）</b></div>
              <div class="strip compact" id="labGridLvlTabs"></div>
            </div>
            <div class="grid-vis-row">
              <div class="gv-box">
                <canvas id="labGridFullCanvas" width="192" height="192"></canvas>
                <div class="gv-cap">网格通道 0–2 假彩色（十字线为当前 UV）</div>
              </div>
              <div class="gv-box">
                <canvas id="labGridZoomCanvas" width="192" height="192"></canvas>
                <div class="gv-cap">5×5 局部邻域放大 · 高亮 4 个实际采样角点</div>
              </div>
            </div>
            <div id="labBilinearDetail" style="margin-top:12px"></div>
          </div>

          <div class="lab-panel">
            <div class="lp-head">
              <div><span class="badge">STEP 5–6</span> <b>真实 Latent Vector 与逐层 MLP 计算</b></div>
              <span class="mono dim" id="labMlpDimBadge" style="font-size:11.5px"></span>
            </div>
            <div id="labLatentBox"></div>
            <div id="labMlpBox" style="margin-top:14px"></div>
          </div>
        </div>

        <!-- Stage 7-9: Per-Channel Prediction Table & Live Backpropagation + Architecture Compare -->
        <div class="lab-split2">
          <div class="lab-panel">
            <div class="lp-head">
              <div><span class="badge">STEP 7–8</span> <b>逐通道目标 / 预测 / 误差（Model D vs Model A）</b></div>
              <span class="mono" id="labSampleLossBadge" style="font-size:12px"></span>
            </div>
            <div style="overflow-x:auto">
              <table id="labChannelTable" class="compact-table"></table>
            </div>
          </div>

          <div class="lab-panel">
            <div class="lp-head">
              <div><span class="badge">STEP 9</span> <b>实时反向传播：各贴图梯度竞争与 4 角点更新向量</b></div>
            </div>
            <div id="labBackpropBox"></div>
          </div>
        </div>

        <!-- EXP-003-C Real PyTorch 11-step Single-Iteration Trace -->
        <div class="lab-panel" id="labTracePanel"></div>

        <!-- EXP-003-A Interactive Architecture RD Curve (from summary.js) -->
        <div class="lab-panel" id="labRdPanel"></div>
      </div>
    `;

    // Populate material selector
    const matSel = rootEl.querySelector("#labMatSel");
    matNames.forEach((n) => {
      const m = matsDict[n];
      const opt = document.createElement("option");
      opt.value = n;
      opt.textContent = `${n} (${m.category}, ${m.num_channels}ch)`;
      matSel.appendChild(opt);
    });
    matSel.onchange = async () => {
      state.matName = matSel.value;
      const m = matsDict[state.matName];
      state.px = m.default_pixel ? m.default_pixel[0] : 128;
      state.py = m.default_pixel ? m.default_pixel[1] : 128;
      rootEl.querySelector("#labSliderX").value = state.px;
      rootEl.querySelector("#labSliderY").value = state.py;
      await renderAll();
    };

    // Checkpoint chips
    function buildCkptTabs() {
      const wrap = rootEl.querySelector("#labCkptTabs");
      wrap.innerHTML = "";
      const m = matsDict[state.matName];
      const steps = Object.keys(m.models.model_d.checkpoints).sort((a, b) => +a - +b);
      if (!steps.includes(state.ckptStep)) state.ckptStep = steps[steps.length - 1];
      steps.forEach((s) => {
        const b = document.createElement("button");
        b.className = "chip" + (s === state.ckptStep ? " on" : "");
        b.textContent = s === "0" ? "Step 0 (Init)" : `Step ${s}`;
        b.onclick = () => {
          state.ckptStep = s;
          wrap.querySelectorAll(".chip").forEach((c) => c.classList.remove("on"));
          b.classList.add("on");
          renderAll();
        };
        wrap.appendChild(b);
      });
    }

    // Arch mode tabs
    rootEl.querySelectorAll("#labArchTabs .chip").forEach((b) => {
      b.onclick = () => {
        rootEl.querySelectorAll("#labArchTabs .chip").forEach((c) => c.classList.remove("on"));
        b.classList.add("on");
        state.archMode = b.dataset.arch;
        renderAll();
      };
    });

    // UV sliders
    const sx = rootEl.querySelector("#labSliderX");
    const sy = rootEl.querySelector("#labSliderY");
    sx.oninput = () => { state.px = +sx.value; renderDynamicUV(); };
    sy.oninput = () => { state.py = +sy.value; renderDynamicUV(); };

    // Pipeline nodes + theory drawer
    function renderPipelineBar() {
      const pwrap = rootEl.querySelector("#labPipeNodes");
      pwrap.innerHTML = "";
      NODE_THEORY.forEach((nd, i) => {
        if (i > 0) {
          const arr = document.createElement("span");
          arr.className = "pipe-arr";
          arr.textContent = "→";
          pwrap.appendChild(arr);
        }
        const btn = document.createElement("button");
        btn.className = "pipe-node" + (state.activeNode === nd.id ? " on" : "");
        btn.innerHTML = `<div class="pn-top"><span class="pn-s">${nd.step}</span><b>${nd.title}</b></div><div class="pn-sub">${nd.subtitle}</div>`;
        btn.onclick = () => {
          state.activeNode = nd.id;
          renderPipelineBar();
        };
        pwrap.appendChild(btn);
      });

      const cur = NODE_THEORY.find((x) => x.id === state.activeNode) || NODE_THEORY[0];
      const td = rootEl.querySelector("#labTheoryDrawer");
      td.innerHTML = `
        <div class="td-head">
          <span class="badge">${cur.step} · ${cur.title}</span>
          <span class="mono td-eq">${cur.formula}</span>
        </div>
        <div class="td-body">
          <div><b>直观含义：</b>${cur.intuition}</div>
          <div><b>NTC 对应：</b>${cur.ntc}</div>
          <div class="mono dim" style="font-size:11.5px">知识节点文档：<a href="${cur.nodeLink}" target="_blank"><code>${cur.nodeLink.replace("../../", "")}</code></a></div>
        </div>
      `;
    }

    async function ensureImagesLoaded(matName, step) {
      const mat = matsDict[matName];
      if (!state.gtCache[matName]) {
        const gObj = {};
        for (const ms of mat.maps) {
          gObj[ms.name] = await loadImageData(mat.gt_pngs[ms.name]);
        }
        state.gtCache[matName] = gObj;
      }
      for (const arch of ["model_d", "model_a_prop"]) {
        const key = `${matName}|${arch}|${step}`;
        if (!state.reconCache[key]) {
          const rObj = {};
          const ckpt = mat.models[arch].checkpoints[step];
          for (const ms of mat.maps) {
            rObj[ms.name] = await loadImageData(ckpt.recon_pngs[ms.name]);
          }
          state.reconCache[key] = rObj;
        }
      }
    }

    function drawMapCanvas(cv, imgObj, px, py, errAgainstGt) {
      const ctx = cv.getContext("2d");
      const w = cv.width, h = cv.height;
      if (!errAgainstGt) {
        ctx.drawImage(imgObj.img, 0, 0, w, h);
      } else {
        // Compute amplified |pred - gt| * 5 heatmap
        const off = document.createElement("canvas");
        off.width = imgObj.width;
        off.height = imgObj.height;
        const octx = off.getContext("2d");
        const out = octx.createImageData(imgObj.width, imgObj.height);
        const pd = imgObj.data, gd = errAgainstGt.data, od = out.data;
        for (let i = 0; i < pd.length; i += 4) {
          const e = (Math.abs(pd[i] - gd[i]) + Math.abs(pd[i + 1] - gd[i + 1]) + Math.abs(pd[i + 2] - gd[i + 2])) / (3 * 255);
          const v = Math.min(1.0, e * 6.0);
          // Magma-like ramp
          od[i] = Math.round(255 * Math.min(1.0, v * 1.8));
          od[i + 1] = Math.round(255 * Math.max(0.0, v * 1.4 - 0.45));
          od[i + 2] = Math.round(255 * (0.18 + 0.65 * Math.sin(v * Math.PI)));
          od[i + 3] = 255;
        }
        octx.putImageData(out, 0, 0);
        ctx.drawImage(off, 0, 0, w, h);
      }
      // Draw synced UV reticle
      const cx = ((px + 0.5) / imgObj.width) * w;
      const cy = ((py + 0.5) / imgObj.height) * h;
      ctx.strokeStyle = "#00f0ff";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx - 8, cy); ctx.lineTo(cx + 8, cy);
      ctx.moveTo(cx, cy - 8); ctx.lineTo(cx, cy + 8);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Global drag release tracker (avoid listener accumulation across material switches)
    let isDraggingCanvas = false;
    window.addEventListener("mouseup", () => { isDraggingCanvas = false; });

    function renderMapsGrid() {
      const mat = matsDict[state.matName];
      const gtImgs = state.gtCache[state.matName];
      const recD = state.reconCache[`${state.matName}|model_d|${state.ckptStep}`];
      const recA = state.reconCache[`${state.matName}|model_a_prop|${state.ckptStep}`];
      const grid = rootEl.querySelector("#labMapsGrid");
      grid.innerHTML = "";

      const ckD = mat.models.model_d.checkpoints[state.ckptStep];
      const ckA = mat.models.model_a_prop.checkpoints[state.ckptStep];
      rootEl.querySelector("#labMatMeta").textContent =
        `${mat.asset_id} (${mat.license}) · 256² × ${mat.num_channels}ch · D=${ckD.metrics_overall.channel_weighted_psnr.toFixed(2)} dB vs A_prop=${ckA.metrics_overall.channel_weighted_psnr.toFixed(2)} dB @ 8.0 bpp`;

      mat.maps.forEach((ms) => {
        const card = document.createElement("div");
        card.className = "map-row-card";
        const dP = ckD.metrics_per_map[ms.name];
        const aP = ckA.metrics_per_map[ms.name];
        const metricTxt = ms.name === "normal"
          ? `D: ${dP.ang_mean_deg.toFixed(2)}° · A: ${aP.ang_mean_deg.toFixed(2)}°`
          : `D: ${dP.psnr.toFixed(2)} dB · A: ${aP.psnr.toFixed(2)} dB`;
        card.innerHTML = `<div class="mr-head"><b>${ms.name}</b> <span class="mono dim">${ms.num_ch}ch · ${ms.color_space}</span> <span class="mono ok-txt">${metricTxt}</span></div>`;

        const strips = document.createElement("div");
        strips.className = "mr-strips";
        const views = [["GT", gtImgs[ms.name], null]];
        if (state.archMode === "model_d" || state.archMode === "compare") {
          views.push(["Model D 预测", recD[ms.name], null]);
          views.push(["D 误差(6×)", recD[ms.name], gtImgs[ms.name]]);
        }
        if (state.archMode === "model_a_prop" || state.archMode === "compare") {
          views.push(["Model A 预测", recA[ms.name], null]);
          if (state.archMode === "model_a_prop") views.push(["A 误差(6×)", recA[ms.name], gtImgs[ms.name]]);
        }
        views.forEach(([lbl, imObj, errGt]) => {
          const box = document.createElement("div");
          box.className = "mr-cell";
          const cv = document.createElement("canvas");
          cv.width = 112;
          cv.height = 112;
          cv.dataset.map = ms.name;
          cv.dataset.err = errGt ? "1" : "0";
          cv._imObj = imObj;
          cv._errGt = errGt;
          const onPick = (ev) => {
            const rect = cv.getBoundingClientRect();
            const nx = Math.min(255, Math.max(0, Math.floor(((ev.clientX - rect.left) / rect.width) * mat.width)));
            const ny = Math.min(255, Math.max(0, Math.floor(((ev.clientY - rect.top) / rect.height) * mat.height)));
            state.px = nx;
            state.py = ny;
            sx.value = nx;
            sy.value = ny;
            renderDynamicUV();
          };
          cv.addEventListener("mousedown", (e) => { isDraggingCanvas = true; onPick(e); });
          cv.addEventListener("mousemove", (e) => { if (isDraggingCanvas) onPick(e); });
          drawMapCanvas(cv, imObj, state.px, state.py, errGt);
          box.appendChild(cv);
          const lblDiv = document.createElement("div");
          lblDiv.className = "mr-lbl";
          lblDiv.textContent = lbl;
          box.appendChild(lblDiv);
          strips.appendChild(box);
        });
        card.appendChild(strips);
        grid.appendChild(card);
      });
    }

    function drawGridVisuals(gridObj, lvInfo) {
      const fullCv = rootEl.querySelector("#labGridFullCanvas");
      const zoomCv = rootEl.querySelector("#labGridZoomCanvas");
      const [res, , ch] = gridObj.shape;
      const data = gridObj.data;

      // Find robust scale for visual display
      let mn = Infinity, mx = -Infinity;
      for (let i = 0; i < data.length; i++) {
        if (data[i] < mn) mn = data[i];
        if (data[i] > mx) mx = data[i];
      }
      const span = Math.max(mx - mn, 1e-4);
      const mapColor = (iy, ix) => {
        const off = (iy * res + ix) * ch;
        const r = Math.min(255, Math.max(0, Math.round(255 * (data[off] - mn) / span)));
        const g = Math.min(255, Math.max(0, Math.round(255 * (data[off + Math.min(1, ch - 1)] - mn) / span)));
        const b = Math.min(255, Math.max(0, Math.round(255 * (data[off + Math.min(2, ch - 1)] - mn) / span)));
        return [r, g, b];
      };

      // Full grid canvas
      const fctx = fullCv.getContext("2d");
      const offCv = document.createElement("canvas");
      offCv.width = res; offCv.height = res;
      const octx = offCv.getContext("2d");
      const imgd = octx.createImageData(res, res);
      for (let y = 0; y < res; y++) {
        for (let x = 0; x < res; x++) {
          const [r, g, b] = mapColor(y, x);
          const p = (y * res + x) * 4;
          imgd.data[p] = r; imgd.data[p + 1] = g; imgd.data[p + 2] = b; imgd.data[p + 3] = 255;
        }
      }
      octx.putImageData(imgd, 0, 0);
      fctx.imageSmoothingEnabled = false;
      fctx.drawImage(offCv, 0, 0, fullCv.width, fullCv.height);
      const gxPix = ((lvInfo.gx + 0.5) / res) * fullCv.width;
      const gyPix = ((lvInfo.gy + 0.5) / res) * fullCv.height;
      fctx.strokeStyle = "#00f0ff"; fctx.lineWidth = 1.5;
      fctx.strokeRect(
        (lvInfo.i0x / res) * fullCv.width,
        (lvInfo.i0y / res) * fullCv.height,
        (2 / res) * fullCv.width,
        (2 / res) * fullCv.height
      );
      fctx.beginPath();
      fctx.moveTo(gxPix - 8, gyPix); fctx.lineTo(gxPix + 8, gyPix);
      fctx.moveTo(gxPix, gyPix - 8); fctx.lineTo(gxPix, gyPix + 8);
      fctx.stroke();

      // 5x5 Zoom patch
      const zctx = zoomCv.getContext("2d");
      zctx.clearRect(0, 0, zoomCv.width, zoomCv.height);
      const cell = zoomCv.width / 5;
      const startX = Math.max(0, Math.min(res - 5, lvInfo.i0x - 1));
      const startY = Math.max(0, Math.min(res - 5, lvInfo.i0y - 1));
      for (let dy = 0; dy < 5; dy++) {
        for (let dx = 0; dx < 5; dx++) {
          const ix = startX + dx, iy = startY + dy;
          if (ix >= res || iy >= res) continue;
          const [r, g, b] = mapColor(iy, ix);
          zctx.fillStyle = `rgb(${r},${g},${b})`;
          zctx.fillRect(dx * cell, dy * cell, cell - 1, cell - 1);
          const isCorner = (ix === lvInfo.i0x || ix === lvInfo.i1x) && (iy === lvInfo.i0y || iy === lvInfo.i1y);
          if (isCorner) {
            zctx.strokeStyle = "#ffb454";
            zctx.lineWidth = 2;
            zctx.strokeRect(dx * cell + 1, dy * cell + 1, cell - 3, cell - 3);
            zctx.fillStyle = "#ffffff";
            zctx.font = "10px monospace";
            zctx.fillText(`(${ix},${iy})`, dx * cell + 3, dy * cell + 12);
          }
        }
      }
      // Draw bilinear sample position inside zoom patch
      const sxPos = (lvInfo.gx - startX + 0.5) * cell;
      const syPos = (lvInfo.gy - startY + 0.5) * cell;
      zctx.fillStyle = "#00f0ff";
      zctx.beginPath();
      zctx.arc(sxPos, syPos, 5, 0, Math.PI * 2);
      zctx.fill();
    }

    function renderDynamicUV() {
      const mat = matsDict[state.matName];
      const px = state.px, py = state.py;
      const u = (px + 0.5) / mat.width;
      const v = (py + 0.5) / mat.height;
      const xNorm = 2 * u - 1;
      const yNorm = 2 * v - 1;

      rootEl.querySelector("#labUvText").textContent = `(${px}, ${py}) · UV=(${u.toFixed(4)}, ${v.toFixed(4)}) · norm=(${xNorm.toFixed(3)}, ${yNorm.toFixed(3)})`;

      // Update reticles on map canvases without rebuilding DOM
      rootEl.querySelectorAll("#labMapsGrid canvas").forEach((cv) => {
        drawMapCanvas(cv, cv._imObj, px, py, cv._errGt);
      });

      const targetVec = readTargetAtPixel(mat, state.gtCache[state.matName], px, py);
      const ckD = mat.models.model_d.checkpoints[state.ckptStep];
      const ckA = mat.models.model_a_prop.checkpoints[state.ckptStep];
      const decD = decodeModelWeights(ckD.weights);
      const decA = decodeModelWeights(ckA.weights);

      const resD = runBranchForwardAndGrad(decD.branch, xNorm, yNorm, targetVec, mat.maps);
      // Run Model A branch-by-branch
      const resA_perMap = mat.maps.map((ms, bi) => {
        const subT = targetVec.slice(ms.start_ch, ms.start_ch + ms.num_ch);
        return runBranchForwardAndGrad(decA.branches[bi], xNorm, yNorm, subT, null);
      });
      const predA = new Float64Array(mat.num_channels);
      let lossA = 0.0;
      mat.maps.forEach((ms, bi) => {
        const p = resA_perMap[bi].pred;
        for (let k = 0; k < ms.num_ch; k++) {
          predA[ms.start_ch + k] = p[k];
          const d = p[k] - targetVec[ms.start_ch + k];
          lossA += (d * d) / mat.num_channels;
        }
      });

      // Inspect either Model D (shared) or selected Model A branch when archMode === "model_a_prop"
      const inspectModelA = state.archMode === "model_a_prop";
      if (state.inspectBranchIdx >= mat.maps.length) state.inspectBranchIdx = 0;
      const activeRes = inspectModelA ? resA_perMap[state.inspectBranchIdx] : resD;
      const activeBranch = inspectModelA ? decA.branches[state.inspectBranchIdx] : decD.branch;
      const activeMapSpec = mat.maps[state.inspectBranchIdx];

      // Grid level selector & optional Model A branch selector
      const lvlTabs = rootEl.querySelector("#labGridLvlTabs");
      lvlTabs.innerHTML = "";
      if (inspectModelA) {
        mat.maps.forEach((ms, bi) => {
          const mb = document.createElement("button");
          mb.className = "chip" + (bi === state.inspectBranchIdx ? " on" : "");
          mb.textContent = ms.name;
          mb.onclick = () => { state.inspectBranchIdx = bi; renderDynamicUV(); };
          lvlTabs.appendChild(mb);
        });
      }
      if (state.gridLevelIdx >= activeRes.gridLevels.length) state.gridLevelIdx = activeRes.gridLevels.length - 1;
      activeRes.gridLevels.forEach((lv, i) => {
        const b = document.createElement("button");
        b.className = "chip" + (i === state.gridLevelIdx ? " on" : "");
        b.textContent = `L${i} (${lv.res}²×${lv.ch})`;
        b.onclick = () => { state.gridLevelIdx = i; renderDynamicUV(); };
        lvlTabs.appendChild(b);
      });
      const activeLv = activeRes.gridLevels[state.gridLevelIdx];
      drawGridVisuals(activeBranch.grids[state.gridLevelIdx], activeLv);

      const w = activeLv.weights;
      rootEl.querySelector("#labBilinearDetail").innerHTML = `
        <div class="mono" style="font-size:12px;margin-bottom:8px">
          ${inspectModelA ? `[Model A · ${activeMapSpec.name} 私有网格]` : "[Model D · 全通道共享网格]"}
          g = (${activeLv.gx.toFixed(3)}, ${activeLv.gy.toFixed(3)}) · i0=(${activeLv.i0x}, ${activeLv.i0y}) · f=(${activeLv.fx.toFixed(3)}, ${activeLv.fy.toFixed(3)})
        </div>
        <div class="wbar-grid">
          <div class="wb"><span>w00 (${activeLv.i0x},${activeLv.i0y})</span><div class="wbar"><i style="width:${(w.w00*100).toFixed(1)}%"></i></div><span class="mono">${w.w00.toFixed(4)}</span><div class="vrow">${vecChips(activeLv.corners.v00, 4)}</div></div>
          <div class="wb"><span>w10 (${activeLv.i1x},${activeLv.i0y})</span><div class="wbar"><i style="width:${(w.w10*100).toFixed(1)}%"></i></div><span class="mono">${w.w10.toFixed(4)}</span><div class="vrow">${vecChips(activeLv.corners.v10, 4)}</div></div>
          <div class="wb"><span>w01 (${activeLv.i0x},${activeLv.i1y})</span><div class="wbar"><i style="width:${(w.w01*100).toFixed(1)}%"></i></div><span class="mono">${w.w01.toFixed(4)}</span><div class="vrow">${vecChips(activeLv.corners.v01, 4)}</div></div>
          <div class="wb"><span>w11 (${activeLv.i1x},${activeLv.i1y})</span><div class="wbar"><i style="width:${(w.w11*100).toFixed(1)}%"></i></div><span class="mono">${w.w11.toFixed(4)}</span><div class="vrow">${vecChips(activeLv.corners.v11, 4)}</div></div>
        </div>
      `;

      // Latent Vector & MLP Layers
      const activeOutDim = inspectModelA ? activeMapSpec.num_ch : mat.num_channels;
      rootEl.querySelector("#labMlpDimBadge").textContent =
        `${inspectModelA ? `Model A (${activeMapSpec.name})` : "Model D (Shared)"}: z∈R^${activeRes.zAll.length} → width=${activeBranch.config.head_width}×2 → ŷ∈R^${activeOutDim}`;
      rootEl.querySelector("#labLatentBox").innerHTML = `
        <div style="font-size:12.5px;margin-bottom:6px"><b>拼接 Latent Vector z</b> <span class="mono dim">(${activeRes.gridLevels.map((l) => `L${l.res}:${l.ch}d`).join(" + ")} = ${activeRes.zAll.length} 维)</span></div>
        <div class="vrow">${vecChips(activeRes.zAll, 16)}</div>
      `;

      const mlpHtml = activeRes.layersInfo.map((ly) => {
        if (ly.type === "Linear") {
          return `
            <div class="mlp-step">
              <div class="ms-head">
                <b>Linear #${ly.layerIdx + 1}</b>
                <span class="mono">[1, ${ly.inDim}] × W[${ly.outDim}, ${ly.inDim}] + b → [1, ${ly.outDim}]</span>
                <span class="mono dim">‖W‖₂=${ly.weightNorm.toFixed(2)} · ‖∇W‖₂=${ly.gradWeightNorm.toFixed(4)}</span>
              </div>
              <div class="vrow">${vecChips(ly.output, 10)}</div>
            </div>
          `;
        }
        return `
          <div class="mlp-step relu">
            <div class="ms-head">
              <b>ReLU #${ly.layerIdx + 1}</b>
              <span class="mono">active ${ly.activeCount}/${ly.outDim} (${(100 * ly.activeCount / ly.outDim).toFixed(0)}%)</span>
            </div>
          </div>
        `;
      }).join("");
      rootEl.querySelector("#labMlpBox").innerHTML = mlpHtml;

      // Per-channel table
      rootEl.querySelector("#labSampleLossBadge").innerHTML =
        `当前像素 MSE: <span style="color:#6ea8fe">D=${resD.totalLoss.toFixed(6)}</span> · <span style="color:#ffb454">A=${lossA.toFixed(6)}</span>`;
      const tbl = rootEl.querySelector("#labChannelTable");
      let rows = `<thead><tr><th>贴图 / 通道</th><th>GT 真值</th><th>Model D 预测</th><th>|Err D|</th><th>Model A 预测</th><th>|Err A|</th></tr></thead><tbody>`;
      for (let c = 0; c < mat.num_channels; c++) {
        const gt = targetVec[c];
        const pd = resD.pred[c];
        const pa = predA[c];
        const ed = Math.abs(pd - gt);
        const ea = Math.abs(pa - gt);
        const betterD = ed <= ea ? "pos" : "neg";
        rows += `<tr>
          <td>${mat.channel_names[c]}</td>
          <td>${gt.toFixed(4)}</td>
          <td>${pd.toFixed(4)}</td>
          <td class="${betterD}">${ed.toFixed(4)}</td>
          <td>${pa.toFixed(4)}</td>
          <td>${ea.toFixed(4)}</td>
        </tr>`;
      }
      rows += "</tbody>";
      tbl.innerHTML = rows;

      // Backpropagation view: Per-map latent gradients + 4 corner gradients
      const bp = rootEl.querySelector("#labBackpropBox");
      let mapGradsHtml = "";
      if (inspectModelA) {
        const gVecA = activeRes.totalGrad.gradLatent;
        const gNormA = Math.sqrt(gVecA.reduce((s, v) => s + v * v, 0));
        mapGradsHtml += `<div style="font-size:12.5px;margin-bottom:6px"><b>Model A（${activeMapSpec.name} 独立分支）：无跨贴图梯度耦合</b></div>`;
        mapGradsHtml += `<div class="bp-row"><span class="bp-lbl">${activeMapSpec.name} <small class="mono dim">‖g‖=${gNormA.toFixed(4)}</small></span><div class="vrow">${vecChips(gVecA, 8)}</div></div>`;
        mapGradsHtml += `<div class="dim" style="font-size:11.5px;margin-bottom:8px">其他贴图与当前分支参数完全隔离，故 <code>∂L_other/∂z_${activeMapSpec.name} ≡ 0</code>。</div>`;
      } else {
        mapGradsHtml += `<div style="font-size:12.5px;margin-bottom:6px"><b>各贴图反向回传至共享 Latent Vector z 的梯度向量 ∂L_map / ∂z</b></div>`;
        const mGradEntries = Object.entries(resD.mapGradLatents || {});
        mapGradsHtml += mGradEntries.map(([mname, vec]) => {
          const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
          return `<div class="bp-row"><span class="bp-lbl">${mname} <small class="mono dim">‖g‖=${norm.toFixed(4)}</small></span><div class="vrow">${vecChips(vec, 8)}</div></div>`;
        }).join("");
      }
      mapGradsHtml += `<div style="font-size:12.5px;margin:12px 0 6px"><b>当前网格层 L${state.gridLevelIdx} 四邻域角点梯度 ∂L / ∂G[corner] = w_ab · ∂L/∂z^(l)</b></div>`;
      mapGradsHtml += `
        <div class="bp-row"><span class="bp-lbl">g00 (×${w.w00.toFixed(3)})</span><div class="vrow">${vecChips(activeLv.cornerGrads.g00, 6)}</div></div>
        <div class="bp-row"><span class="bp-lbl">g10 (×${w.w10.toFixed(3)})</span><div class="vrow">${vecChips(activeLv.cornerGrads.g10, 6)}</div></div>
        <div class="bp-row"><span class="bp-lbl">g01 (×${w.w01.toFixed(3)})</span><div class="vrow">${vecChips(activeLv.cornerGrads.g01, 6)}</div></div>
        <div class="bp-row"><span class="bp-lbl">g11 (×${w.w11.toFixed(3)})</span><div class="vrow">${vecChips(activeLv.cornerGrads.g11, 6)}</div></div>
      `;
      bp.innerHTML = mapGradsHtml;
    }

    function renderTracePanel() {
      const panel = rootEl.querySelector("#labTracePanel");
      const summary = window.EXP003_SUMMARY || {};
      const tr = summary.exp003c_trace;
      if (!tr || !tr.step_1_target_channels) {
        panel.innerHTML = `<div class="lp-head"><div><span class="badge">EXP-003-C</span> <b>PyTorch 单步优化实录</b></div><span class="dim">正在等待 summary.js 汇总数据...</span></div>`;
        return;
      }
      const sp = tr.sample_pixel;
      const fin = tr.step_2_to_4_grid_levels[tr.step_2_to_4_grid_levels.length - 1];
      panel.innerHTML = `
        <div class="lp-head">
          <div><span class="badge">EXP-003-C</span> <b>PyTorch 单次迭代完整 11 步数值追踪（${tr.material} @ 预训练 ${tr.pretrain_steps} 步）</b></div>
          <span class="mono ok-txt">Loss ${tr.step_8_total_loss_before.toFixed(6)} → ${tr.step_11_total_loss_after.toFixed(6)} (Δ=${tr.step_11_loss_delta.toExponential(2)})</span>
        </div>
        <p class="dim" style="font-size:13px;margin:4px 0 12px">
          采样像素 <code>(${sp.px}, ${sp.py})</code> · UV=<code>(${sp.u.toFixed(4)}, ${sp.v.toFixed(4)})</code> ·
          优化器 <code>Adam(lr_head=${tr.optimizer.lr_head}, lr_grid=${tr.optimizer.lr_grid})</code> ·
          最高层网格 (Res=${fin.resolution}) 四邻域权为 <code>[${fin.bilinear_weights.w00.toFixed(3)}, ${fin.bilinear_weights.w10.toFixed(3)}, ${fin.bilinear_weights.w01.toFixed(3)}, ${fin.bilinear_weights.w11.toFixed(3)}]</code>。
        </p>
        <div class="trace-cols">
          <div class="tc-card">
            <div class="tc-ttl">MLP 逐层参数与单步 Adam 权重变化</div>
            ${tr.step_6_mlp_layers.filter((l) => l.type === "Linear").map((l) => `
              <div class="tc-row mono"><span>Linear L${l.layer_index/2 + 1} [${l.in_dim}→${l.out_dim}]</span><span>‖∇W‖=${l.grad_weight_norm.toFixed(4)} · ‖ΔW‖=${l.weight_delta_l2.toExponential(2)}</span></div>
            `).join("")}
          </div>
          <div class="tc-card">
            <div class="tc-ttl">Finest Grid 四角点一次更新增量 ΔG</div>
            ${["v00", "v10", "v01", "v11"].map((ck) => `
              <div class="tc-row mono"><span>Corner ${ck}</span><span>[${fin.corner_deltas[ck].map((v) => (v >= 0 ? "+" : "") + v.toExponential(2)).join(", ")}]</span></div>
            `).join("")}
          </div>
        </div>
      `;
    }

    function renderRdPanel() {
      const panel = rootEl.querySelector("#labRdPanel");
      const summary = window.EXP003_SUMMARY || {};
      const rdRows = (summary.rd_summary || []).filter((r) => r.material === state.matName);
      const baseRows = (summary.baselines || []).filter((r) => r.material === state.matName && r.size === 256);
      if (!rdRows.length) {
        panel.innerHTML = `<div class="lp-head"><div><span class="badge">EXP-003-A</span> <b>独立 vs 联合表达 率失真曲线（${state.matName}）</b></div><span class="dim">完成 rdmain 阶段后自动显示真实多预算率失真曲线</span></div>`;
        return;
      }
      const colors = { model_a_equal: "#7f7f7f", model_a_prop: "#4C72B0", model_b: "#55A868", model_c: "#DD8452", model_d: "#C44E52" };
      const labels = { model_a_equal: "A (equal)", model_a_prop: "A (prop)", model_b: "B (shared grid)", model_c: "C (shared MLP)", model_d: "D (joint)" };
      const allPsnr = rdRows.map((r) => r.channel_weighted_psnr_mean).concat(baseRows.filter((b) => b.codec !== "raw_uncompressed_u8").map((b) => b.channel_weighted_psnr));
      const yMin = Math.floor(Math.min(...allPsnr) - 1);
      const yMax = Math.ceil(Math.max(...allPsnr) + 1);
      const W = 740, H = 230, padL = 52, padR = 20, padT = 16, padB = 34;
      const xMap = (bpp) => padL + ((Math.log2(Math.max(1.5, bpp)) - Math.log2(1.5)) / (Math.log2(36) - Math.log2(1.5))) * (W - padL - padR);
      const yMap = (p) => padT + (1 - (p - yMin) / Math.max(1, yMax - yMin)) * (H - padT - padB);

      let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;background:#0e1116;border-radius:8px">`;
      for (let g = 0; g <= 4; g++) {
        const pv = yMin + (g / 4) * (yMax - yMin);
        const yy = yMap(pv);
        svg += `<line x1="${padL}" y1="${yy}" x2="${W - padR}" y2="${yy}" stroke="#1f2530" stroke-width="1"/>`;
        svg += `<text x="${padL - 8}" y="${yy + 4}" fill="#8b93a3" font-size="10" font-family="monospace" text-anchor="end">${pv.toFixed(1)}</text>`;
      }
      for (const bx of [2, 4, 8, 16, 24, 32]) {
        const xx = xMap(bx);
        svg += `<line x1="${xx}" y1="${padT}" x2="${xx}" y2="${H - padB}" stroke="#191e27" stroke-width="1"/>`;
        svg += `<text x="${xx}" y="${H - 12}" fill="#8b93a3" font-size="10" font-family="monospace" text-anchor="middle">${bx} bpp</text>`;
      }
      for (const arch of Object.keys(colors)) {
        const pts = rdRows.filter((r) => r.model === arch).sort((a, b) => a.bpp_actual_mean - b.bpp_actual_mean);
        if (!pts.length) continue;
        const pstr = pts.map((p) => `${xMap(p.bpp_actual_mean).toFixed(1)},${yMap(p.channel_weighted_psnr_mean).toFixed(1)}`).join(" ");
        svg += `<polyline points="${pstr}" fill="none" stroke="${colors[arch]}" stroke-width="2.2"/>`;
        for (const p of pts) {
          svg += `<circle cx="${xMap(p.bpp_actual_mean).toFixed(1)}" cy="${yMap(p.channel_weighted_psnr_mean).toFixed(1)}" r="4" fill="${colors[arch]}"><title>${labels[arch]} @ ${p.bpp_actual_mean.toFixed(2)} bpp: ${p.channel_weighted_psnr_mean.toFixed(2)} dB</title></circle>`;
        }
      }
      const pcaPts = baseRows.filter((x) => x.codec === "pca_linear_u8").sort((a, b) => a.bpp_total - b.bpp_total);
      if (pcaPts.length) {
        const pstr = pcaPts.map((p) => `${xMap(p.bpp_total).toFixed(1)},${yMap(p.channel_weighted_psnr).toFixed(1)}`).join(" ");
        svg += `<polyline points="${pstr}" fill="none" stroke="#98c379" stroke-width="1.8" stroke-dasharray="5,4"/>`;
        for (const p of pcaPts) {
          svg += `<circle cx="${xMap(p.bpp_total).toFixed(1)}" cy="${yMap(p.channel_weighted_psnr).toFixed(1)}" r="3.2" fill="#98c379"><title>PCA+Linear @ ${p.bpp_total.toFixed(2)} bpp: ${p.channel_weighted_psnr.toFixed(2)} dB</title></circle>`;
        }
      }
      for (const b of baseRows.filter((x) => x.codec.startsWith("bcn_"))) {
        const xx = xMap(b.bpp_total).toFixed(1), yy = yMap(b.channel_weighted_psnr).toFixed(1);
        svg += `<rect x="${+xx - 4}" y="${+yy - 4}" width="8" height="8" fill="#ffb454" stroke="#000" stroke-width="0.8"><title>${b.codec} @ ${b.bpp_total.toFixed(2)} bpp: ${b.channel_weighted_psnr.toFixed(2)} dB</title></rect>`;
      }
      svg += `</svg>`;

      const leg = Object.keys(colors).map((k) => `<span class="mono" style="font-size:11px;color:${colors[k]}">● ${labels[k]}</span>`).join(" · ")
        + ` · <span class="mono" style="font-size:11px;color:#98c379">-- PCA+Linear</span>`
        + ` · <span class="mono" style="font-size:11px;color:#ffb454">■ BCn (High/Med/Packed)</span>`;
      panel.innerHTML = `
        <div class="lp-head">
          <div><span class="badge">EXP-003-A</span> <b>独立 vs 联合表达真实率失真曲线（${state.matName}, 3-seed mean）</b></div>
          <div>${leg}</div>
        </div>
        ${svg}
      `;
    }

    async function renderAll() {
      buildCkptTabs();
      renderPipelineBar();
      await ensureImagesLoaded(state.matName, state.ckptStep);
      renderMapsGrid();
      renderDynamicUV();
      renderTracePanel();
      renderRdPanel();
    }

    await renderAll();
  };
})();
