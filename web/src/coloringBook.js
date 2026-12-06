// 캡처 이미지 → 색칠판(구역·선) + 팔레트. 엣지 모델이 없으면 k-means로 대체
import { EDGE_NAME } from './edgeModel.js';

// segmentation/ 노트북 튜닝값
const WS_CFG = {
  pm_iters: 0,
  pm_K: 3.0,
  levels: 96,
  cost: 'edge',
  beta: 4.0,
  edge_sigma: 2.0,
  min_area_ratio: 0.002,
};
const N_REGIONS = 10;

// HED 기준 튜닝값과 다른 모델별 설정
const EDGE_OVERRIDES = {
  dexined: {
    ws: { pm_iters: 15, pm_K: 15.0, levels: 160, cost: 'color_edge', beta: 4.0, edge_sigma: 1.0 },
    decor: { hi: 0.42, lo: 0.22 },
  },
};
const OVR = EDGE_OVERRIDES[EDGE_NAME] || {};
const WS_CFG_ACTIVE = { ...WS_CFG, ...(OVR.ws || {}) };

const DECOR_SIGMA   = 2.0;
const DECOR_HI      = 0.40;
const DECOR_LO      = 0.20;
const DECOR_SPUR    = 10;
const DECOR_MIN_LEN = 60;
const PART_BOUNDARY = 1.0;
const PART_CLASSES  = 6;
const LINE_THICK    = 2;

const CHROMA_W       = 40;
const PALETTE_MIN_DE = 12;
const PALETTE_SAT    = 1.05;
const PALETTE_VAL    = 2.0;
const BG_EDGE     = 0.5;
const PERSON_PAD  = 4;
const LINK_DIST   = 20;
const LINK_ANGLE  = 70;
const RAY_ANGLE   = 20;
const LINK_BACK   = 6;

export function buildColoringBook(
  imageData,
  { K = 7, nRegions = N_REGIONS, cfg = null, minAreaRatio = 0.002, edges = null, person = null, parts = null } = {}
) {
  const { width: w, height: h, data } = imageData;
  const N = w * h;

  let regionMap, count, palette, regionColors = null;

  if (edges) {
    const personEff = person || (parts ? partsToPerson(parts) : null);
    let edgeProb = personEff ? applyPersonMask(edges, personEff, w, h) : edges;
    if (parts) edgeProb = addPartBoundaries(edgeProb, parts, w, h);

    const p = cfg ? { ...WS_CFG_ACTIVE, ...cfg } : WS_CFG_ACTIVE;
    const seg = segmentWatershedRAG(data, w, h, edgeProb, nRegions, p, parts);
    regionMap = seg.regionMap;
    count = seg.count;

    const colorInfo = extractRegionModePalette(data, regionMap, count, Math.max(K, 10));
    palette = colorInfo.palette;
    regionColors = colorInfo.regionColors;
  } else {
    const fb = buildKMeansFallback(data, w, h, K, minAreaRatio);
    regionMap = fb.regionMap;
    count = fb.count;
    palette = fb.palette;
  }

  const sizes = new Int32Array(count);
  for (let i = 0; i < N; i++) sizes[regionMap[i]]++;
  const regionStart = new Int32Array(count + 1);
  for (let r = 0; r < count; r++) regionStart[r + 1] = regionStart[r] + sizes[r];
  const regionPixels = new Int32Array(N);
  const cursor = regionStart.slice(0, count);
  for (let i = 0; i < N; i++) regionPixels[cursor[regionMap[i]]++] = i;

  const line = new Uint8Array(N);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x, r = regionMap[i];
      if (x + 1 < w && regionMap[i + 1] !== r) { line[i] = 1; if (LINE_THICK > 1) line[i + 1] = 1; }
      if (y + 1 < h && regionMap[i + w] !== r) { line[i] = 1; if (LINE_THICK > 1) line[i + w] = 1; }
    }
  }
  if (edges) {
    const personEff = person || (parts ? partsToPerson(parts) : null);
    const activeEdges = personEff ? applyPersonMask(edges, personEff, w, h) : edges;
    addDecorLines(line, activeEdges, w, h, Math.max(DECOR_MIN_LEN, Math.floor(N * 0.00015)));
  }

  const board = new ColoringBoard(w, h, regionMap, regionStart, regionPixels, line, palette);
  board.regionColors = regionColors;
  return board;
}

export class ColoringBoard {
  constructor(w, h, regionMap, regionStart, regionPixels, line, palette) {
    Object.assign(this, { w, h, regionMap, regionStart, regionPixels, line, palette });
    this.canvas = document.createElement('canvas');
    this.canvas.width = w; this.canvas.height = h;
    this.ctx = this.canvas.getContext('2d');
    this.image = this.ctx.createImageData(w, h);
    const d = this.image.data;
    for (let i = 0; i < w * h; i++) {
      const v = line[i] ? 35 : 255;
      d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = v;
      d[i * 4 + 3] = 255;
    }
    this.ctx.putImageData(this.image, 0, 0);
  }

  fillAt(u, v, [r, g, b]) {
    if (u < 0 || u >= 1 || v < 0 || v >= 1) return false;
    const id = this.regionMap[Math.floor(v * this.h) * this.w + Math.floor(u * this.w)];
    const d = this.image.data;
    for (let p = this.regionStart[id]; p < this.regionStart[id + 1]; p++) {
      const i = this.regionPixels[p];
      if (this.line[i]) continue;
      d[i * 4] = r; d[i * 4 + 1] = g; d[i * 4 + 2] = b;
    }
    this.ctx.putImageData(this.image, 0, 0);
    return true;
  }
}

function segmentWatershedRAG(rgba, w, h, edgeProb, nRegions, p, parts = null) {
  const N = w * h;

  let labs = rgbToLab(rgba, N);
  if (p.pm_iters > 0) {
    labs = pmDiffuse(labs, w, h, p.pm_iters, p.pm_K, 0.2);
  }

  const grad = getNormalizedGrad(edgeProb, w, h, p.edge_sigma, 10.0);

  const initLabels = wsInit(grad, w, h, p.levels);

  const minArea = Math.floor(N * (p.min_area_ratio || 0));
  const groups = parts ? groupsFromParts(initLabels, parts) : null;
  return runRAG(initLabels, w, h, labs, grad, {
    groups,
    mode: p.cost,
    beta: p.beta,
    gRef: 10.0,
    targetRegions: Math.max(1, Math.round(nRegions)),
    minArea,
  });
}

function rgbToLab(rgba, N) {
  const lin = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255.0;
    lin[i] = c > 0.04045 ? Math.pow((c + 0.055) / 1.055, 2.4) : c / 12.92;
  }
  const f = t => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16.0 / 116.0);

  const lab = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const r = lin[rgba[i * 4]];
    const g = lin[rgba[i * 4 + 1]];
    const b = lin[rgba[i * 4 + 2]];

    const x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.95047;
    const y = (0.212671 * r + 0.715160 * g + 0.072169 * b) / 1.00000;
    const z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.08883;

    const fy = f(y);
    lab[i * 3]     = 116.0 * fy - 16.0;
    lab[i * 3 + 1] = 500.0 * (f(x) - fy);
    lab[i * 3 + 2] = 200.0 * (fy - f(z));
  }
  return lab;
}

function pmDiffuse(lab, w, h, iters, K, lam = 0.2) {
  const N = w * h;
  const invK2 = 1.0 / (K * K);
  let a = new Float32Array(lab);
  const next = new Float32Array(N * 3);
  const tmp = new Float32Array(N * 3);
  const s = new Float32Array(N * 3);

  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const x0 = x > 0 ? x - 1 : 0;
        const x1 = x + 1 < w ? x + 1 : w - 1;
        const i = (y * w + x) * 3, i0 = (y * w + x0) * 3, i1 = (y * w + x1) * 3;
        for (let c = 0; c < 3; c++) tmp[i + c] = 0.25 * a[i0 + c] + 0.5 * a[i + c] + 0.25 * a[i1 + c];
      }
    }
    for (let y = 0; y < h; y++) {
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y + 1 < h ? y + 1 : h - 1;
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 3, i0 = (y0 * w + x) * 3, i1 = (y1 * w + x) * 3;
        for (let c = 0; c < 3; c++) s[i + c] = 0.25 * tmp[i0 + c] + 0.5 * tmp[i + c] + 0.25 * tmp[i1 + c];
      }
    }

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 3;
        let acc0 = 0, acc1 = 0, acc2 = 0;
        const step = (nx, ny) => {
          const ni = (ny * w + nx) * 3;
          const d0 = s[ni] - s[i], d1 = s[ni + 1] - s[i + 1], d2 = s[ni + 2] - s[i + 2];
          const g = 1.0 / (1.0 + (d0 * d0 + d1 * d1 + d2 * d2) * invK2);
          acc0 += g * (a[ni] - a[i]);
          acc1 += g * (a[ni + 1] - a[i + 1]);
          acc2 += g * (a[ni + 2] - a[i + 2]);
        };
        step(x + 1 < w ? x + 1 : w - 1, y);
        step(x > 0 ? x - 1 : 0, y);
        step(x, y + 1 < h ? y + 1 : h - 1);
        step(x, y > 0 ? y - 1 : 0);

        next[i]     = a[i]     + lam * acc0;
        next[i + 1] = a[i + 1] + lam * acc1;
        next[i + 2] = a[i + 2] + lam * acc2;
      }
    }
    a.set(next);
  }
  return a;
}

function getNormalizedGrad(edgeProb, w, h, sigma, gRef = 10.0) {
  const N = w * h;
  let e = new Float32Array(N);
  for (let i = 0; i < N; i++) e[i] = Math.min(1, Math.max(0, edgeProb[i]));

  if (sigma > 0) {
    e = gaussianBlur2D(e, w, h, sigma);
  }

  let maxVal = 0;
  for (let i = 0; i < N; i++) if (e[i] > maxVal) maxVal = e[i];
  const p99 = percentile99(e);
  const ref = Math.max(p99, 0.25 * maxVal, 1e-6);
  const scale = gRef / ref;

  const grad = new Float32Array(N);
  for (let i = 0; i < N; i++) grad[i] = e[i] * scale;
  return grad;
}

function gaussianBlur2D(src, w, h, sigma) {
  const r = Math.max(1, Math.ceil(3 * sigma));
  const kernel = new Float32Array(2 * r + 1);
  let sum = 0;
  for (let k = -r; k <= r; k++) {
    const v = Math.exp(-(k * k) / (2 * sigma * sigma));
    kernel[k + r] = v;
    sum += v;
  }
  for (let k = 0; k < kernel.length; k++) kernel[k] /= sum;

  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) {
        const xx = Math.min(w - 1, Math.max(0, x + k));
        acc += src[row + xx] * kernel[k + r];
      }
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) {
        const yy = Math.min(h - 1, Math.max(0, y + k));
        acc += tmp[yy * w + x] * kernel[k + r];
      }
      out[y * w + x] = acc;
    }
  }
  return out;
}

function percentile99(arr) {
  const sorted = Float32Array.from(arr).sort();
  const idx = 0.99 * (sorted.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return lo === hi ? sorted[lo] : sorted[lo] * (hi - idx) + sorted[hi] * (idx - lo);
}

function wsInit(grad, w, h, levels) {
  const N = w * h;
  let maxG = 0;
  for (let i = 0; i < N; i++) if (grad[i] > maxG) maxG = grad[i];
  let p99 = percentile99(grad);
  if (p99 <= 1e-6) p99 = maxG + 1e-6;

  const q = new Int32Array(N);
  const scale = (levels - 1) / p99;
  for (let i = 0; i < N; i++) {
    q[i] = Math.min(levels - 1, Math.floor(grad[i] * scale));
  }

  const labels = new Int32Array(N).fill(-1);
  const visited = new Uint8Array(N);
  const queue = new Int32Array(N);
  let numMarkers = 0;

  for (let i = 0; i < N; i++) {
    if (visited[i]) continue;
    const val = q[i];
    let head = 0, tail = 0;
    queue[tail++] = i;
    visited[i] = 1;
    let isMin = true;

    while (head < tail) {
      const p = queue[head++];
      const x = p % w;
      if (x > 0) {
        const nb = p - 1;
        if (q[nb] < val) isMin = false;
        else if (q[nb] === val && !visited[nb]) { visited[nb] = 1; queue[tail++] = nb; }
      }
      if (x + 1 < w) {
        const nb = p + 1;
        if (q[nb] < val) isMin = false;
        else if (q[nb] === val && !visited[nb]) { visited[nb] = 1; queue[tail++] = nb; }
      }
      if (p >= w) {
        const nb = p - w;
        if (q[nb] < val) isMin = false;
        else if (q[nb] === val && !visited[nb]) { visited[nb] = 1; queue[tail++] = nb; }
      }
      if (p + w < N) {
        const nb = p + w;
        if (q[nb] < val) isMin = false;
        else if (q[nb] === val && !visited[nb]) { visited[nb] = 1; queue[tail++] = nb; }
      }
    }

    if (isMin) {
      for (let k = 0; k < tail; k++) labels[queue[k]] = numMarkers;
      numMarkers++;
    }
  }

  if (numMarkers === 0) {
    labels.fill(0);
    return labels;
  }

  const buckets = Array.from({ length: levels }, () => []);
  const pushNb = (nb, lbl, curLv) => {
    if (labels[nb] === -1) {
      labels[nb] = lbl;
      const lv = q[nb] > curLv ? q[nb] : curLv;
      buckets[lv].push(nb);
    }
  };

  for (let i = 0; i < N; i++) {
    if (labels[i] !== -1) buckets[q[i]].push(i);
  }

  for (let lv = 0; lv < levels; lv++) {
    const b = buckets[lv];
    for (let head = 0; head < b.length; head++) {
      const p = b[head];
      const lbl = labels[p];
      const x = p % w;
      if (x > 0)     pushNb(p - 1, lbl, lv);
      if (x + 1 < w) pushNb(p + 1, lbl, lv);
      if (p >= w)    pushNb(p - w, lbl, lv);
      if (p + w < N) pushNb(p + w, lbl, lv);
    }
    b.length = 0;
  }

  for (let i = 0; i < N; i++) if (labels[i] === -1) labels[i] = 0;
  return labels;
}

function runRAG(initLabels, w, h, labs, grad, { mode, beta, gRef, targetRegions, minArea, groups = null }) {
  const N = w * h;
  let R = 0;
  for (let i = 0; i < N; i++) if (initLabels[i] + 1 > R) R = initLabels[i] + 1;

  const area = new Float64Array(R);
  const s0 = new Float64Array(R), s1 = new Float64Array(R), s2 = new Float64Array(R);
  for (let i = 0; i < N; i++) {
    const r = initLabels[i];
    area[r] += 1;
    s0[r] += labs[i * 3];
    s1[r] += labs[i * 3 + 1];
    s2[r] += labs[i * 3 + 2];
  }

  const adj = Array.from({ length: R }, () => new Map());
  const addEdge = (a, b, g) => {
    let e = adj[a].get(b);
    if (!e) {
      e = [0, 0];
      adj[a].set(b, e);
      adj[b].set(a, e);
    }
    e[0] += 1;
    e[1] += g;
  };

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const a = initLabels[i];
      if (x + 1 < w) {
        const b = initLabels[i + 1];
        if (a !== b) addEdge(a, b, 0.5 * (grad[i] + grad[i + 1]));
      }
      if (y + 1 < h) {
        const b = initLabels[i + w];
        if (a !== b) addEdge(a, b, 0.5 * (grad[i] + grad[i + w]));
      }
    }
  }

  const alive = new Uint8Array(R).fill(1);
  const parent = new Int32Array(R);
  for (let i = 0; i < R; i++) parent[i] = i;
  const ver = new Int32Array(R);
  let count = R;

  const costFn = (i, j, e) => {
    const ai = area[i], aj = area[j];
    const mn = ai < aj ? ai : aj;
    const bs = e[1] / e[0];
    if (mode === 'edge') return bs + 1e-3 / mn;

    const d0 = s0[i] / ai - s0[j] / aj;
    const d1 = s1[i] / ai - s1[j] / aj;
    const d2 = s2[i] / ai - s2[j] / aj;
    const dE2 = d0 * d0 + d1 * d1 + d2 * d2;
    const ef = 1.0 + beta * bs / gRef;
    const aw = (ai * aj) / (ai + aj);

    if (mode === 'ward')       return aw * dE2 + 1e-3 * mn;
    if (mode === 'ward_sqrt')  return (Math.sqrt(aw) * dE2 + 1e-3 * mn) * ef;
    if (mode === 'color')      return dE2 + 1e-3 / mn;
    if (mode === 'color_edge') return dE2 * ef + 1e-3 / mn;
    return (aw * dE2 + 1e-3 * mn) * ef;
  };

  const okPair = (a, b) => !groups || groups[a] === groups[b];

  const heap = [];
  const heapPush = item => {
    heap.push(item);
    let idx = heap.length - 1;
    while (idx > 0) {
      const pIdx = (idx - 1) >> 1;
      if (heap[pIdx].cost <= item.cost) break;
      heap[idx] = heap[pIdx];
      idx = pIdx;
    }
    heap[idx] = item;
  };
  const heapPop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      let idx = 0;
      const half = heap.length >> 1;
      while (idx < half) {
        let cIdx = (idx << 1) + 1;
        const rIdx = cIdx + 1;
        if (rIdx < heap.length && heap[rIdx].cost < heap[cIdx].cost) cIdx = rIdx;
        if (last.cost <= heap[cIdx].cost) break;
        heap[idx] = heap[cIdx];
        idx = cIdx;
      }
      heap[idx] = last;
    }
    return top;
  };

  const mergeRegions = (a, b, pushToHeap) => {
    const [i, j] = area[a] >= area[b] ? [a, b] : [b, a];
    area[i] += area[j];
    s0[i] += s0[j]; s1[i] += s1[j]; s2[i] += s2[j];
    alive[j] = 0;
    parent[j] = i;
    ver[i]++; ver[j]++;

    adj[i].delete(j);
    adj[j].delete(i);
    for (const [k, ej] of adj[j]) {
      adj[k].delete(j);
      const ei = adj[i].get(k);
      if (ei) {
        ei[0] += ej[0];
        ei[1] += ej[1];
      } else {
        adj[i].set(k, ej);
        adj[k].set(i, ej);
      }
    }
    adj[j].clear();
    count--;

    if (pushToHeap) {
      for (const [k, e] of adj[i]) {
        if (okPair(i, k)) heapPush({ cost: costFn(i, k, e), i, j: k, vi: ver[i], vj: ver[k] });
      }
    }
  };

  if (minArea > 0) {
    const small = [];
    for (let r = 0; r < R; r++) if (area[r] < minArea && adj[r].size > 0) small.push(r);
    small.sort((a, b) => area[a] - area[b]);
    for (const r of small) {
      if (alive[r] && area[r] < minArea && adj[r].size > 0) {
        let bestNb = -1, bestCost = Infinity, anyNb = -1, anyCost = Infinity;
        for (const [nb, e] of adj[r]) {
          const c = costFn(r, nb, e);
          if (c < anyCost) { anyCost = c; anyNb = nb; }
          if (okPair(r, nb) && c < bestCost) { bestCost = c; bestNb = nb; }
        }
        if (bestNb === -1) bestNb = anyNb;
        if (bestNb !== -1) mergeRegions(r, bestNb, false);
      }
    }
  }

  for (let i = 0; i < R; i++) {
    if (!alive[i]) continue;
    for (const [j, e] of adj[i]) {
      if (i < j && okPair(i, j)) heapPush({ cost: costFn(i, j, e), i, j, vi: ver[i], vj: ver[j] });
    }
  }

  while (count > targetRegions && heap.length > 0) {
    const { i, j, vi, vj } = heapPop();
    if (alive[i] && alive[j] && ver[i] === vi && ver[j] === vj) {
      mergeRegions(i, j, true);
    }
  }

  const findRoot = x => {
    while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  const remap = new Int32Array(R).fill(-1);
  let finalCount = 0;
  const regionMap = new Int32Array(N);
  for (let i = 0; i < N; i++) {
    const root = findRoot(initLabels[i]);
    if (remap[root] === -1) remap[root] = finalCount++;
    regionMap[i] = remap[root];
  }

  return { regionMap, count: finalCount };
}

function mulberry32(seed) {
  return () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

function kmeansLab(lab, wt, samples, K, iters) {
  const rnd = mulberry32(20240607), S = samples.length;
  K = Math.min(K, S);
  const C = new Float64Array(K * 3), d2 = new Float64Array(S).fill(Infinity);
  const setC = (k, i) => { C[k * 3] = lab[i * 3]; C[k * 3 + 1] = lab[i * 3 + 1]; C[k * 3 + 2] = lab[i * 3 + 2]; };
  setC(0, samples[Math.floor(rnd() * S)]);
  for (let k = 1; k < K; k++) {
    let tot = 0;
    for (let s = 0; s < S; s++) {
      const i = samples[s], dl = lab[i * 3] - C[(k - 1) * 3], da = lab[i * 3 + 1] - C[(k - 1) * 3 + 1], db = lab[i * 3 + 2] - C[(k - 1) * 3 + 2];
      d2[s] = Math.min(d2[s], dl * dl + da * da + db * db); tot += d2[s] * wt[i];
    }
    let pick = rnd() * tot, s = 0;
    for (; s < S - 1; s++) { pick -= d2[s] * wt[samples[s]]; if (pick <= 0) break; }
    setC(k, samples[s]);
  }
  const sum = new Float64Array(K * 3), sw = new Float64Array(K);
  for (let it = 0; it < iters; it++) {
    sum.fill(0); sw.fill(0);
    for (let s = 0; s < S; s++) {
      const i = samples[s], L = lab[i * 3], A = lab[i * 3 + 1], B = lab[i * 3 + 2];
      let best = 0, bd = Infinity;
      for (let k = 0; k < K; k++) { const dl = L - C[k * 3], da = A - C[k * 3 + 1], db = B - C[k * 3 + 2], d = dl * dl + da * da + db * db; if (d < bd) { bd = d; best = k; } }
      sum[best * 3] += L * wt[i]; sum[best * 3 + 1] += A * wt[i]; sum[best * 3 + 2] += B * wt[i]; sw[best] += wt[i];
    }
    for (let k = 0; k < K; k++) {
      if (sw[k] > 0) { C[k * 3] = sum[k * 3] / sw[k]; C[k * 3 + 1] = sum[k * 3 + 1] / sw[k]; C[k * 3 + 2] = sum[k * 3 + 2] / sw[k]; }
      else setC(k, samples[Math.floor(rnd() * S)]);
    }
  }
  return { C, K };
}

function tweakColor([r, g, b]) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  let hh = 0;
  if (d) hh = mx === r ? ((g - b) / d + 6) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
  const s = Math.min(1, (mx ? d / mx : 0) * PALETTE_SAT), v = Math.min(255, mx * PALETTE_VAL);
  const f = n => { const k = (n + hh) % 6; return v * (1 - s * Math.max(0, Math.min(k, 4 - k, 1))); };
  return [Math.round(f(5)), Math.round(f(3)), Math.round(f(1))];
}

function extractRegionModePalette(rgba, regionMap, count, maxPalette = 10) {
  const N = regionMap.length, lab = rgbToLab(rgba, N), wt = new Float32Array(N);
  for (let i = 0; i < N; i++) wt[i] = 1 + Math.hypot(lab[i * 3 + 1], lab[i * 3 + 2]) / CHROMA_W;

  const stride = Math.max(1, Math.floor(N / 6000)), samples = [];
  for (let i = 0; i < N; i += stride) samples.push(i);
  const { C, K } = kmeansLab(lab, wt, samples, Math.max(2, maxPalette), 12);

  const nearest = (cs, nk, i) => {
    let best = 0, bd = Infinity;
    for (let k = 0; k < nk; k++) { const dl = lab[i * 3] - cs[k * 3], da = lab[i * 3 + 1] - cs[k * 3 + 1], db = lab[i * 3 + 2] - cs[k * 3 + 2], d = dl * dl + da * da + db * db; if (d < bd) { bd = d; best = k; } }
    return best;
  };
  const area = new Float64Array(K), rs = new Float64Array(K), gs = new Float64Array(K), bs = new Float64Array(K);
  for (let i = 0; i < N; i++) { const k = nearest(C, K, i); area[k]++; rs[k] += rgba[i * 4]; gs[k] += rgba[i * 4 + 1]; bs[k] += rgba[i * 4 + 2]; }
  const order = [...Array(K).keys()].filter(k => area[k] >= N * 0.003).sort((a, b) => area[b] - area[a]);
  const keep = [];
  for (const k of order) {
    const dup = keep.some(j => Math.hypot(C[k * 3] - C[j * 3], C[k * 3 + 1] - C[j * 3 + 1], C[k * 3 + 2] - C[j * 3 + 2]) < PALETTE_MIN_DE);
    if (!dup) keep.push(k);
  }
  if (!keep.length) keep.push(order[0] ?? 0);
  const pc = new Float64Array(keep.length * 3);
  keep.forEach((k, j) => { pc[j * 3] = C[k * 3]; pc[j * 3 + 1] = C[k * 3 + 1]; pc[j * 3 + 2] = C[k * 3 + 2]; });
  const palette = keep.map(k => tweakColor([rs[k] / area[k], gs[k] / area[k], bs[k] / area[k]]));

  const P = keep.length, votes = new Float64Array(count * P);
  for (let i = 0; i < N; i++) votes[regionMap[i] * P + nearest(pc, P, i)] += wt[i];
  const regionColors = new Array(count);
  for (let r = 0; r < count; r++) {
    let best = -1, bv = 0;
    for (let j = 0; j < P; j++) if (votes[r * P + j] > bv) { bv = votes[r * P + j]; best = j; }
    regionColors[r] = best < 0 ? [255, 255, 255] : palette[best].slice();
  }
  return { palette, regionColors };
}

function buildKMeansFallback(rgba, w, h, K, minAreaRatio) {
  const N = w * h;
  const rgb = boxBlur(rgba, w, h, 2);
  const { centers, labels } = kmeans(rgb, N, K);
  modeFilter(labels, w, h, K);
  modeFilter(labels, w, h, K);

  const zeroCut = new Uint8Array(N);
  const comp = components(labels, w, h, zeroCut);
  const uf = new UnionFind(comp.count);
  const minArea = Math.max(40, Math.floor(N * minAreaRatio));
  for (let pass = 0; pass < 6; pass++) {
    if (!absorbSmallRegions(comp.map, w, h, uf, minArea)) break;
  }
  const { regionMap, count } = relabel(comp.map, uf);

  const usage = new Array(K).fill(0);
  for (let i = 0; i < N; i++) usage[labels[i]]++;
  const palette = [...Array(K).keys()]
    .filter(k => usage[k] > 0)
    .sort((a, b) => usage[b] - usage[a])
    .map(k => [0, 1, 2].map(c => Math.round(centers[k * 3 + c])));

  return { regionMap, count, palette };
}

function boxBlur(src, w, h, passes) {
  const N = w * h;
  let a = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) { a[i*3] = src[i*4]; a[i*3+1] = src[i*4+1]; a[i*3+2] = src[i*4+2]; }
  let b = new Float32Array(N * 3);
  for (let p = 0; p < passes; p++) {
    for (const [dx, dy] of [[1, 0], [0, 1]]) {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const x0 = Math.max(0, x - dx), x1 = Math.min(w - 1, x + dx);
          const y0 = Math.max(0, y - dy), y1 = Math.min(h - 1, y + dy);
          const i = (y * w + x) * 3, i0 = (y0 * w + x0) * 3, i1 = (y1 * w + x1) * 3;
          for (let c = 0; c < 3; c++) b[i + c] = (a[i0 + c] + a[i + c] + a[i1 + c]) / 3;
        }
      }
      [a, b] = [b, a];
    }
  }
  return a;
}

function kmeans(rgb, N, K, iters = 12) {
  const S = Math.min(5000, N), step = N / S;
  const sample = new Float32Array(S * 3);
  for (let s = 0; s < S; s++) {
    const p = Math.floor(s * step) * 3;
    sample[s*3] = rgb[p]; sample[s*3+1] = rgb[p+1]; sample[s*3+2] = rgb[p+2];
  }
  const d2 = (arr, i, C, k) => {
    const dr = arr[i] - C[k*3], dg = arr[i+1] - C[k*3+1], db = arr[i+2] - C[k*3+2];
    return dr*dr + dg*dg + db*db;
  };
  const C = new Float32Array(K * 3);
  const first = Math.floor(S / 2);
  C.set(sample.subarray(first * 3, first * 3 + 3), 0);
  const D = new Float32Array(S).fill(Infinity);
  for (let k = 1; k < K; k++) {
    let total = 0;
    for (let s = 0; s < S; s++) { D[s] = Math.min(D[s], d2(sample, s*3, C, k-1)); total += D[s]; }
    let pick = Math.floor(Math.random() * S);
    if (total > 0) {
      let t = Math.random() * total;
      for (let s = 0; s < S; s++) { t -= D[s]; if (t <= 0) { pick = s; break; } }
    }
    C.set(sample.subarray(pick * 3, pick * 3 + 3), k * 3);
  }
  const nearest = (arr, i) => {
    let best = 0, bd = Infinity;
    for (let k = 0; k < K; k++) { const d = d2(arr, i, C, k); if (d < bd) { bd = d; best = k; } }
    return best;
  };
  for (let it = 0; it < iters; it++) {
    const sum = new Float64Array(K * 3), cnt = new Uint32Array(K);
    for (let s = 0; s < S; s++) {
      const k = nearest(sample, s * 3);
      sum[k*3] += sample[s*3]; sum[k*3+1] += sample[s*3+1]; sum[k*3+2] += sample[s*3+2]; cnt[k]++;
    }
    for (let k = 0; k < K; k++) {
      if (!cnt[k]) continue;
      C[k*3] = sum[k*3] / cnt[k]; C[k*3+1] = sum[k*3+1] / cnt[k]; C[k*3+2] = sum[k*3+2] / cnt[k];
    }
  }
  const labels = new Uint8Array(N);
  for (let i = 0; i < N; i++) labels[i] = nearest(rgb, i * 3);
  return { centers: C, labels };
}

function modeFilter(labels, w, h, K) {
  const out = labels.slice();
  const cnt = new Uint8Array(K);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      cnt.fill(0);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) cnt[labels[(y+dy)*w + x+dx]]++;
      let best = labels[y*w + x];
      for (let k = 0; k < K; k++) if (cnt[k] > cnt[best]) best = k;
      out[y*w + x] = best;
    }
  }
  labels.set(out);
}

function components(labels, w, h, cut) {
  const N = w * h;
  const map = new Int32Array(N).fill(-1);
  const stack = new Int32Array(N);
  let count = 0;
  for (let i = 0; i < N; i++) {
    if (map[i] !== -1 || cut[i]) continue;
    const l = labels[i];
    let sp = 0;
    stack[sp++] = i; map[i] = count;
    while (sp) {
      const p = stack[--sp];
      const x = p % w;
      if (x > 0     && map[p-1] === -1 && !cut[p-1] && labels[p-1] === l) { map[p-1] = count; stack[sp++] = p-1; }
      if (x < w - 1 && map[p+1] === -1 && !cut[p+1] && labels[p+1] === l) { map[p+1] = count; stack[sp++] = p+1; }
      if (p >= w    && map[p-w] === -1 && !cut[p-w] && labels[p-w] === l) { map[p-w] = count; stack[sp++] = p-w; }
      if (p + w < N && map[p+w] === -1 && !cut[p+w] && labels[p+w] === l) { map[p+w] = count; stack[sp++] = p+w; }
    }
    count++;
  }
  if (count === 0) { map.fill(0); count = 1; }
  return { map, count };
}

class UnionFind {
  constructor(n) { this.parent = new Int32Array(n); for (let i = 0; i < n; i++) this.parent[i] = i; }
  find(a) {
    const p = this.parent;
    while (p[a] !== a) { p[a] = p[p[a]]; a = p[a]; }
    return a;
  }
  union(a, b) { a = this.find(a); b = this.find(b); if (a !== b) this.parent[a] = b; return a !== b; }
}

function forEachBoundary(map, w, h, uf, fn) {
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x, a = uf.find(map[i]);
      if (x + 1 < w) { const b = uf.find(map[i + 1]); if (a !== b) fn(a, b, i); }
      if (y + 1 < h) { const b = uf.find(map[i + w]); if (a !== b) fn(a, b, i); }
    }
  }
}

function absorbSmallRegions(map, w, h, uf, minArea) {
  const n = uf.parent.length;
  const size = new Int32Array(n);
  for (let i = 0; i < map.length; i++) size[uf.find(map[i])]++;

  const contact = new Map();
  const add = (s, o) => {
    if (size[s] >= minArea) return;
    let m = contact.get(s);
    if (!m) contact.set(s, m = new Map());
    m.set(o, (m.get(o) ?? 0) + 1);
  };
  forEachBoundary(map, w, h, uf, (a, b) => { add(a, b); add(b, a); });
  if (!contact.size) return false;

  const target = [];
  for (const [s, m] of contact) {
    let best = -1, bv = 0;
    for (const [o, v] of m) if (v > bv) { bv = v; best = o; }
    target.push([s, best]);
  }
  let changed = false;
  for (const [s, t] of target) changed = uf.union(s, t) || changed;
  return changed;
}

function relabel(map, uf) {
  const N = map.length;
  const id = new Int32Array(uf.parent.length).fill(-1);
  const regionMap = new Int32Array(N);
  let count = 0;
  for (let i = 0; i < N; i++) {
    const r = uf.find(map[i]);
    if (id[r] === -1) id[r] = count++;
    regionMap[i] = id[r];
  }
  return { regionMap, count };
}

function maxFilter(src, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = 0;
      for (let k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) m = Math.max(m, src[y * w + k]);
      tmp[y * w + x] = m;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = 0;
      for (let k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) m = Math.max(m, tmp[k * w + x]);
      out[y * w + x] = m;
    }
  }
  return out;
}

function partsToPerson(parts) {
  const o = new Float32Array(parts.length);
  for (let i = 0; i < parts.length; i++) o[i] = parts[i] !== 0 ? 1 : 0;
  return o;
}

function addPartBoundaries(edges, parts, w, h) {
  const N = w * h, out = Float32Array.from(edges);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (x + 1 < w && parts[i] !== parts[i + 1]) { out[i] = Math.max(out[i], PART_BOUNDARY); out[i + 1] = Math.max(out[i + 1], PART_BOUNDARY); }
      if (y + 1 < h && parts[i] !== parts[i + w]) { out[i] = Math.max(out[i], PART_BOUNDARY); out[i + w] = Math.max(out[i + w], PART_BOUNDARY); }
    }
  }
  return out;
}

function groupsFromParts(init, parts) {
  const N = init.length;
  let R = 0;
  for (let i = 0; i < N; i++) if (init[i] + 1 > R) R = init[i] + 1;
  const votes = new Int32Array(R * PART_CLASSES);
  for (let i = 0; i < N; i++) votes[init[i] * PART_CLASSES + (parts[i] < PART_CLASSES ? parts[i] : 0)]++;
  const groups = new Int32Array(R);
  for (let r = 0; r < R; r++) {
    let best = 0, bv = -1;
    for (let c = 0; c < PART_CLASSES; c++) if (votes[r * PART_CLASSES + c] > bv) { bv = votes[r * PART_CLASSES + c]; best = c; }
    groups[r] = best;
  }
  return groups;
}

function applyPersonMask(edges, person, w, h) {
  const N = w * h;
  const near = maxFilter(person, w, h, PERSON_PAD);
  const out = new Float32Array(N);
  for (let i = 0; i < N; i++) out[i] = near[i] > 0.5 ? edges[i] : edges[i] * BG_EDGE;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x, inside = person[i] > 0.5;
      if ((x + 1 < w && (person[i + 1] > 0.5) !== inside) || (y + 1 < h && (person[i + w] > 0.5) !== inside)) out[i] = 1;
    }
  }
  return out;
}

function skeletonize(m, w, h) {
  const del = [];
  for (let changed = true; changed;) {
    changed = false;
    for (let step = 0; step < 2; step++) {
      del.length = 0;
      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
          const i = y * w + x;
          if (!m[i]) continue;
          const p2 = m[i - w], p3 = m[i - w + 1], p4 = m[i + 1], p5 = m[i + w + 1],
                p6 = m[i + w], p7 = m[i + w - 1], p8 = m[i - 1], p9 = m[i - w - 1];
          const B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
          if (B < 2 || B > 6) continue;
          const A = (!p2 && p3) + (!p3 && p4) + (!p4 && p5) + (!p5 && p6) +
                    (!p6 && p7) + (!p7 && p8) + (!p8 && p9) + (!p9 && p2);
          if (A !== 1) continue;
          if (step === 0 ? (p2 && p4 && p6) || (p4 && p6 && p8) : (p2 && p4 && p8) || (p2 && p6 && p8)) continue;
          del.push(i);
        }
      }
      for (const i of del) m[i] = 0;
      if (del.length) changed = true;
    }
  }
}

function linkEndpoints(m, w, h) {
  const at = (x, y) => x >= 0 && y >= 0 && x < w && y < h && m[y * w + x];
  const isEnd = (x, y) => {
    let c = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if ((dx || dy) && at(x + dx, y + dy)) c++;
    return c === 1;
  };
  const ends = [];
  const traceLen = Math.max(LINK_BACK, 2 * LINK_DIST);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!m[y * w + x] || !isEnd(x, y)) continue;
      const own = new Set([y * w + x]);
      let cx = x, cy = y, bx = x, by = y;
      for (let k = 1; k <= traceLen; k++) {
        let moved = false;
        for (let dy = -1; dy <= 1 && !moved; dy++) for (let dx = -1; dx <= 1 && !moved; dx++) {
          const nx = cx + dx, ny = cy + dy;
          if ((dx || dy) && at(nx, ny) && !own.has(ny * w + nx)) { own.add(ny * w + nx); cx = nx; cy = ny; moved = true; }
        }
        if (!moved) break;
        if (k <= LINK_BACK) { bx = cx; by = cy; }
      }
      const vx = x - bx, vy = y - by, n = Math.hypot(vx, vy);
      if (n) ends.push({ x, y, dx: vx / n, dy: vy / n, own });
    }
  }

  const used = new Uint8Array(ends.length);
  const draw = (x0, y0, x1, y1) => {
    const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1, ddx = Math.abs(x1 - x0), ddy = -Math.abs(y1 - y0);
    let err = ddx + ddy;
    for (;;) {
      m[y0 * w + x0] = 1;
      if (x0 === x1 && y0 === y1) break;
      const e2 = 2 * err;
      if (e2 >= ddy) { err += ddy; x0 += sx; }
      if (e2 <= ddx) { err += ddx; y0 += sy; }
    }
  };

  const cosLim = Math.cos(LINK_ANGLE * Math.PI / 180);
  const pairs = [];
  for (let i = 0; i < ends.length; i++) {
    for (let j = i + 1; j < ends.length; j++) {
      const a = ends[i], b = ends[j];
      const vx = b.x - a.x, vy = b.y - a.y, d = Math.hypot(vx, vy);
      if (!d || d > LINK_DIST || a.own.has(b.y * w + b.x)) continue;
      if ((a.dx * vx + a.dy * vy) / d >= cosLim && -(b.dx * vx + b.dy * vy) / d >= cosLim) pairs.push([d, i, j]);
    }
  }
  pairs.sort((p, q) => p[0] - q[0]);
  for (const [, i, j] of pairs) {
    if (used[i] || used[j]) continue;
    used[i] = used[j] = 1;
    draw(ends[i].x, ends[i].y, ends[j].x, ends[j].y);
  }

  const orig = m.slice();
  const rays = [];
  for (let k = 0; k < 9; k++) rays.push((-RAY_ANGLE + k * RAY_ANGLE / 4) * Math.PI / 180);
  ends.forEach((e, i) => {
    if (used[i]) return;
    for (let t = 2; t <= LINK_DIST; t++) {
      for (const a of rays) {
        const c = Math.cos(a), s = Math.sin(a);
        const px = Math.round(e.x + (e.dx * c - e.dy * s) * t), py = Math.round(e.y + (e.dx * s + e.dy * c) * t);
        if (px >= 0 && py >= 0 && px < w && py < h && orig[py * w + px] && !e.own.has(py * w + px)) {
          draw(e.x, e.y, px, py);
          return;
        }
      }
    }
  });
}

function hysteresis(src, w, h, lo, hi) {
  const N = w * h, out = new Uint8Array(N), stack = new Int32Array(N);
  let sp = 0;
  for (let i = 0; i < N; i++) if (src[i] >= hi) { out[i] = 1; stack[sp++] = i; }
  while (sp) {
    const p = stack[--sp], px = p % w, py = (p - px) / w;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const qx = px + dx, qy = py + dy;
      if (qx < 0 || qy < 0 || qx >= w || qy >= h) continue;
      const q = qy * w + qx;
      if (!out[q] && src[q] >= lo) { out[q] = 1; stack[sp++] = q; }
    }
  }
  return out;
}

function pruneSpurs(m, w, h, L) {
  const N = w * h, orig = m.slice();
  const nb = (a, i) => {
    const x = i % w, y = (i - x) / w; let c = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy) continue;
      const xx = x + dx, yy = y + dy;
      if (xx >= 0 && yy >= 0 && xx < w && yy < h && a[yy * w + xx]) c++;
    }
    return c;
  };
  for (let k = 0; k < L; k++) {
    const del = [];
    for (let i = 0; i < N; i++) if (m[i] && nb(m, i) === 1) del.push(i);
    if (!del.length) break;
    for (const i of del) m[i] = 0;
  }
  const grown = new Uint8Array(N); let front = [];
  for (let i = 0; i < N; i++) if (m[i] && nb(m, i) === 1) { grown[i] = 1; front.push(i); }
  for (let k = 0; k < L && front.length; k++) {
    const next = [];
    for (const p of front) {
      const px = p % w, py = (p - px) / w;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const qx = px + dx, qy = py + dy;
        if (qx < 0 || qy < 0 || qx >= w || qy >= h) continue;
        const q = qy * w + qx;
        if (orig[q] && !m[q] && !grown[q]) { grown[q] = 1; next.push(q); }
      }
    }
    front = next;
  }
  for (let i = 0; i < N; i++) if (grown[i]) m[i] = 1;
}

function addDecorLines(line, edges, w, h, minLen) {
  const N = w * h;
  const nearBoundary = maxFilter(Float32Array.from(line), w, h, 2);
  const es = DECOR_SIGMA > 0 ? gaussianBlur2D(edges, w, h, DECOR_SIGMA) : edges;
  const keep = hysteresis(es, w, h, OVR.decor?.lo ?? DECOR_LO, OVR.decor?.hi ?? DECOR_HI);
  skeletonize(keep, w, h);
  if (DECOR_SPUR > 0) pruneSpurs(keep, w, h, DECOR_SPUR);
  linkEndpoints(keep, w, h);
  for (let i = 0; i < N; i++) if (nearBoundary[i]) keep[i] = 0;

  const seen = new Uint8Array(N), stack = new Int32Array(N), piece = [];
  for (let i = 0; i < N; i++) {
    if (!keep[i] || seen[i]) continue;
    let sp = 0; piece.length = 0;
    stack[sp++] = i; seen[i] = 1;
    while (sp) {
      const p = stack[--sp]; piece.push(p);
      const px = p % w, py = (p - px) / w;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const qx = px + dx, qy = py + dy;
        if (qx < 0 || qy < 0 || qx >= w || qy >= h) continue;
        const q = qy * w + qx;
        if (keep[q] && !seen[q]) { seen[q] = 1; stack[sp++] = q; }
      }
    }
    if (piece.length >= minLen) for (const p of piece) {
      line[p] = 1;
      if (LINE_THICK > 1) { const px = p % w; if (px + 1 < w) line[p + 1] = 1; if (p + w < N) line[p + w] = 1; }
    }
  }
}
