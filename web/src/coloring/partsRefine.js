/**
 * partsRefine.js — 부위 분할 결과(클래스 번호 지도) 다듬기 (외부 의존 없음)
 *
 * 256×256 모델 출력을 화면 크기로 키우면 경계가 각지고 점 같은 잡음이 생긴다.
 *  1) 클래스별 가우시안 투표로 경계를 매끈하게 하고
 *  2) 작은 조각(잡음)은 가장 길게 맞닿은 이웃 클래스로 흡수한다.
 * (작은 조각을 남겨두면, 부위가 다른 구역끼리는 병합을 막기 때문에 쓸모없는 아주 작은 구역이 남는다)
 */
export const PART_CLASSES = 6;   // 0 배경, 1 머리카락, 2 몸 피부, 3 얼굴 피부, 4 옷, 5 기타(액세서리 등)

function gaussianBlur(src, w, h, sigma) {
  const r = Math.max(1, Math.ceil(3 * sigma)), k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let a = 0;
    for (let d = -r; d <= r; d++) a += src[y * w + Math.min(w - 1, Math.max(0, x + d))] * k[d + r];
    tmp[y * w + x] = a;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let a = 0;
    for (let d = -r; d <= r; d++) a += tmp[Math.min(h - 1, Math.max(0, y + d)) * w + x] * k[d + r];
    out[y * w + x] = a;
  }
  return out;
}

/** 클래스별 가우시안 투표(argmax)로 경계 매끈하게 */
export function smoothLabels(labels, w, h, sigma = 2.0) {
  const N = w * h, present = new Uint8Array(PART_CLASSES);
  for (let i = 0; i < N; i++) present[labels[i]] = 1;
  const best = new Float32Array(N).fill(-1), out = new Uint8Array(N);
  for (let c = 0; c < PART_CLASSES; c++) {
    if (!present[c]) continue;
    const ind = new Float32Array(N);
    for (let i = 0; i < N; i++) ind[i] = labels[i] === c ? 1 : 0;
    const g = sigma > 0 ? gaussianBlur(ind, w, h, sigma) : ind;
    for (let i = 0; i < N; i++) if (g[i] > best[i]) { best[i] = g[i]; out[i] = c; }
  }
  return out;
}

/** minArea 미만의 같은 클래스 연결 조각을 주변 다수 클래스로 흡수 */
export function removeSmallParts(labels, w, h, minArea) {
  const N = w * h, out = Uint8Array.from(labels), comp = new Int32Array(N).fill(-1), stack = new Int32Array(N);
  const comps = [];
  for (let s = 0; s < N; s++) {
    if (comp[s] !== -1) continue;
    const id = comps.length, c = out[s], px = []; let sp = 0;
    stack[sp++] = s; comp[s] = id;
    while (sp) {
      const p = stack[--sp]; px.push(p);
      const x = p % w;
      if (x > 0     && comp[p - 1] === -1 && out[p - 1] === c) { comp[p - 1] = id; stack[sp++] = p - 1; }
      if (x + 1 < w && comp[p + 1] === -1 && out[p + 1] === c) { comp[p + 1] = id; stack[sp++] = p + 1; }
      if (p >= w    && comp[p - w] === -1 && out[p - w] === c) { comp[p - w] = id; stack[sp++] = p - w; }
      if (p + w < N && comp[p + w] === -1 && out[p + w] === c) { comp[p + w] = id; stack[sp++] = p + w; }
    }
    comps.push({ c, px });
  }
  comps.sort((a, b) => a.px.length - b.px.length);
  for (const { c, px } of comps) {
    if (px.length >= minArea) break;
    const cnt = new Int32Array(PART_CLASSES);
    for (const p of px) {
      const x = p % w;
      if (x > 0     && out[p - 1] !== c) cnt[out[p - 1]]++;
      if (x + 1 < w && out[p + 1] !== c) cnt[out[p + 1]]++;
      if (p >= w    && out[p - w] !== c) cnt[out[p - w]]++;
      if (p + w < N && out[p + w] !== c) cnt[out[p + w]]++;
    }
    let best = -1, bv = 0;
    for (let k = 0; k < PART_CLASSES; k++) if (cnt[k] > bv) { bv = cnt[k]; best = k; }
    if (best >= 0) for (const p of px) out[p] = best;
  }
  return out;
}

export function refineParts(labels, w, h, { sigma = 2.0, minAreaRatio = 0.003 } = {}) {
  let out = smoothLabels(labels, w, h, sigma);
  out = removeSmallParts(out, w, h, Math.floor(w * h * minAreaRatio));
  return out;
}

/** 부위 지도 → 사람 확률(0/1) : 배경(0)이 아니면 사람 */
export function partsToPerson(parts) {
  const o = new Float32Array(parts.length);
  for (let i = 0; i < parts.length; i++) o[i] = parts[i] !== 0 ? 1 : 0;
  return o;
}
