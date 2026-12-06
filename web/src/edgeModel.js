// 엣지 모델 ONNX 추론. ?edge=hed|teed|dexined 로 선택 (기본 hed)
const modelUrl = (f) => new URL(`../models/${f}`, import.meta.url).href;

const MODELS = {
  hed:     { url: modelUrl('hed.onnx'), providers: ['webgpu', 'wasm'] },
  teed:    { url: modelUrl('edge_v2.onnx'), providers: ['wasm'] },
  dexined: { url: modelUrl('dexined.onnx'), providers: ['webgpu', 'wasm'] },
};
const ASKED = new URLSearchParams(location.search).get('edge') || 'hed';
export const EDGE_NAME = MODELS[ASKED] ? ASKED : 'hed';
const MODEL = MODELS[EDGE_NAME];
let sessionPromise = null;

function getSession() {
  if (!sessionPromise) {
    console.log(`[edge] 엣지 모델: ${EDGE_NAME} (${MODEL.url})`);
    sessionPromise = ort.InferenceSession.create(MODEL.url, { executionProviders: MODEL.providers })
      .catch(err => { console.warn('[edge] 모델 로드 실패, 색 기반으로만 진행', err); return null; });
  }
  return sessionPromise;
}

export function preloadEdgeModel() { getSession(); }

export async function detectEdges(imageData) {
  const session = await getSession();
  if (!session) return null;
  const { width: w, height: h, data } = imageData;
  const N = w * h;
  const input = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    input[i] = data[i * 4]; input[N + i] = data[i * 4 + 1]; input[2 * N + i] = data[i * 4 + 2];
  }
  try {
    const t0 = performance.now();
    const out = await session.run({ rgb: new ort.Tensor('float32', input, [1, 3, h, w]) });
    console.log(`[edge] ${EDGE_NAME} 추론 ${Math.round(performance.now() - t0)}ms`);
    return out.edge.data;
  } catch (err) {
    console.warn('[edge] 추론 실패, 색 기반으로만 진행', err);
    return null;
  }
}
