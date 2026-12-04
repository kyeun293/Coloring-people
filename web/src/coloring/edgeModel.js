/**
 * edgeModel.js — 엣지 모델 웹 추론
 *
 * 주소 뒤 ?edge= 로 모델 선택 (예: http://localhost:5500/?edge=teed)
 *   hed     (기본) BSDS로 파인튜닝한 HED(ml/export_hed.py)        → /models/hed.onnx
 *                  coloringBook.js의 WS_CFG가 이 모델의 확률맵 기준으로 튜닝돼 있음
 *   teed    학습된 TEED(ml/train_edge.py)                         → /models/edge_v2.onnx
 *   dexined 공개 사전학습 DexiNed, 비교용(ml/export_dexined.py)   → /models/dexined.onnx
 *
 * 입력: ImageData (480x360 — HED·DexiNed ONNX는 이 크기로 고정해서 내보냄)
 * 출력: Float32Array(w*h), 각 픽셀이 경계일 확률 0~1
 * 모델이 없거나 실패하면 null → coloringBook은 기존 색 기반 방식으로만 동작
 */

// 모델 경로는 이 파일 위치 기준(web/src/coloring → web/models)으로 계산 → 서버를 어느 폴더에서 띄워도 동작
// (VS Code Live Server로 레포 전체를 열고 web/index.html을 Go Live 해도 됨)
const modelUrl = (f) => new URL(`../../models/${f}`, import.meta.url).href;

const MODELS = {
  // HED(VGG16, 약 56MB, 1,470만 파라미터)도 가능하면 WebGPU, 안 되면 WASM(CPU)
  hed:     { url: modelUrl('hed.onnx'), providers: ['webgpu', 'wasm'] },
  teed:    { url: modelUrl('edge_v2.onnx'), providers: ['wasm'] },
  // DexiNed는 무거워서(약 140MB, 3,500만 파라미터) 가능하면 WebGPU, 안 되면 WASM(CPU)
  dexined: { url: modelUrl('dexined.onnx'), providers: ['webgpu', 'wasm'] },
};
const ASKED = new URLSearchParams(location.search).get('edge') || 'hed';
/** 실제로 쓰는 모델 이름 (모르는 값이면 hed). coloringBook.js가 모델별 튜닝값을 고를 때 씀 */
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

/** 앱 시작 시 미리 불러두기 (첫 촬영 지연 줄이기) */
export function preloadEdgeModel() { getSession(); }

export async function detectEdges(imageData) {
  const session = await getSession();
  if (!session) return null;
  const { width: w, height: h, data } = imageData;
  const N = w * h;
  const input = new Float32Array(3 * N);   // NCHW, RGB 0~255 (정규화는 모델 안에서)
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
