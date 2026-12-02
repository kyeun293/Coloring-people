/**
 * personParts.js — 사람 부위 분할 (MediaPipe selfie_multiclass_256x256)
 *
 * 출력: Uint8Array(w*h)  0 배경 / 1 머리카락 / 2 몸 피부 / 3 얼굴 피부 / 4 옷 / 5 기타(액세서리 등)
 * 실패하거나 결과가 이상하면 null → 부위 정보 없이(기존 방식으로) 진행
 */
import { FilesetResolver, ImageSegmenter }
  from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/vision_bundle.js';
import { refineParts, PART_CLASSES } from './partsRefine.js';

const WASM_URL  = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm';
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite';

let segmenterPromise = null;

function getSegmenter() {
  if (!segmenterPromise) {
    segmenterPromise = FilesetResolver.forVisionTasks(WASM_URL)
      .then(vision => ImageSegmenter.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MODEL_URL },
        runningMode: 'IMAGE',
        outputCategoryMask: true,
        outputConfidenceMasks: false,
      }))
      .catch(err => { console.warn('[parts] 부위 분할 모델 로드 실패, 부위 정보 없이 진행', err); return null; });
  }
  return segmenterPromise;
}

export function preloadPersonParts() { getSegmenter(); }

/** imageData와 같은 크기의 캔버스를 받아 부위 번호 지도를 돌려줌 */
export async function detectPersonParts(canvas) {
  const segmenter = await getSegmenter();
  if (!segmenter) return null;
  const { width: w, height: h } = canvas;
  let labels = null;
  try {
    // 콜백 안에서만 마스크가 유효하므로 그 자리에서 복사
    segmenter.segment(canvas, result => {
      const m = result.categoryMask;
      if (!m) return;
      const arr = m.getAsUint8Array ? m.getAsUint8Array() : m;
      if (arr.length === w * h) labels = Uint8Array.from(arr);
    });
  } catch (err) {
    console.warn('[parts] 부위 분할 실패, 부위 정보 없이 진행', err);
    return null;
  }
  if (!labels) return null;

  let person = 0, bad = 0;
  for (let i = 0; i < labels.length; i++) { if (labels[i] >= PART_CLASSES) bad++; else if (labels[i] !== 0) person++; }
  const ratio = person / labels.length;
  if (bad > 0 || ratio < 0.02 || ratio > 0.95) {
    console.log(`[parts] 사람 영역 ${Math.round(ratio * 100)}%(잘못된 값 ${bad}개) → 부위 정보 사용 안 함`);
    return null;
  }
  const out = refineParts(labels, w, h);
  const hist = new Int32Array(PART_CLASSES);
  for (let i = 0; i < out.length; i++) hist[out[i]]++;
  console.log('[parts] 비율%(배경/머리카락/몸피부/얼굴피부/옷/기타):', Array.from(hist, v => Math.round(v * 100 / out.length)).join(' / '));
  return out;
}
