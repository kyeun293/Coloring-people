// MediaPipe Multiclass Selfie Segmenter → 사람 마스크(0 배경, 1~5 사람)
import { FilesetResolver, ImageSegmenter }
  from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/vision_bundle.js';

const WASM_URL  = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm';
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite';

let segmenterPromise = null;

function getSegmenter() {
  if (!segmenterPromise) {
    segmenterPromise = FilesetResolver.forVisionTasks(WASM_URL)
      .then(vision => ImageSegmenter.createFromOptions(vision, {
        baseOptions: { modelAssetPath: MODEL_URL },
        runningMode: 'IMAGE',
        outputConfidenceMasks: false,
        outputCategoryMask: true,
      }))
      .catch(err => { console.warn('[person] 부위 분할 모델 로드 실패, 마스크 없이 진행', err); return null; });
  }
  return segmenterPromise;
}

export function preloadPersonMask() { getSegmenter(); }

export async function detectPerson(canvas) {
  const segmenter = await getSegmenter();
  if (!segmenter) return null;
  const { width: w, height: h } = canvas;
  let mask = null;
  try {
    segmenter.segment(canvas, result => {
      const m = result.categoryMask;
      if (!m) return;
      const arr = m.getAsUint8Array ? m.getAsUint8Array() : m;
      if (arr.length === w * h) mask = Uint8Array.from(arr);
    });
  } catch (err) {
    console.warn('[person] 부위 분할 실패, 마스크 없이 진행', err);
    return null;
  }
  if (!mask) return null;

  let sum = 0;
  for (let i = 0; i < mask.length; i++) sum += mask[i] > 0 ? 1 : 0;
  const ratio = sum / mask.length;
  if (ratio < 0.02 || ratio > 0.95) {
    console.log(`[person] 사람 영역 ${Math.round(ratio * 100)}% → 마스크 사용 안 함`);
    return null;
  }
  return mask;
}
