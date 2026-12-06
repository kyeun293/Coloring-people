// 카메라 + MediaPipe 손 추적 → 색칠 모드 루프
import { FilesetResolver, HandLandmarker }
  from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/vision_bundle.js';
import { ColoringMode } from './coloringMode.js';

const video  = document.getElementById('input-video');
const canvas = document.getElementById('main-canvas');
const coloring = new ColoringMode(canvas, canvas.getContext('2d'), video);

function resizeCanvas() {
  canvas.width  = window.innerWidth;
  canvas.height = window.innerHeight;
}
resizeCanvas();
window.addEventListener('resize', resizeCanvas);

async function openCamera() {
  const sizes = [[1280, 720], [1920, 1080], [960, 540], [848, 480], [640, 360]];
  for (const [w, h] of sizes) {
    try {
      return await navigator.mediaDevices.getUserMedia({
        video: { width: { exact: w }, height: { exact: h }, facingMode: 'user' },
      });
    } catch (err) {
      console.warn(`[camera] ${w}x${h} 실패:`, err.name);
    }
  }
  return navigator.mediaDevices.getUserMedia({ video: true });
}

async function init() {
  const stream = await openCamera();
  const track = stream.getVideoTracks()[0];
  const zoom = track.getCapabilities?.().zoom;
  if (zoom) track.applyConstraints({ advanced: [{ zoom: zoom.min }] }).catch(() => {});
  video.srcObject = stream;
  await new Promise(res => { video.onloadedmetadata = () => video.play().then(res); });

  const vision = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm'
  );
  const hands = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
      delegate: 'GPU',
    },
    runningMode: 'VIDEO',
    numHands: 2,
    minHandDetectionConfidence: 0.4,
    minHandPresenceConfidence: 0.4,
    minTrackingConfidence: 0.3,
  });

  let lastTime = -1;
  function loop() {
    requestAnimationFrame(loop);
    if (video.readyState < 2) return;
    const now = performance.now();
    if (now === lastTime) return;
    lastTime = now;
    coloring.update(hands.detectForVideo(video, now).landmarks, now);
  }
  loop();
}

init().catch(err => console.error('[app]', err));
