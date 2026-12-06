// 손 랜드마크 규칙 기반 제스처(브이·주먹·집기) 판별
const dist = (a, b, aspect) => Math.hypot((a.x - b.x) * aspect, a.y - b.y);

const FINGERS = { index: [8, 6], middle: [12, 10], ring: [16, 14], pinky: [20, 18] };

function extended(hand, finger, aspect) {
  const [tip, pip] = FINGERS[finger];
  return dist(hand[0], hand[tip], aspect) > dist(hand[0], hand[pip], aspect) * 1.1;
}

function folded(hand, finger, aspect) {
  const [tip, pip] = FINGERS[finger];
  return dist(hand[0], hand[tip], aspect) < dist(hand[0], hand[pip], aspect);
}

export function pinchRatio(hand, aspect) {
  const size = dist(hand[0], hand[9], aspect) || 1e-6;
  return dist(hand[4], hand[8], aspect) / size;
}

export function isVSign(hand, aspect) {
  return extended(hand, 'index', aspect) && extended(hand, 'middle', aspect)
      && folded(hand, 'ring', aspect)    && folded(hand, 'pinky', aspect);
}

export function isFist(hand, aspect) {
  return folded(hand, 'index', aspect) && folded(hand, 'middle', aspect)
      && folded(hand, 'ring', aspect)  && folded(hand, 'pinky', aspect)
      && pinchRatio(hand, aspect) > 0.35;
}

export class PinchDetector {
  constructor() { this.on = false; }
  reset() { this.on = false; }
  update(hand, aspect) {
    const prev = this.on;
    if (!hand) {
      this.on = false;
    } else {
      const r = pinchRatio(hand, aspect);
      if (!this.on && r < 0.28) this.on = true;
      else if (this.on && r > 0.42) this.on = false;
    }
    return { on: this.on, started: !prev && this.on, ended: prev && !this.on };
  }
}

export class HoldTrigger {
  constructor(ms) { this.ms = ms; this.since = null; }
  reset() { this.since = null; }
  update(active, now) {
    if (!active) { this.since = null; return { progress: 0, fired: false }; }
    if (this.since === null) this.since = now;
    const progress = Math.min(1, (now - this.since) / this.ms);
    if (progress >= 1) { this.since = null; return { progress: 1, fired: true }; }
    return { progress, fired: false };
  }
}

export function videoRect(video, W, H) {
  const scale = Math.max(W / video.videoWidth, H / video.videoHeight);
  const w = video.videoWidth * scale, h = video.videoHeight * scale;
  return { x: (W - w) / 2, y: (H - h) / 2, w, h };
}

export function toScreen(lm, rect) {
  return { x: (1 - lm.x) * rect.w + rect.x, y: lm.y * rect.h + rect.y };
}
