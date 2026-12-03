"""
export_dexined.py — 공개 사전학습 DexiNed(kornia, BIPED 학습)를 웹 앱용 ONNX로 내보내기

  pip install torch kornia onnx onnxruntime
  python3 ml/export_dexined.py            # → ml/models/dexined.onnx, web/models/dexined.onnx

웹 앱의 edgeModel.js와 같은 입출력 규칙을 따른다 (edge_v2.onnx와 바꿔 끼울 수 있음).
  입력  'rgb' : (1, 3, 360, 480) float32, RGB 0~255   ← coloringMode.js의 PROC_W=480, 4:3 캡처 크기
  출력  'edge': (1, 1, 360, 480) float32, 엣지 확률 0~1
전처리·후처리는 edge/edge_coloring.py의 detect_dexined와 같다.
  RGB → BGR, BGR 평균 빼기 → 16의 배수(368×480)로 리사이즈 → DexiNed → fuse 출력
  → 원래 크기로 리사이즈 → sigmoid → 이미지별 최소~최대 정규화
DexiNed는 무거운 모델이라(약 3,500만 파라미터) 입력 크기를 360×480으로 고정해서 내보낸다.
"""
import os, shutil
import numpy as np
import torch
import torch.nn.functional as F

try:
    from kornia.models.dexined import DexiNed          # kornia ≥ 0.8
except ImportError:
    from kornia.filters import DexiNed                 # 예전 kornia

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, 'models')
WEB_DIR = os.path.join(HERE, '..', 'web', 'models')
ONNX_PATH = os.path.join(MODEL_DIR, 'dexined.onnx')

H, W = 360, 480                   # 앱이 보내는 크기
H16, W16 = 368, 480               # DexiNed 입력은 16의 배수
BGR_MEAN = (103.939, 116.779, 123.68)


class DexiNedForExport(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer('mean', torch.tensor(BGR_MEAN).view(1, 3, 1, 1))

    def forward(self, rgb):
        x = rgb[:, [2, 1, 0]] - self.mean                                   # RGB → BGR, 평균 빼기
        x = F.interpolate(x, (H16, W16), mode='bilinear', align_corners=False)
        out = self.net(x)
        out = out[-1] if isinstance(out, (list, tuple)) else out            # fuse 출력 (logit)
        out = F.interpolate(out, (H, W), mode='bilinear', align_corners=False)
        p = torch.sigmoid(out)
        lo, hi = p.amin(dim=(2, 3), keepdim=True), p.amax(dim=(2, 3), keepdim=True)
        return (p - lo) / (hi - lo + 1e-12)                                 # 이미지별 0~1 정규화


def main():
    import onnxruntime as ort
    os.makedirs(MODEL_DIR, exist_ok=True)
    net = DexiNedForExport(DexiNed(pretrained=True).eval()).eval()
    dummy = torch.rand(1, 3, H, W) * 255
    torch.onnx.export(net, dummy, ONNX_PATH, input_names=['rgb'], output_names=['edge'],
                      opset_version=17, dynamo=False)

    sess = ort.InferenceSession(ONNX_PATH)
    got = sess.run(None, {'rgb': dummy.numpy()})[0]
    with torch.no_grad():
        ref = net(dummy).numpy()
    print(f'ONNX 검증: 최대 오차 {np.abs(got - ref).max():.2e}, 크기 {os.path.getsize(ONNX_PATH) / 2**20:.0f}MB')

    os.makedirs(WEB_DIR, exist_ok=True)
    dst = os.path.join(WEB_DIR, 'dexined.onnx')
    shutil.copy(ONNX_PATH, dst)
    print(f'→ {os.path.normpath(dst)} 복사 완료. 앱 주소 뒤에 ?edge=dexined 를 붙여서 실행하세요.')


if __name__ == '__main__':
    main()
