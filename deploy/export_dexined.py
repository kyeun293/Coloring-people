"""export_dexined.py — 공개 사전학습 DexiNed(kornia, BIPED 학습)를 웹 앱용 ONNX로 내보내기
python deploy/export_dexined.py   # → deploy/models/dexined.onnx, web/models/dexined.onnx
"""
import os, shutil
import numpy as np
import torch
import torch.nn.functional as F

try:
    from kornia.models.dexined import DexiNed
except ImportError:
    from kornia.filters import DexiNed

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, 'models')
WEB_DIR = os.path.join(HERE, '..', 'web', 'models')
ONNX_PATH = os.path.join(MODEL_DIR, 'dexined.onnx')

H, W = 360, 480
H16, W16 = 368, 480
BGR_MEAN = (103.939, 116.779, 123.68)


class DexiNedForExport(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer('mean', torch.tensor(BGR_MEAN).view(1, 3, 1, 1))

    def forward(self, rgb):
        x = rgb[:, [2, 1, 0]] - self.mean
        x = F.interpolate(x, (H16, W16), mode='bilinear', align_corners=False)
        out = self.net(x)
        out = out[-1] if isinstance(out, (list, tuple)) else out
        out = F.interpolate(out, (H, W), mode='bilinear', align_corners=False)
        p = torch.sigmoid(out)
        lo, hi = p.amin(dim=(2, 3), keepdim=True), p.amax(dim=(2, 3), keepdim=True)
        return (p - lo) / (hi - lo + 1e-12)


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
