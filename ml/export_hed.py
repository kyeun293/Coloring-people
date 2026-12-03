"""
export_hed.py — BSDS로 파인튜닝한 HED(hed_ft)를 웹 앱용 ONNX로 내보내기

  pip install torch onnx onnxruntime numpy opencv-python-headless
  python3 ml/export_hed.py                 # → ml/models/hed.onnx, web/models/hed.onnx
  python3 ml/export_hed.py --image 사진.jpg   # 검증 2에 쓸 사진 지정 (기본: ml/samples 비교 그림의 원본 1장)

체크포인트: ml/models/hed_ft_best.pt (구글 드라이브 edge_results/edge_train/hed/best.pt, 가중치는 'model' 키)
웹 앱의 edgeModel.js와 같은 입출력 규칙을 따른다 (edge_v2.onnx와 바꿔 끼울 수 있음).
  입력  'rgb' : (1, 3, 360, 480) float32, RGB 0~255   ← coloringMode.js의 PROC_W=480, 4:3 캡처 크기
  출력  'edge': (1, 1, 360, 480) float32, 엣지 확률 0~1
전처리·후처리는 edge/edge/train_edge_models.py의 Net.predict와 같다.
  RGB → BGR, HED_MEAN(B,G,R) 빼기, 크기 조정 없음 → HED → fuse logit → sigmoid (min-max 정규화 없음)

WebGPU 호환: ceil_mode MaxPool을 0 패딩 + 일반 MaxPool로 바꿔서 내보냄 (hed_model.py 설명 참고)

검증 1: 같은 랜덤 입력에서 ONNX vs PyTorch(HEDForExport, 원본 HED 둘 다) 최대 오차 < 1e-3
검증 2: 사진 1장(480×360)에서 Net.predict와 같은 방식(numpy 전처리 → HED → sigmoid)으로 계산한
        확률맵 vs ONNX 출력 최대 오차 < 1e-3, 비교 그림을 ml/samples/hed_onnx_check.png로 저장
"""
import argparse, os, shutil, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hed_model import HED_MEAN, HEDForExport, load_hed_ft

MODEL_DIR = os.path.join(HERE, 'models')
WEB_DIR = os.path.join(HERE, '..', 'web', 'models')
CKPT_PATH = os.path.join(MODEL_DIR, 'hed_ft_best.pt')
ONNX_PATH = os.path.join(MODEL_DIR, 'hed.onnx')
CHECK_PNG = os.path.join(HERE, 'samples', 'hed_onnx_check.png')
DEFAULT_IMG = os.path.join(HERE, 'samples', 'coloring_person_compare.png')
H, W = 360, 480                   # 앱이 보내는 크기
TOL = 1e-3


def load_photo(path):
    """검증용 사진 (RGB uint8, 360×480). 기본값은 비교 그림 왼쪽 위의 원본 사진을 잘라서 씀"""
    import cv2
    bgr = cv2.imread(path)
    if bgr is None:
        sys.exit(f'사진을 못 읽음: {path}')
    if os.path.abspath(path) == os.path.abspath(DEFAULT_IMG):
        bgr = bgr[49:407, 4:482]                        # 1행 '원본' 칸
    bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    return bgr[:, :, ::-1].copy()


@torch.no_grad()
def predict_like_notebook(hed, rgb):
    """train_edge_models.py Net.predict와 같음 (입력은 BGR 이미지)"""
    img = rgb[:, :, ::-1]                               # RGB → BGR
    x = (img.astype(np.float32) - np.array(HED_MEAN, np.float32)).transpose(2, 0, 1)[None]
    out = torch.sigmoid(hed(torch.from_numpy(x))[-1])
    return out[0, 0].numpy().astype(np.float32)


def save_check(rgb, ref, got, path):
    import cv2
    diff = np.abs(ref - got)
    to8 = lambda p: cv2.cvtColor((np.clip(p, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    tiles = [rgb[:, :, ::-1].copy(), to8(ref), to8(got), to8(diff / max(diff.max(), 1e-12))]
    labels = ['input 480x360', 'PyTorch (Net.predict)', 'ONNX', f'|diff| x{1 / max(diff.max(), 1e-12):.0e} (max {diff.max():.1e})']
    for t, s in zip(tiles, labels):
        cv2.rectangle(t, (0, 0), (len(s) * 9 + 10, 24), (255, 255, 255), -1)
        cv2.putText(t, s, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, grid)


def main():
    import onnxruntime as ort
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', default=DEFAULT_IMG, help='검증 2에 쓸 사진')
    args = ap.parse_args()
    if not os.path.exists(CKPT_PATH):
        sys.exit(f'체크포인트가 없습니다: {CKPT_PATH}\n  구글 드라이브 edge_results/edge_train/hed/best.pt를 이 이름으로 넣어 주세요.')

    hed = load_hed_ft(CKPT_PATH)                        # strict=True
    net = HEDForExport(hed).eval()
    dummy = torch.rand(1, 3, H, W) * 255
    torch.onnx.export(net, dummy, ONNX_PATH, input_names=['rgb'], output_names=['edge'],
                      opset_version=17, dynamo=False)
    size_mb = os.path.getsize(ONNX_PATH) / 2**20

    sess = ort.InferenceSession(ONNX_PATH, providers=['CPUExecutionProvider'])
    i, o = sess.get_inputs()[0], sess.get_outputs()[0]
    print(f'ONNX: 입력 {i.name} {i.shape}, 출력 {o.name} {o.shape}, 크기 {size_mb:.1f}MB')

    # 검증 1: 랜덤 입력, ONNX vs PyTorch
    import onnx
    g = onnx.load(ONNX_PATH).graph
    ceil_pools = [n.name for n in g.node if n.op_type == 'MaxPool'
                  and any(a.name == 'ceil_mode' and a.i for a in n.attribute)]
    print(f'MaxPool {sum(n.op_type == "MaxPool" for n in g.node)}개, ceil_mode 남은 것 {len(ceil_pools)}개 (WebGPU용으로 0이어야 함)')

    got = sess.run(None, {'rgb': dummy.numpy()})[0]
    with torch.no_grad():
        ref = net(dummy).numpy()                                         # 내보낸 래퍼 (패딩 풀)
        ref_orig = torch.sigmoid(hed(dummy[:, [2, 1, 0]] - torch.tensor(HED_MEAN).view(1, 3, 1, 1))[-1]).numpy()  # 원본 HED (ceil 풀)
    err1 = max(float(np.abs(got - ref).max()), float(np.abs(got - ref_orig).max()))
    print(f'검증 1 (랜덤 입력, ONNX vs PyTorch 래퍼/원본 HED): 최대 오차 {err1:.2e}', '통과' if err1 < TOL else '실패')

    # 검증 2: 사진 1장, 노트북 방식 vs ONNX
    rgb = load_photo(args.image)
    ref2 = predict_like_notebook(hed, rgb)
    got2 = sess.run(None, {'rgb': rgb.astype(np.float32).transpose(2, 0, 1)[None].copy()})[0][0, 0]
    err2 = float(np.abs(got2 - ref2).max())
    print(f'검증 2 (사진, Net.predict 방식 vs ONNX): 최대 오차 {err2:.2e}', '통과' if err2 < TOL else '실패',
          f'| 확률 범위 {got2.min():.3f}~{got2.max():.3f}, 평균 {got2.mean():.3f}')
    save_check(rgb, ref2, got2, CHECK_PNG)
    print(f'→ {os.path.normpath(CHECK_PNG)} 저장')

    if err1 >= TOL or err2 >= TOL or ceil_pools:
        sys.exit('검증 실패: web/models로 복사하지 않음')
    os.makedirs(WEB_DIR, exist_ok=True)
    dst = os.path.join(WEB_DIR, 'hed.onnx')
    shutil.copy(ONNX_PATH, dst)
    print(f'→ {os.path.normpath(dst)} 복사 완료 (앱 기본 모델, ?edge=hed)')


if __name__ == '__main__':
    main()
