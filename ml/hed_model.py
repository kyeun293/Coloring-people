"""
hed_model.py — BSDS로 파인튜닝한 HED(hed_ft)를 웹 앱용으로 내보내기 위한 모델 정의

HED 클래스는 팀원 edge/edge/train_edge_models.py의 class HED를 그대로 복사했다 (load_caffe 제외).
가중치: HED().load_state_dict(torch.load('ml/models/hed_ft_best.pt', map_location='cpu')['model'])
전처리·후처리는 train_edge_models.py의 Net.predict와 같다.
  RGB → BGR, HED_MEAN(B,G,R) 빼기, 크기 조정 없음 → HED → 마지막(fuse) logit → sigmoid (min-max 정규화 없음)

웹용 변경 1가지 (HEDForExport 안에서만, HED 클래스·가중치는 그대로):
  onnxruntime-web의 WebGPU는 ceil_mode MaxPool을 지원하지 않음 ("using ceil() in shape computation is not yet
  supported for MaxPool"). 그래서 내보낼 때 복사본의 MaxPool(ceil_mode=True)을
  '홀수 변이면 오른쪽/아래 0 패딩 → MaxPool(ceil_mode=False)'로 바꾼다.
  pool 입력은 항상 ReLU 출력(≥0)이라 0 패딩은 ceil_mode와 수학적으로 같다. (export_hed.py 검증 2가 원본과 비교)
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

HED_MEAN = (104.00698793, 116.66876762, 122.67891434)   # B, G, R


class HED(nn.Module):
    """Xie & Tu 2015. Caffe 원본(deploy.prototxt) 구조를 그대로 따름:
    conv1_1 pad 35 → VGG16 conv1~5 (pool은 ceil) → 단계별 1×1 score → 고정 bilinear deconv(×2,4,8,16)
    → 가운데 crop (노트북 OpenCV CropLayer와 같은 규칙) → fuse 1×1 conv(5→1)"""
    CFG = [[64, 64], [128, 128], [256, 256, 256], [512, 512, 512], [512, 512, 512]]

    def __init__(self):
        super().__init__()
        self.stages, self.scores, self.ups = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = 3
        for i, chs in enumerate(self.CFG):
            layers = [nn.MaxPool2d(2, 2, ceil_mode=True)] if i else []
            for j, o in enumerate(chs):
                layers += [nn.Conv2d(c, o, 3, padding=35 if (i, j) == (0, 0) else 1), nn.ReLU(inplace=True)]
                c = o
            self.stages.append(nn.Sequential(*layers))
            self.scores.append(nn.Conv2d(c, 1, 1))
            up = nn.ConvTranspose2d(1, 1, 2 ** (i + 1), stride=2 ** i, bias=False) if i else nn.Identity()
            if i:
                up.weight.requires_grad_(False)   # Caffe 원본도 lr_mult 0 (고정 bilinear)
            self.ups.append(up)
        self.fuse = nn.Conv2d(5, 1, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        sides = []
        for stage, score, up in zip(self.stages, self.scores, self.ups):
            x = stage(x)
            s = up(score(x))
            ys, xs = (s.shape[2] - h) // 2, (s.shape[3] - w) // 2
            sides.append(s[:, :, ys:ys + h, xs:xs + w])
        return sides + [self.fuse(torch.cat(sides, 1))]


class PadPool2x2(nn.Module):
    """MaxPool2d(2, 2, ceil_mode=True)와 같은 결과 (입력 ≥0일 때). 홀수 변만 오른쪽/아래로 0 한 칸 패딩.
    패딩 크기는 내보낼 때 고정 입력 크기(360×480)로 정해져 상수가 됨."""
    def forward(self, x):
        ph, pw = int(x.shape[2]) % 2, int(x.shape[3]) % 2
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        return F.max_pool2d(x, 2, 2)


def without_ceil_pool(hed):
    """HED 복사본에서 ceil_mode MaxPool을 PadPool2x2로 바꿈 (원본은 건드리지 않음)"""
    hed = copy.deepcopy(hed)
    for stage in hed.stages:
        for k, m in enumerate(stage):
            if isinstance(m, nn.MaxPool2d) and m.ceil_mode:
                assert m.kernel_size == 2 and m.stride == 2 and m.padding == 0
                stage[k] = PadPool2x2()
    return hed


class HEDForExport(nn.Module):
    """웹용: RGB 0~255 (1,3,H,W) → 엣지 확률 0~1 (1,1,H,W). 전처리·sigmoid를 모델 안에 포함.
    WebGPU 호환을 위해 ceil_mode MaxPool을 0 패딩 + 일반 MaxPool로 바꾼 복사본을 씀"""
    def __init__(self, hed):
        super().__init__()
        self.hed = without_ceil_pool(hed)
        self.register_buffer('mean', torch.tensor(HED_MEAN).view(1, 3, 1, 1))

    def forward(self, rgb):
        x = rgb[:, [2, 1, 0]] - self.mean          # RGB → BGR, 평균 빼기
        return torch.sigmoid(self.hed(x)[-1])      # fuse logit → 확률


def load_hed_ft(path):
    hed = HED()
    hed.load_state_dict(torch.load(path, map_location='cpu')['model'], strict=True)
    return hed.eval()
