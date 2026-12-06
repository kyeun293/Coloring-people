"""hed_model.py — BSDS로 파인튜닝한 HED(hed_ft)를 웹 앱용으로 내보내기 위한 모델 정의"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

HED_MEAN = (104.00698793, 116.66876762, 122.67891434)


class HED(nn.Module):
    """Xie & Tu 2015. Caffe 원본(deploy.prototxt) 구조를 그대로 따름:"""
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
                up.weight.requires_grad_(False)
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
    """MaxPool2d(2, 2, ceil_mode=True)와 같은 결과 (입력 ≥0일 때). 홀수 변만 오른쪽/아래로 0 한 칸 패딩."""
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
    """웹용: RGB 0~255 (1,3,H,W) → 엣지 확률 0~1 (1,1,H,W). 전처리·sigmoid를 모델 안에 포함."""
    def __init__(self, hed):
        super().__init__()
        self.hed = without_ceil_pool(hed)
        self.register_buffer('mean', torch.tensor(HED_MEAN).view(1, 3, 1, 1))

    def forward(self, rgb):
        x = rgb[:, [2, 1, 0]] - self.mean
        return torch.sigmoid(self.hed(x)[-1])


def load_hed_ft(path):
    hed = HED()
    hed.load_state_dict(torch.load(path, map_location='cpu')['model'], strict=True)
    return hed.eval()
