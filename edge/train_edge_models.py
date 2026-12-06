"""
train_edge_models.py: A(edge detection) 모델 4종 파인튜닝 — HED, PiDiNet, TEED, DexiNed (담당: Yeeun)

공통 설정 (모델끼리 공정하게 비교하려고 모두 같게):
- 시작점: 각 모델의 공개 사전학습 가중치 (MODELS.md). HED는 Caffe 가중치를 PyTorch VGG16 HED로 옮겨서 시작
- 데이터: EdgeDataset('train', bsds+pascal, augmentation, crop 320, BSDS 5번 반복) — data/edge_datasets.py
- 손실: rcf_loss (RCF 표준, side output + fuse 전부 더함)
- 최적화: Adam, 모델별 학습률 (LR), 마지막 30%에서 학습률 ×0.1
- 검증: --val-every 스텝마다 BSDS val ODS (EdgeEvaluator, 빠른 확인용 임계값 19개) → 가장 좋은 걸 best.pt로 저장
- 추론 전처리는 노트북(edge_coloring.py)의 detect_*와 같음 → eval_edge.py에서 '<model>_ft'로 바로 평가

이어서 돌리기: results/edge_train/<model>/last.pt를 자주 저장해요. 끊기면 같은 명령을 다시 실행하면 이어서 돌아가요.

사용:
  python edge/train_edge_models.py --model teed                       # 하나씩
  python edge/train_edge_models.py --model all                        # 4개 차례로 (끝난 모델은 건너뜀)
  python edge/train_edge_models.py --model hed --bench 5              # 학습 1스텝 시간만 재기
  python edge/eval_edge.py --models hed_ft pidinet_ft teed_ft dexined_ft --splits val
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:   # Windows SSL 인증서 오류 대비 (eval_edge.py와 같음)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'data'))
TRAIN_OUT = os.path.join(os.environ.get('EDGE_OUT', os.path.join(HERE, 'results')), 'edge_train')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

MODELS = ['teed', 'pidinet', 'hed', 'dexined']   # 'all'일 때 순서: 빠른 것부터
NORM = {'hed': 'bgr_mean', 'pidinet': 'imagenet_rgb', 'teed': 'bgr_mean', 'dexined': 'bgr_mean'}
LR = {'hed': 1e-5, 'pidinet': 1e-4, 'teed': 1e-4, 'dexined': 1e-5}
# 기본 학습 길이 (스텝, 배치 8). train 1바퀴 = (BSDS 200×5 + PASCAL 2,499) / 8 ≈ 437 스텝
ITERS = {'hed': 6000, 'pidinet': 6000, 'teed': 6000, 'dexined': 6000}


# ── HED (PyTorch, Caffe 가중치 이식) ─────────────────────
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

    def load_caffe(self, proto, model):
        import cv2
        net = cv2.dnn.readNetFromCaffe(proto, model)
        convs = [m for st in self.stages for m in st if isinstance(m, nn.Conv2d)]
        names = [f'conv{i + 1}_{j + 1}' for i, chs in enumerate(self.CFG) for j in range(len(chs))]
        pairs = list(zip(convs, names)) + [(s, f'score-dsn{i + 1}') for i, s in enumerate(self.scores)] + [(self.fuse, 'new-score-weighting')]
        alias = {'score-dsn1': 'score-dsn1-up', 'new-score-weighting': 'upscore-fuse'}   # OpenCV는 일부 레이어를 출력(top) 이름으로 부름
        layer_names = set(net.getLayerNames())
        for m, name in pairs:
            name = name if name in layer_names else alias[name]
            Wt, b = net.getParam(name, 0), net.getParam(name, 1)
            assert Wt.shape == tuple(m.weight.shape), (name, Wt.shape, m.weight.shape)
            m.weight.data.copy_(torch.from_numpy(Wt))
            m.bias.data.copy_(torch.from_numpy(b.reshape(-1)))
        for i, up in enumerate(self.ups):
            if i:
                Wt = net.getParam(f'upsample_{2 ** i}', 0)
                assert Wt.shape == tuple(up.weight.shape), (i, Wt.shape)
                up.weight.data.copy_(torch.from_numpy(Wt))
        return self


# ── 모델 만들기 + 학습용 출력(logit 리스트) + 평가용 추론 ──────
class Net:
    """net: 학습할 nn.Module / logits(x): 학습용 logit 리스트 / predict(img BGR) → (H,W) 0~1 (노트북 전처리와 같음)"""

    def __init__(self, name, ns):
        self.name, self.ns = name, ns
        if name == 'hed':
            self.net = HED().load_caffe(ns['HED_PROTO'], ns['HED_MODEL'])
        else:
            self.net = ns[f'{name}_net']           # 노트북이 공개 가중치로 만들어 둔 모델
        self.net.to(DEV)

    def logits(self, x):
        n = self.name
        if n == 'hed':
            return self.net(x)
        if n == 'teed':
            return self.net(x)                     # [side 3개, fuse] logit
        if n == 'dexined':
            feats = self.net.get_features(x)       # side 6개 logit
            return feats + [self.net.block_cat(torch.cat(feats, 1))]
        if n == 'pidinet':                         # PiDiNet은 sigmoid가 적용된 확률을 내므로 logit으로 되돌림
            return [torch.logit(p.clamp(1e-6, 1 - 1e-6)) for p in self.net(x)]

    @torch.no_grad()
    def predict(self, img):
        self.net.eval()
        if self.name == 'hed':
            x = (img.astype(np.float32) - np.array(self.ns['HED_MEAN'], np.float32)).transpose(2, 0, 1)[None]
            out = torch.sigmoid(self.net(torch.from_numpy(x).to(DEV))[-1])
            return out[0, 0].cpu().numpy().astype(np.float32)
        # 노트북의 detect_*는 자기 전역의 <name>_net을 쓰므로, 그 자리에 이 모델을 잠깐 끼워서 호출하고 되돌림
        fn = self.ns[f'detect_{self.name}']
        g, key = fn.__globals__, f'{self.name}_net'
        old, g[key] = g[key], self.net
        try:
            return fn(img)
        finally:
            g[key] = old


def load_ns():
    from nbload import load_nb
    return load_nb()


def build(name, ns, ckpt=None):
    m = Net(name, ns)
    if ckpt:
        m.net.load_state_dict(torch.load(ckpt, map_location=DEV)['model'])
    m.net.eval()
    return m


# ── 검증 (BSDS val ODS) ─────────────────────────────────
def _val_one(a):
    prob, bnd, nthresh = a
    from evaluation import EdgeEvaluator
    return EdgeEvaluator(nthresh=nthresh).add(prob, bnd)


def validate(model, ids, pool, nthresh):
    from unified_data import load_sample
    from evaluation import EdgeEvaluator
    jobs = []
    for i in ids:
        img, _, bnd = load_sample('bsds', 'val', i)
        p = np.clip(model.predict(img), 0, 1)
        jobs.append((np.round(p * 255).astype(np.uint8).astype(np.float32) / 255, bnd, nthresh))   # eval_edge.py와 같은 8비트 저장
    ev = EdgeEvaluator(nthresh=nthresh)
    ev.counts = pool.map(_val_one, jobs) if pool else [_val_one(j) for j in jobs]
    ev.ids = list(ids)
    model.net.train()
    return ev.summary()


# ── 학습 ───────────────────────────────────────────────
def train(name, args, ns):
    from torch.utils.data import DataLoader
    from edge_datasets import EdgeDataset, rcf_loss
    from unified_data import list_ids
    from multiprocessing import Pool

    out = os.path.join(TRAIN_OUT, name)
    os.makedirs(out, exist_ok=True)
    iters = args.iters or ITERS[name]
    if os.path.exists(os.path.join(out, 'done.json')) and not args.bench:
        print(f'[{name}] 이미 끝남 → 건너뜀 ({out}/done.json)')
        return

    model = build(name, ns)
    net = model.net
    opt = torch.optim.Adam(net.parameters(), lr=LR[name] * args.lr_mult)
    step, best, log = 0, -1.0, []
    last = os.path.join(out, 'last.pt')
    if os.path.exists(last) and not args.bench:
        ck = torch.load(last, map_location=DEV)
        net.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        step, best, log = ck['step'], ck['best'], ck['log']
        print(f'[{name}] 이어서 시작: step {step}/{iters}, best ODS {best:.4f}')

    ds = EdgeDataset('train', datasets=('bsds', 'pascal'), crop=320, norm=NORM[name], repeat={'bsds': 5})
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.loader_workers,
                        drop_last=True, persistent_workers=args.loader_workers > 0, pin_memory=DEV == 'cuda')
    val_ids = list_ids('bsds', 'val')[:args.val_n]
    pool = Pool(args.eval_workers) if args.eval_workers > 1 and not args.bench else None

    def save(path, extra=None):
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), step=step, best=best, log=log,
                        model_name=name, norm=NORM[name], **(extra or {})), path + '.tmp')
        os.replace(path + '.tmp', path)          # 저장 중에 끊겨도 기존 파일이 깨지지 않게

    if step == 0 and not args.bench:              # 학습 전 점수 (사전학습 가중치 그대로) 기록
        s = validate(model, val_ids, pool, args.val_nthresh)
        best = s['ODS']; log.append(dict(step=0, ODS=s['ODS'], OIS=s['OIS'], AP=s['AP']))
        save(os.path.join(out, 'best.pt')); save(last)
        print(f'[{name}] step 0 (사전학습 그대로) val ODS {s["ODS"]:.4f} OIS {s["OIS"]:.4f} AP {s["AP"]:.4f}', flush=True)

    net.train()
    t0, t_save, losses = time.time(), time.time(), []
    done_steps = 0
    while step < iters:
        for b in loader:
            if step >= iters:
                break
            lr = LR[name] * args.lr_mult * (0.1 if step >= 0.7 * iters else 1)
            for g in opt.param_groups:
                g['lr'] = lr
            x, e, v = b['image'].to(DEV), b['edge'].to(DEV), b['valid'].to(DEV)
            loss = rcf_loss(model.logits(x), e, v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1; done_steps += 1
            losses.append(loss.item())
            if args.bench:
                el = time.time() - t0
                print(f'[{name}] bench step {done_steps}: 누적 {el:.1f}초 ({el / done_steps:.2f}초/스텝, 장치 {DEV})', flush=True)
                if done_steps >= args.bench:
                    return el / done_steps
                continue
            if step % 20 == 0:
                el = time.time() - t0
                eta = el / done_steps * (iters - step) / 3600
                print(f'[{name}] step {step}/{iters} loss {np.mean(losses[-20:]):.1f} lr {lr:.0e} '
                      f'({el / done_steps:.2f}초/스텝, 남은 시간 약 {eta:.1f}시간)', flush=True)
            if step % args.val_every == 0 or step == iters:
                s = validate(model, val_ids, pool, args.val_nthresh)
                log.append(dict(step=step, ODS=s['ODS'], OIS=s['OIS'], AP=s['AP'], loss=float(np.mean(losses[-args.val_every:]))))
                mark = ''
                if s['ODS'] > best:
                    best = s['ODS']; save(os.path.join(out, 'best.pt')); mark = '  ★ best 저장'
                save(last); t_save = time.time()
                print(f'[{name}] step {step} val ODS {s["ODS"]:.4f} OIS {s["OIS"]:.4f} AP {s["AP"]:.4f}{mark}', flush=True)
            elif time.time() - t_save > args.save_minutes * 60:
                save(last); t_save = time.time()
    if pool:
        pool.close()
    with open(os.path.join(out, 'done.json'), 'w') as f:
        json.dump(dict(model=name, iters=iters, best_val_ODS=best, log=log, lr=LR[name] * args.lr_mult,
                       batch=args.batch, val_n=len(val_ids), val_nthresh=args.val_nthresh), f, indent=1)
    print(f'[{name}] 끝: best val ODS {best:.4f} → {out}/best.pt', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='all', choices=MODELS + ['all'])
    ap.add_argument('--iters', type=int, default=None, help='학습 스텝 수 (기본: ITERS)')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr-mult', type=float, default=1.0)
    ap.add_argument('--val-every', type=int, default=500)
    ap.add_argument('--val-n', type=int, default=100, help='검증에 쓸 BSDS val 장 수')
    ap.add_argument('--val-nthresh', type=int, default=19, help='학습 중 검증용 (최종 숫자는 eval_edge.py 99개)')
    ap.add_argument('--save-minutes', type=float, default=10)
    ap.add_argument('--loader-workers', type=int, default=4)
    ap.add_argument('--eval-workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--threads', type=int, default=None, help='CPU 학습 시 torch 스레드 수')
    ap.add_argument('--bench', type=int, default=0, help='N스텝만 돌려 속도 측정 (저장 안 함)')
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    print('장치:', DEV, torch.cuda.get_device_name(0) if DEV == 'cuda' else f'CPU 스레드 {torch.get_num_threads()}')
    ns = load_ns()
    for m in (MODELS if args.model == 'all' else [args.model]):
        train(m, args, ns)


if __name__ == '__main__':
    main()
