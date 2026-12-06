"""
compare_ft.py: 공개 가중치 vs 파인튜닝(best.pt / last.pt) edge 맵 비교 그림

이미지 한 장당 PNG 하나 → results/edge_eval/compare_ft/<dataset>_<split>_<id>.png
  행 = 모델 (HED, PiDiNet, TEED, DexiNed), 열 = 공개 | ft (best) | ft (last)
  맨 위 행 = 원본, GT 경계(주석자 겹침)
  각 칸 제목의 F = 그 이미지의 최적 F (OIS 기준, 임계값 19개 — 빠른 확인용)

확률 맵은 eval_edge.py와 같은 캐시(probs/)를 쓰고, 없으면 그 이미지만 추론해서 캐시에 저장.
체크포인트가 없는 모델(예: dexined)은 빈 칸으로 표시.

사용:
  (Colab: edge/train_colab.ipynb 마지막 셀 — 로컬 CPU에서도 돌아감)
  python edge/compare_ft.py                                # BSDS val 4장 + PASCAL val 4장 (고정 seed)
  python edge/compare_ft.py --n 8 --datasets pascal
  python edge/compare_ft.py --ids bsds:val:101085 pascal:val:2008_000002
"""
import argparse, os, random, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'data'))
import eval_edge as E
from train_edge_models import TRAIN_OUT

COLS = [('', 'public'), ('_ft', 'ft (best)'), ('_ftlast', 'ft (last)')]
NAMES = {'hed': 'HED', 'pidinet': 'PiDiNet', 'teed': 'TEED', 'dexined': 'DexiNed'}


def available(m):
    if m in E.BASE:
        return True
    base, kind = m.rsplit('_', 1)
    return os.path.exists(os.path.join(TRAIN_OUT, base, 'best.pt' if kind == 'ft' else 'last.pt'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['bsds', 'pascal'])
    ap.add_argument('--split', default='val')
    ap.add_argument('--n', type=int, default=4, help='데이터셋마다 몇 장')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ids', nargs='*', help='dataset:split:id 직접 지정')
    ap.add_argument('--nthresh', type=int, default=19)
    args = ap.parse_args()

    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from unified_data import list_ids, load_sample
    from evaluation import EdgeEvaluator

    if args.ids:
        items = [tuple(s.split(':')) for s in args.ids]
    else:
        items = []
        for ds in args.datasets:
            ids = list_ids(ds, args.split)
            items += [(ds, args.split, i) for i in random.Random(args.seed).sample(ids, min(args.n, len(ids)))]

    models = [b + suf for b in E.BASE for suf, _ in COLS]
    models = [m for m in models if available(m)]
    missing = sorted({m for m in [b + s for b in E.BASE for s, _ in COLS]} - set(models))
    if missing:
        print('체크포인트 없음 (빈 칸):', ', '.join(missing))
    E.run_inference(models, [(ds, sp, [i]) for ds, sp, i in items])   # 캐시에 없는 것만 추론

    out_dir = os.path.join(E.OUT, 'compare_ft')
    os.makedirs(out_dir, exist_ok=True)
    for ds, sp, img_id in items:
        img, _, bnd = load_sample(ds, sp, img_id)
        h, w = img.shape[:2]
        fig, ax = plt.subplots(len(E.BASE) + 1, 3, figsize=(3 * 4, (len(E.BASE) + 1) * 4 * h / w + 1.2), squeeze=False)
        for a in ax.ravel():
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
        ax[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax[0, 0].set_title(f'{ds} {sp} {img_id}', fontsize=10)
        ax[0, 1].imshow(1 - bnd.mean(0), cmap='gray', vmin=0, vmax=1); ax[0, 1].set_title(f'GT boundaries ({len(bnd)} annotators)', fontsize=10)
        ax[0, 2].axis('off')
        for r, b in enumerate(E.BASE, 1):
            ax[r, 0].set_ylabel(NAMES[b], fontsize=12)
            for c, (suf, label) in enumerate(COLS):
                m, a = b + suf, ax[r, c]
                p = cv2.imread(E.prob_path(m, ds, sp, img_id), cv2.IMREAD_GRAYSCALE) if m in models else None
                if p is None:
                    a.imshow(np.ones((h, w)), cmap='gray', vmin=0, vmax=1)
                    a.text(w / 2, h / 2, 'no fine-tuned checkpoint', ha='center', va='center', color='0.5')
                    a.set_title(label, fontsize=10)
                    continue
                p = p.astype(np.float32) / 255
                ev = EdgeEvaluator(nthresh=args.nthresh)
                ev.add(p, bnd, img_id)
                F = ev.per_image()[0]['F']
                a.imshow(1 - p, cmap='gray', vmin=0, vmax=1)
                a.set_title(f'{label}  F={F:.3f}', fontsize=10)
        fig.tight_layout()
        path = os.path.join(out_dir, f'{ds}_{sp}_{img_id}.png')
        fig.savefig(path, dpi=80)
        plt.close(fig)
        print('저장:', path, flush=True)


if __name__ == '__main__':
    main()
