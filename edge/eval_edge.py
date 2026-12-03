"""
eval_edge.py: A(edge detection) 표준 평가 — 모델별 ODS F / OIS F / AP (담당: Yeeun)

평가 코드는 data/evaluation.py의 EdgeEvaluator 그대로 (NMS → 임계값 99개 → thin → correspondPixels 매칭,
허용 거리 = 대각선 × 0.0075). 이 스크립트는 모델을 돌리고 결과를 모아 표로 만드는 역할만 해요.

  1단계 추론: 모델별 edge 확률 맵을 PNG(0~255)로 저장 → results/edge_eval/probs/<model>/<dataset>_<split>/<id>.png
             이미 있으면 건너뜀 (모델을 다시 돌리지 않음)
  2단계 평가: 이미지마다 EdgeEvaluator 개수(임계값 × 4)를 병렬로 계산 → counts/<model>_<dataset>_<split>.npz
             이미 있으면 건너뜀
  3단계 표:   summary.csv, summary.md (데이터셋·split별 표 분리), per_image.csv, pr_<dataset>_<split>.png

사용:
  python edge/data/unified_data.py                                    # 데이터 먼저 (한 번만)
  python edge/eval_edge.py --splits val                               # 모델 선정 (val)
  python edge/eval_edge.py --splits test                              # 최종 (test는 마지막에 한 번)
  python edge/eval_edge.py --splits val --limit 20 --nthresh 19       # 빠른 확인용 (보고서 숫자는 기본값)

모델:
  hed, pidinet, teed, dexined : 공개 사전학습 가중치 (MODELS.md, 노트북과 같은 전처리)
  teed_ours                  : 우리가 BSDS500 train으로 학습한 TEED (ml/models/edge.pt, ml/train_edge.py)
"""
import argparse, csv, json, os, sys, time
from multiprocessing import Pool

import numpy as np

try:   # Windows에서 가중치 다운로드가 SSL 인증서 오류로 실패할 때: OS 인증서 저장소 사용 (pip install truststore)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, 'data'))
OUT = os.path.join(os.environ.get('EDGE_OUT', os.path.join(HERE, 'results')), 'edge_eval')

BASE = ['hed', 'pidinet', 'teed', 'dexined']
# *_ft: train_edge_models.py로 파인튜닝한 best.pt (BSDS val 기준 best) / *_ftlast: 학습을 끝낸 last.pt (마지막 스텝)
MODELS = BASE + ['teed_ours'] + [m + '_ft' for m in BASE] + [m + '_ftlast' for m in BASE]
INFO = {   # 표에 쓰는 이름, 학습 데이터 (BSDS val 점수가 부풀려질 수 있는 모델 표시용)
    'hed':       ('HED', 'BSDS500 train+val'),
    'pidinet':   ('PiDiNet', 'BSDS500 train+val (+VOC)'),
    'teed':      ('TEED', 'BIPED'),
    'dexined':   ('DexiNed', 'BIPED'),
    'teed_ours': ('TEED (ours)', 'BSDS500 train'),
    'hed_ft':     ('HED (ft)', 'BSDS train+val → +ft BSDS/PASCAL train'),
    'pidinet_ft': ('PiDiNet (ft)', 'BSDS train+val → +ft BSDS/PASCAL train'),
    'teed_ft':    ('TEED (ft)', 'BIPED → +ft BSDS/PASCAL train'),
    'dexined_ft': ('DexiNed (ft)', 'BIPED → +ft BSDS/PASCAL train'),
}
INFO.update({m + '_ftlast': (INFO[m + '_ft'][0].replace('(ft)', '(ft, last)'), INFO[m + '_ft'][1]) for m in BASE})
SEEN_BSDS_VAL = {'hed', 'pidinet', 'hed_ft', 'pidinet_ft', 'hed_ftlast', 'pidinet_ftlast'}


# ── 1단계: 추론 ─────────────────────────────────────────
def load_detectors(names):
    """노트북(edge_coloring.py)의 검출기를 그대로 씀 → 노트북·dev_eval과 전처리가 같음"""
    dets = {}
    pub = [m for m in names if m in BASE]
    ft = [m for m in names if m.endswith(('_ft', '_ftlast'))]
    if pub or ft:
        from nbload import load_nb
        ns = load_nb()
        dets.update({m: ns['DETECTORS'][m] for m in pub})
    for m in ft:   # 파인튜닝 모델: 노트북 모델을 복사해 best.pt/last.pt를 덮어씀 (공개 모델은 그대로 둠)
        import copy
        from train_edge_models import build, TRAIN_OUT
        ns_m = dict(ns)
        base, kind = m.rsplit('_', 1)
        if base != 'hed':
            ns_m[f'{base}_net'] = copy.deepcopy(ns[f'{base}_net'])
        net = build(base, ns_m, os.path.join(TRAIN_OUT, base, 'best.pt' if kind == 'ft' else 'last.pt'))
        dets[m] = net.predict
    if 'teed_ours' in names:
        import cv2, torch
        sys.path.insert(0, os.path.join(REPO, 'ml'))
        from edge_model import TED, RGB_MEAN, edge_prob
        net = TED()
        net.load_state_dict(torch.load(os.path.join(REPO, 'ml', 'models', 'edge.pt'), map_location='cpu'))
        net.eval()

        @torch.no_grad()
        def detect_teed_ours(img):   # ml/train_edge.py의 predict와 같음 (RGB − 평균, 8의 배수 반사 패딩)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
            x = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT).astype(np.float32) - np.array(RGB_MEAN, np.float32)
            x = torch.from_numpy(x.transpose(2, 0, 1).copy())[None]
            return edge_prob(net(x)[-1])[0, 0, :h, :w].numpy().astype(np.float32)

        dets['teed_ours'] = detect_teed_ours
    return dets


def prob_path(model, ds, split, img_id):
    return os.path.join(OUT, 'probs', model, f'{ds}_{split}', f'{img_id}.png')


def run_inference(models, jobs):
    import cv2
    from unified_data import load_sample
    todo = {m: [(ds, sp, i) for ds, sp, ids in jobs for i in ids if not os.path.exists(prob_path(m, ds, sp, i))]
            for m in models}
    todo = {m: v for m, v in todo.items() if v}
    if not todo:
        print('[추론] 모두 캐시됨')
        return
    dets = load_detectors(list(todo))
    for m, items in todo.items():
        t0 = time.time()
        for k, (ds, sp, img_id) in enumerate(items):
            img, _, _ = load_sample(ds, sp, img_id)
            p = np.clip(dets[m](img), 0, 1)
            assert p.shape == img.shape[:2], (m, img_id, p.shape, img.shape)
            path = prob_path(m, ds, sp, img_id)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            cv2.imwrite(path, np.round(p * 255).astype(np.uint8))
            if (k + 1) % 50 == 0 or k + 1 == len(items):
                el = time.time() - t0
                print(f'[추론] {m}: {k + 1}/{len(items)}  ({el / (k + 1):.2f}초/장, 남은 시간 약 {el / (k + 1) * (len(items) - k - 1) / 60:.0f}분)', flush=True)


# ── 2단계: 평가 ─────────────────────────────────────────
def _eval_one(args):
    model, ds, sp, img_id, nthresh = args
    import cv2
    from unified_data import load_sample
    from evaluation import EdgeEvaluator
    prob = cv2.imread(prob_path(model, ds, sp, img_id), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    _, _, bnd = load_sample(ds, sp, img_id)
    return EdgeEvaluator(nthresh=nthresh).add(prob, bnd)


def counts_path(model, ds, sp, nthresh, n):
    return os.path.join(OUT, 'counts', f'{model}_{ds}_{sp}_t{nthresh}_n{n}.npz')


def run_eval(models, jobs, nthresh, workers):
    results = {}
    with Pool(workers) as pool:
        for ds, sp, ids in jobs:
            for m in models:
                path = counts_path(m, ds, sp, nthresh, len(ids))
                if os.path.exists(path):
                    z = np.load(path)
                    assert list(z['ids']) == list(ids), path
                    results[m, ds, sp] = (z['counts'], list(ids))
                    continue
                t0 = time.time()
                C = np.stack(pool.map(_eval_one, [(m, ds, sp, i, nthresh) for i in ids], chunksize=2))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.savez(path, counts=C, ids=np.array(ids))
                results[m, ds, sp] = (C, list(ids))
                print(f'[평가] {m} {ds}/{sp}: {len(ids)}장 {time.time() - t0:.0f}초', flush=True)
    return results


# ── 3단계: 표 ──────────────────────────────────────────
def summarize(results, models, jobs, nthresh):
    from evaluation import EdgeEvaluator
    rows, per_img, curves = [], [], {}
    for ds, sp, ids in jobs:
        for m in models:
            C, ids_ = results[m, ds, sp]
            ev = EdgeEvaluator(nthresh=nthresh)
            ev.counts, ev.ids = list(C), ids_
            s = ev.summary()
            rows.append(dict(model=m, dataset=ds, split=sp, **{k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}))
            per_img += [dict(model=m, dataset=ds, split=sp, **r) for r in ev.per_image()]
            curves[m, ds, sp] = ev.pr_curve()

    os.makedirs(OUT, exist_ok=True)
    for name, data in (('summary.csv', rows), ('per_image.csv', per_img)):
        path = os.path.join(OUT, name)
        old = []
        if os.path.exists(path):   # 다른 split/데이터셋 결과는 유지하고 이번 것만 갱신
            keys = {(r['model'], r['dataset'], r['split']) for r in data}
            with open(path, encoding='utf-8') as f:
                old = [r for r in csv.DictReader(f) if (r['model'], r['dataset'], r['split']) not in keys]
        allrows = old + data
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(allrows)

    md = [f'# A: Edge Detection 결과 (ODS / OIS / AP)\n',
          f'평가: `edge/data/evaluation.py` EdgeEvaluator, 임계값 {nthresh}개, NMS 적용, 허용 거리 = 대각선 × 0.0075\n']
    with open(os.path.join(OUT, 'summary.csv'), encoding='utf-8') as f:
        allrows = list(csv.DictReader(f))
    for ds in ('bsds', 'pascal'):
        for sp in ('val', 'test'):
            sub = [r for r in allrows if r['dataset'] == ds and r['split'] == sp]
            if not sub:
                continue
            best = max(float(r['ODS']) for r in sub)
            md.append(f'\n## {"BSDS500" if ds == "bsds" else "PASCAL-Context"} {sp} ({sub[0]["n"]}장)\n')
            md.append('| Model | 학습 데이터 | ODS F ↑ | OIS F ↑ | AP ↑ | ODS 임계값 |')
            md.append('|---|---|---|---|---|---|')
            for r in sorted(sub, key=lambda r: MODELS.index(r['model']) if r['model'] in MODELS else 99):
                name, data = INFO.get(r['model'], (r['model'], ''))
                warn = ' ⚠️' if ds == 'bsds' and sp == 'val' and r['model'] in SEEN_BSDS_VAL else ''
                b = lambda v: f'**{float(v):.3f}**' if float(r['ODS']) == best else f'{float(v):.3f}'
                md.append(f'| {name}{warn} | {data} | {b(r["ODS"])} | {float(r["OIS"]):.3f} | {float(r["AP"]):.3f} | {float(r["ODS_thresh"]):.2f} |')
    md.append('\n⚠️ BSDS500 val로 학습한 모델이라 BSDS val 점수가 부풀려짐 (test는 모든 모델에 공정). '
              'BSDS와 PASCAL은 GT 정의가 달라 직접 비교하지 않음. 굵게 = 그 표에서 ODS 최고.')
    with open(os.path.join(OUT, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for ds, sp, _ in jobs:
            fig, ax = plt.subplots(figsize=(5, 5))
            for f_iso in np.arange(0.1, 1, 0.1):   # iso-F 곡선 (BSDS 그림 관례)
                r = np.linspace(f_iso / (2 - f_iso) + 1e-3, 1, 200)
                ax.plot(r, f_iso * r / (2 * r - f_iso), color='#ddd', lw=0.7)
            for m in models:
                c = curves[m, ds, sp]
                ods = [x for x in rows if (x['model'], x['dataset'], x['split']) == (m, ds, sp)][0]['ODS']
                ax.plot(c['R'], c['P'], lw=1.6, label=f'[F={ods:.3f}] {INFO[m][0]}')
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Recall', ylabel='Precision', title=f'{ds} {sp}')
            ax.legend(loc='lower left', fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, f'pr_{ds}_{sp}.png'), dpi=120)
            plt.close(fig)
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=BASE + ['teed_ours'], choices=MODELS)
    ap.add_argument('--datasets', nargs='+', default=['bsds', 'pascal'], choices=['bsds', 'pascal'])
    ap.add_argument('--splits', nargs='+', default=['val'], choices=['val', 'test'])
    ap.add_argument('--limit', type=int, default=None, help='앞에서부터 N장만 (빠른 확인용)')
    ap.add_argument('--nthresh', type=int, default=99, help='보고서 숫자는 99 (기본값)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--skip-infer', action='store_true')
    args = ap.parse_args()

    from unified_data import list_ids
    jobs = [(ds, sp, list_ids(ds, sp)[:args.limit]) for ds in args.datasets for sp in args.splits]
    print('평가 대상:', ', '.join(f'{ds}/{sp} {len(ids)}장' for ds, sp, ids in jobs), '| 모델:', args.models)
    if 'test' in args.splits:
        print('※ test는 모델·파라미터를 val로 정한 뒤 마지막에 한 번만 쓰세요.')
    if not args.skip_infer:
        run_inference(args.models, jobs)
    results = run_eval(args.models, jobs, args.nthresh, args.workers)
    summarize(results, args.models, jobs, args.nthresh)
    with open(os.path.join(OUT, 'last_run.json'), 'w') as f:
        json.dump(vars(args), f)


if __name__ == '__main__':
    main()
