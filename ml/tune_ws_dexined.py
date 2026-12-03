"""
tune_ws_dexined.py — 분할 노트북(bsds_segmentation_eval_v6)의 Watershed 튜닝을 DexiNed 확률맵으로 다시 돌리기
                     + 장식선 임계값(DECOR_HI/LO)을 HED와 같은 분포 위치로 맞추기

  pip install torch kornia numpy scipy scikit-image scikit-learn pandas opencv-python-headless
  python3 ml/tune_ws_dexined.py --notebook <bsds_segmentation_eval_v6.ipynb> --edge-repo <edge/edge 폴더>

노트북 코드를 복사하지 않고, 노트북 파일에서 해당 셀(설정·데이터·지표·Watershed/RAG·평가 하네스·SPACE)을
머리말로 찾아 그대로 실행한다. 바꾼 것은 두 가지뿐이다.
  - 병렬 처리: 노트북은 fork 전제(_G 전역 공유)라 Windows에서 안 됨 → 이미지 1장씩 작업자에게 넘김 (계산은 노트북 _work 그대로)
  - 엣지 맵: DexiNed 확률맵을 노트북 detect_dexined(edge_coloring.py)와 같은 방식으로 직접 만들어 8bit PNG로 저장
    (run_dexined_maps.py는 edge_coloring 노트북 전체를 불러와야 해서 대신 같은 전처리를 여기서 구현)

순서 (노트북과 같음, Watershed만):
  0. 확인: 기본 파라미터 · 탐색+선택 val(100장)에서 dexined cov_ODS — 노트북 '엣지 모델 선택' 표의 0.548과 같아야 함
  1. 랜덤 서치: 탐색용 val 33장, SPACE['ws'] 20개(seed 7)
  2. 선택: 상위 3개 + 기본 설정을 선택용 val 67장에서 재평가
  3. test 200장에서 한 번만 평가 (스케일은 val에서 정한 값)
  4. 장식선 임계값: 탐색+선택 val 100장에서 HED(σ=2 블러) 픽셀 중 0.40/0.20 이상인 비율을 구하고,
     DexiNed(σ=2 블러)에서 같은 비율이 되는 값을 DexiNed용 DECOR_HI/LO로 씀
결과: <work>/dexined_ws_result.json
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
CELL_HEADS = ['# ── 설정', '# ── 팀 레포의 unified_data', 'def load_edge_file', 'def contingency', 'def fb_prepare',
              '# ── 전처리: Lab', '# ── RAG 병합', '# ── 방법 4종', '_G = {}']
DATA_HEAD, SPACE_HEAD = '# ── 데이터 로드', 'SPACE = {'
GRAD = 'dexined'
HED_DECOR = dict(sigma=2.0, hi=0.40, lo=0.20)       # coloringBook.js의 현재 값 (HED 기준)


def cells(nb_path):
    nb = json.load(open(nb_path, encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def find(srcs, head):
    hits = [s for s in srcs if s.lstrip().startswith(head)]
    assert len(hits) == 1, f'노트북에서 "{head}" 셀을 {len(hits)}개 찾음'
    return hits[0]


def build_module(nb_path, work):
    """노트북 셀로 nb_seg.py를 만든다 (작업자 프로세스도 import해서 씀)"""
    srcs = cells(nb_path)
    data = find(srcs, DATA_HEAD)
    compact_def = data[:data.index('def load_unified')]          # 데이터 셀의 compact()는 지표 셀이 씀
    body = '\n\n'.join(find(srcs, h) for h in CELL_HEADS[:3]) + '\n\n' + compact_def + '\n\n' + \
           '\n\n'.join(find(srcs, h) for h in CELL_HEADS[3:])
    with open(os.path.join(work, 'nb_seg.py'), 'w', encoding='utf-8') as f:
        f.write(f'# 자동 생성: {os.path.basename(nb_path)}의 셀 {len(CELL_HEADS)}개 (tune_ws_dexined.py)\n' + body + '\n')
    space = find(srcs, SPACE_HEAD)
    return data, space[:space.index('TUNING = {}')]


# ── 작업자 ─────────────────────────────────────────────
NB = None
def _init(work):
    global NB
    sys.path.insert(0, work); os.chdir(work)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        import nb_seg
    NB = nb_seg

def _task(t):
    d, method, params, scales = t
    d = dict(d, gts_flat=[g.ravel() for g in d['gts']])
    NB._G.update(data=[d], method=method, params=params, scales=scales)
    return NB._work(0)


def slim(d):
    return dict(name=d['name'], img=d['img'], gts=d['gts'], edges={GRAD: d['edges'][GRAD]})


def make_eval(pool, nb):
    def eval_dataset(method, params, data, scales=None, desc=''):
        scales = scales or nb.scales_for(method)
        t0 = time.time()
        res = list(pool.imap(_task, [(slim(d), method, params, scales) for d in data]))
        print(f'    {desc}: {len(data)}장 {time.time() - t0:.0f}s', flush=True)
        import numpy as np
        return dict(M=np.stack([r[0] for r in res]), C=np.stack([r[1] for r in res]),
                    T=float(np.mean([r[2] for r in res])), scales=scales)
    return eval_dataset


# ── 확률맵 ─────────────────────────────────────────────
def dexined_maps(data, split, root):
    """edge_coloring.py detect_dexined와 같음: BGR - 평균 → 16의 배수로 리사이즈 → fuse → 원크기 → sigmoid → min-max"""
    import cv2, numpy as np, torch, torch.nn.functional as F
    try:
        from kornia.models.dexined import DexiNed
    except ImportError:
        from kornia.filters import DexiNed
    out_dir = os.path.join(root, f'bsds_{split}'); os.makedirs(out_dir, exist_ok=True)
    todo = [d for d in data if not os.path.exists(os.path.join(out_dir, d['name'] + '.png'))]
    if not todo:
        return out_dir
    net = DexiNed(pretrained=True).eval()
    mean = np.array([103.939, 116.779, 123.68], np.float32)
    t0 = time.time()
    for k, d in enumerate(todo):
        bgr = d['img'][..., ::-1].astype(np.float32)
        x = torch.from_numpy((bgr - mean).transpose(2, 0, 1)[None].copy())
        h, w = x.shape[2:]; H, W = -(-h // 16) * 16, -(-w // 16) * 16
        with torch.no_grad():
            o = net(F.interpolate(x, (H, W), mode='bilinear', align_corners=False))
            o = o[-1] if isinstance(o, (list, tuple)) else o
            o = F.interpolate(o, (h, w), mode='bilinear', align_corners=False)[0, 0].numpy()
        p = 1 / (1 + np.exp(-o)); p = (p - p.min()) / (p.max() - p.min() + 1e-12)
        cv2.imwrite(os.path.join(out_dir, d['name'] + '.png'), np.round(p * 255).astype(np.uint8))
        if k % 25 == 0:
            print(f'    dexined {split} {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)', flush=True)
    return out_dir


def decor_match(data, ckpt):
    """HED에서 hi/lo 이상인 픽셀 비율과 같은 비율이 되는 DexiNed 값 (둘 다 σ=2 가우시안 블러 뒤, 앱과 같음)"""
    import numpy as np, torch
    from scipy import ndimage as ndi
    sys.path.insert(0, HERE)
    from hed_model import HED_MEAN, load_hed_ft
    hed = load_hed_ft(ckpt)
    hs, ds = [], []
    for d in data:
        bgr = d['img'][..., ::-1].astype(np.float32)
        x = torch.from_numpy((bgr - np.array(HED_MEAN, np.float32)).transpose(2, 0, 1)[None].copy())
        with torch.no_grad():
            p = torch.sigmoid(hed(x)[-1])[0, 0].numpy()
        hs.append(ndi.gaussian_filter(p, HED_DECOR['sigma']).ravel())
        ds.append(ndi.gaussian_filter(d['edges'][GRAD], HED_DECOR['sigma']).ravel())
    hs, ds = np.concatenate(hs), np.concatenate(ds)
    f_hi, f_lo = float((hs >= HED_DECOR['hi']).mean()), float((hs >= HED_DECOR['lo']).mean())
    return dict(frac_hi=f_hi, frac_lo=f_lo,
                dexined_hi=float(np.quantile(ds, 1 - f_hi)), dexined_lo=float(np.quantile(ds, 1 - f_lo)),
                hed_pctl=[float(np.quantile(hs, q)) for q in (0.5, 0.9, 0.99)],
                dexined_pctl=[float(np.quantile(ds, q)) for q in (0.5, 0.9, 0.99)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--notebook', required=True)
    ap.add_argument('--edge-repo', required=True, help='팀원 edge/edge 폴더 (data/unified_data.py, data/evaluation.py)')
    ap.add_argument('--work', default=os.path.join(HERE, 'data', 'seg_work'))
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--hed-ckpt', default=os.path.join(HERE, 'models', 'hed_ft_best.pt'))
    args = ap.parse_args()
    work = os.path.abspath(args.work); os.makedirs(work, exist_ok=True)
    os.environ.update(EDGE_WORK=work, EDGE_REPO=os.path.abspath(args.edge_repo), EDGE_OUT=work,
                      NB_DATASET='bsds', NB_MODE='full', NB_EDGE_MODELS='', NB_EDGE_MODEL=GRAD, NB_N_VAL='100', NB_JOBS='1')
    data_src, space_src = build_module(os.path.abspath(args.notebook), work)
    sys.path.insert(0, work); os.chdir(work)
    import nb_seg as nb                                     # 셀 실행 (없으면 BSDS500 다운로드·변환까지)
    exec(data_src, vars(nb))                                # TUNE(33) / VAL(67) / TEST(200) — 노트북과 같은 시드
    exec(space_src, vars(nb))                               # SPACE, random_configs
    TUNE, VAL, TEST = nb.TUNE, nb.VAL, nb.TEST

    print('[1] DexiNed 확률맵', flush=True)
    root = os.path.join(work, 'probs', GRAD)
    nb.attach_edges(TUNE + VAL, GRAD, dexined_maps(TUNE + VAL, 'val', root))
    nb.attach_edges(TEST, GRAD, dexined_maps(TEST, 'test', root))

    from multiprocessing import Pool
    R = {}
    with Pool(args.jobs, initializer=_init, initargs=(work,)) as pool:
        ev = make_eval(pool, nb); S = nb.summarize
        DEF = {**nb.DEFAULTS['ws'], 'grad': GRAD}

        print('[2] 확인: 기본 파라미터, 탐색+선택 val 100장 (노트북 표: dexined cov_ODS 0.548)', flush=True)
        r = ev('ws', DEF, TUNE + VAL, desc='기본'); R['check_default_sel100'] = S(r)
        print('    cov_ODS', round(R['check_default_sel100']['cov_ODS'], 3), 'scale', R['check_default_sel100']['best_scale'])

        print('[3] 랜덤 서치 (탐색용 val 33장)', flush=True)
        res = []
        for ci, cfg in enumerate(nb.random_configs('ws', nb.CFG['n_trials'], seed=7)):
            cfg = {**cfg, 'grad': GRAD}
            res.append((S(ev('ws', cfg, TUNE, desc=f'{ci + 1}/{nb.CFG["n_trials"]}'))['cov_ODS'], cfg))
        res.sort(key=lambda x: -x[0]); R['search'] = [dict(cov_ODS=c, cfg=g) for c, g in res]
        print('    최고', round(res[0][0], 3), res[0][1])

        print('[4] 선택 (선택용 val 67장: 상위 3개 + 기본)', flush=True)
        cands = [DEF] + [c for _, c in res[:3] if c != DEF]
        scored = [(S(rr)['cov_ODS'], c, rr) for c in cands for rr in [ev('ws', c, VAL, desc='val')]]
        best = max(scored, key=lambda x: x[0])
        R['val'] = [dict(cov_ODS=s, cfg=c, best_scale=S(rr)['best_scale']) for s, c, rr in scored]
        R['best'] = dict(cfg=best[1], val_cov_ODS=best[0], val_best_scale=S(best[2])['best_scale'], is_default=best[1] == DEF)
        print('    선택', R['best'])

        print('[5] test 200장 (한 번만, 스케일은 val에서 정한 값)', flush=True)
        s_def = S(scored[0][2])['best_scale']; s_sel = R['best']['val_best_scale']
        R['test'] = {}
        for tag, cfg, sc in [('기본', DEF, s_def), ('튜닝', best[1], s_sel)]:
            rr = ev('ws', cfg, TEST, desc=f'test {tag}')
            R['test'][tag] = dict(scale=sc, **nb.at_scale(rr, sc), cov_ODS=S(rr)['cov_ODS'], sec_per_img=S(rr)['sec_per_img'])
            print('   ', tag, {k: round(v, 3) if isinstance(v, float) else v for k, v in R['test'][tag].items()})

    print('[6] 장식선 임계값 (HED 분포 위치 맞추기, 탐색+선택 val 100장)', flush=True)
    R['decor'] = decor_match(TUNE + VAL, args.hed_ckpt); print('   ', R['decor'])
    out = os.path.join(work, 'dexined_ws_result.json')
    json.dump(R, open(out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=float)
    print('→', out)


if __name__ == '__main__':
    main()
