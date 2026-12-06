"""
eval_ws_dataset.py — 분할 노트북(v6)의 Watershed 평가를 HED 확률맵으로 다른 데이터셋(PASCAL-Context)에서 돌리기

  python3 ml/eval_ws_dataset.py --dataset bsds   --notebook <v6.ipynb> --edge-repo <edge/edge>   # 확인용
  python3 ml/eval_ws_dataset.py --dataset pascal --notebook <v6.ipynb> --edge-repo <edge/edge>

팀 프로토콜: BSDS와 PASCAL은 따로 튜닝하고 따로 보고한다 (edge/data/README.md).
노트북 셀은 tune_ws_dexined.py와 같은 방식으로 노트북 파일에서 그대로 가져와 실행한다.

HED 확률맵: train_edge_models.py Net.predict와 같음 (BGR − HED_MEAN, 크기 조정 없음, fuse → sigmoid, 정규화 없음),
            eval_edge.py와 같은 8bit PNG로 저장 → <work>/probs/hed_ft/<데이터셋>_<split>/<id>.png

--dataset bsds   : 확인만. 기본 파라미터 · 탐색+선택 val 100장 cov_ODS가 노트북 '엣지 모델 선택' 표의 hed_ft 0.585와 같은지
--dataset pascal :
  [a] BSDS에서 튜닝한 설정(앱 설정) 그대로 → 구역 수는 PASCAL 선택용 val에서 고름 → test   ← 보고서 주 결과
  [b] 기준선: 기본 설정(HED), Di Zenzo(엣지 모델 없음), k-means(기존 앱 방식, BSDS 튜닝 설정)
  [c] PASCAL 탐색용 val에서 랜덤 서치(20개, seed 7) → 선택용 val에서 선택 → test          ← 참고 결과
  test 점수는 모두 팀 공식 평가(SegEvaluator, 고정 설정·고정 구역 수, test는 한 번만)
결과: <work>/ws_<데이터셋>_result.json
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tune_ws_dexined as tw

GRAD = 'hed_ft'
# 노트북 v6 best_params.json (BSDS 튜닝 결과) — 앱 coloringBook.js WS_CFG와 같음 (min_area_ratio만 앱에서 0.002로 바꿈)
BSDS_WS = dict(pm_iters=0, pm_K=3.0, levels=96, cost='edge', beta=4.0, edge_sigma=2.0, min_area_ratio=0.0)
BSDS_KM = dict(blur=0, space='lab', min_area_ratio=0.002)
BSDS_SCALE = {'ws': 40, 'km': 3}


def hed_maps(data, dataset, split, root, ckpt):
    import cv2, numpy as np, torch
    from hed_model import HED_MEAN, load_hed_ft
    out_dir = os.path.join(root, f'{dataset}_{split}'); os.makedirs(out_dir, exist_ok=True)
    todo = [d for d in data if not os.path.exists(os.path.join(out_dir, d['name'] + '.png'))]
    if not todo:
        return out_dir
    hed, mean, t0 = load_hed_ft(ckpt), np.array(HED_MEAN, np.float32), time.time()
    for k, d in enumerate(todo):
        bgr = d['img'][..., ::-1].astype(np.float32)            # 노트북 데이터는 RGB
        x = torch.from_numpy((bgr - mean).transpose(2, 0, 1)[None].copy())
        with torch.no_grad():
            p = torch.sigmoid(hed(x)[-1])[0, 0].numpy()
        cv2.imwrite(os.path.join(out_dir, d['name'] + '.png'), np.round(p * 255).astype(np.uint8))
        if k % 100 == 0:
            print(f'    hed {dataset}_{split} {k + 1}/{len(todo)} ({time.time() - t0:.0f}s)', flush=True)
    return out_dir


def _load(ref):
    """작업자: (데이터셋, split, id, 확률맵 폴더)로 이미지·GT·HED 맵을 디스크에서 읽음
    (PASCAL test 1,249장을 주 프로세스에 다 올리면 메모리 7.7GB PC에서 부족 → 이미지마다 작업자가 직접 읽음)"""
    ds, split, name, edge_dir = ref
    NB = tw.NB
    bgr, seg, bnd = NB.load_sample(ds, split, name, NB.UNI)
    img = np.ascontiguousarray(bgr[..., ::-1])
    gts = [NB.compact(s) for s in seg]
    edges = {GRAD: NB.load_edge_file(os.path.join(edge_dir, name + '.png'), img.shape[:2])}
    return dict(name=name, img=img, gts=gts, gts_flat=[g.ravel() for g in gts], seg=seg, bnd=bnd, edges=edges)


def _lazy_task(t):
    ref, method, params, scales = t
    NB = tw.NB
    NB._G.update(data=[_load(ref)], method=method, params=params, scales=scales)
    return NB._work(0)


def _official(t):
    """작업자: 구역 지도를 만들고 scale마다 SegEvaluator 한 장 점수(행)를 돌려줌"""
    ref, method, params, scales = t
    NB = tw.NB
    d = _load(ref)
    segs = NB.run_method(d['img'], method, params, scales, d.get('edges'))
    out = {}
    for s in scales:
        ev = NB.SegEvaluator(); ev.add(segs[s], d['seg'], d['bnd'], img_id=d['name']); out[s] = ev.rows[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['bsds', 'pascal'], required=True)
    ap.add_argument('--notebook', required=True)
    ap.add_argument('--edge-repo', required=True)
    ap.add_argument('--work', default=os.path.join(HERE, 'data', 'seg_work'))
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--hed-ckpt', default=os.path.join(HERE, 'models', 'hed_ft_best.pt'))
    args = ap.parse_args()
    work = os.path.abspath(args.work); os.makedirs(work, exist_ok=True)
    os.environ.update(EDGE_WORK=work, EDGE_REPO=os.path.abspath(args.edge_repo), EDGE_OUT=work,
                      NB_DATASET=args.dataset, NB_MODE='full', NB_EDGE_MODELS='', NB_EDGE_MODEL=GRAD,
                      NB_N_VAL='100', NB_JOBS='1')
    data_src, space_src = tw.build_module(os.path.abspath(args.notebook), work)
    sys.path.insert(0, work); os.chdir(work)
    import nb_seg as nb
    # test는 이름 목록만 (이미지는 작업자가 읽음). 노트북 셀의 test 로드 한 줄만 바꾸고 나머지(시드·분할)는 그대로
    test_line = "TEST = load_unified(DATASET, 'test', CFG['n_test'])"
    assert data_src.count(test_line) == 1 and nb.CFG['n_test'] == 0
    exec(data_src.replace(test_line, "TEST = [dict(name=n) for n in list_ids(DATASET, 'test', UNI)]"), vars(nb))
    exec(space_src, vars(nb))
    TUNE, VAL, TEST = nb.TUNE, nb.VAL, nb.TEST
    ds = args.dataset

    print(f'[1] HED 확률맵 ({ds})', flush=True)
    root = os.path.join(work, 'probs', GRAD)
    val_dir = hed_maps(TUNE + VAL, ds, 'val', root, args.hed_ckpt)
    test_dir = os.path.join(root, f'{ds}_test')
    if ds == 'pascal':
        missing = [d['name'] for d in TEST if not os.path.exists(os.path.join(test_dir, d['name'] + '.png'))]
        if missing:                                         # 없는 것만 한 장씩 읽어서 만듦
            for i in range(0, len(missing), 50):
                part = [dict(name=n, img=np.ascontiguousarray(nb.load_sample(ds, 'test', n, nb.UNI)[0][..., ::-1]))
                        for n in missing[i:i + 50]]
                hed_maps(part, ds, 'test', root, args.hed_ckpt)
        print(f'    test 확률맵 {len(TEST)}장 준비됨', flush=True)
    REF = {id(d): (ds, 'val', d['name'], val_dir) for d in TUNE + VAL}
    REF.update({id(d): (ds, 'test', d['name'], test_dir) for d in TEST})
    for d in TUNE + VAL:                                    # 주 프로세스 메모리 줄이기 (작업자가 디스크에서 다시 읽음)
        for k in ('img', 'gts', 'gts_flat', 'seg', 'bnd'):
            d.pop(k, None)

    from multiprocessing import Pool
    R = dict(dataset=ds, n=dict(tune=len(TUNE), val=len(VAL), test=len(TEST)))
    with Pool(args.jobs, initializer=tw._init, initargs=(work,)) as pool:
        S = nb.summarize

        def ev(method, params, data, desc):
            t0 = time.time()
            sc = nb.scales_for(method)
            res = list(pool.imap(_lazy_task, [(REF[id(d)], method, params, sc) for d in data], chunksize=2))
            print(f'    {desc}: {len(data)}장 {time.time() - t0:.0f}s', flush=True)
            import numpy as np
            return dict(M=np.stack([r[0] for r in res]), C=np.stack([r[1] for r in res]),
                        T=float(np.mean([r[2] for r in res])), scales=sc)

        def official(method, params, data, scales, desc):
            t0 = time.time()
            rows = list(pool.imap(_official, [(REF[id(d)], method, params, scales) for d in data], chunksize=2))
            print(f'    {desc}: test {len(data)}장 {time.time() - t0:.0f}s', flush=True)
            out = {}
            for s in scales:
                e = nb.SegEvaluator(); e.rows = [r[s] for r in rows]; out[s] = e.summary()
            return out

        def full(tag, method, params, extra_scales=()):
            """선택용 val에서 구역 수를 고르고 → test 공식 평가 (extra_scales는 참고용으로 같이 계산)"""
            v = S(ev(method, params, VAL, f'{tag} val'))
            scales = sorted({v['best_scale'], *extra_scales})
            t = official(method, params, TEST, scales, tag)
            R.setdefault('rows', []).append(dict(tag=tag, method=method, cfg=params, val=v, val_scale=v['best_scale'],
                                                 test=t[v['best_scale']], test_other_scales={s: t[s] for s in scales if s != v['best_scale']}))
            x = t[v['best_scale']]
            print(f'    → {tag}: val SC {v["cov_ODS"]:.3f} (구역 {v["best_scale"]}) | test SC {x["SC"]:.3f} PRI {x["PRI"]:.3f} '
                  f'VI {x["VI"]:.3f} F_b {x["F_b"]:.3f} 구역 {x["regions"]:.1f}', flush=True)

        if ds == 'bsds':
            print('[2] 확인: 기본 파라미터, 탐색+선택 val 100장 (노트북 표: hed_ft cov_ODS 0.585)', flush=True)
            R['check'] = S(ev('ws', {**nb.DEFAULTS['ws'], 'grad': GRAD}, TUNE + VAL, 'ws 기본'))
            print('    cov_ODS', round(R['check']['cov_ODS'], 3), 'scale', R['check']['best_scale'])
        else:
            print('[2] BSDS 튜닝 설정(앱) 그대로', flush=True)
            full('ws_bsds_tuned', 'ws', {**BSDS_WS, 'grad': GRAD}, extra_scales=[BSDS_SCALE['ws']])
            print('[3] 기준선', flush=True)
            full('ws_default_hed', 'ws', {**nb.DEFAULTS['ws'], 'grad': GRAD})
            full('ws_default_dizenzo', 'ws', {**nb.DEFAULTS['ws'], 'grad': 'dizenzo'})
            full('km_bsds_tuned', 'km', dict(BSDS_KM), extra_scales=[BSDS_SCALE['km']])
            print('[4] PASCAL 재튜닝 (탐색용 val 랜덤 서치 → 선택용 val)', flush=True)
            res = []
            for ci, cfg in enumerate(nb.random_configs('ws', nb.CFG['n_trials'], seed=7)):
                cfg = {**cfg, 'grad': GRAD}
                res.append((S(ev('ws', cfg, TUNE, f'{ci + 1}/{nb.CFG["n_trials"]}'))['cov_ODS'], cfg))
            res.sort(key=lambda x: -x[0]); R['search'] = [dict(cov_ODS=c, cfg=g) for c, g in res]
            cands = [{**nb.DEFAULTS['ws'], 'grad': GRAD}] + [c for _, c in res[:3]]
            scored = [(S(ev('ws', c, VAL, 'val 후보'))['cov_ODS'], c) for c in cands]
            best = max(scored, key=lambda x: x[0])[1]
            R['pascal_select'] = [dict(val_cov_ODS=s, cfg=c) for s, c in scored]
            print('    선택', best, flush=True)
            full('ws_pascal_tuned', 'ws', best)

    out = os.path.join(work, f'ws_{ds}_result.json')
    json.dump(R, open(out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=float)
    print('→', out)


if __name__ == '__main__':
    main()
