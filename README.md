# coloring-people

웹캠으로 사람을 찍으면 그 사진이 **색칠공부판**이 되고, 손동작으로 색을 집어 칠할 수 있는 브라우저 앱입니다.
손 추적·부위 분할·경계 검출이 모두 브라우저 안에서 돌아가며 사진은 서버로 보내지 않습니다.

## 사용법

| 동작 | 손동작 |
|---|---|
| 촬영 | ✌️ 브이를 1초 유지 → 3초 카운트다운 후 촬영 |
| 색 집기 | 화면 위 팔레트에서 엄지·검지를 붙이기 |
| 칠하기 | 색칠판 위에서 엄지·검지를 떼면 그 구역이 칠해짐 (마지막 칸은 지우개) |
| 처음으로 | ✊ 주먹을 1초 유지 |

마우스로도 팔레트 클릭 → 색칠판 클릭으로 칠할 수 있습니다.

## 파이프라인

```
웹캠 ─ MediaPipe Hand Landmarker (매 프레임) ─ 제스처 판별
  └─ 촬영 (480×360)
       ├─ 경계 검출 모델 (HED, ONNX)            → 픽셀별 경계 확률
       └─ MediaPipe Multiclass Selfie Segmenter → 부위 지도 (배경·머리카락·몸 피부·얼굴 피부·옷·기타)
            → 경계 보정 (배경 경계 약화, 부위 경계 추가)
            → Watershed 과분할 → RAG 병합 (부위가 다른 구역은 합치지 않음, 10구역)
            → 구역 경계선 + 장식선(눈·코·입) + 구역별 대표색 팔레트
```

경계 모델을 불러오지 못하면 Lab k-means 색 분할로 대체합니다.

## 폴더 구조

```
.
├── serve.py              # 로컬 서버 + 브라우저 자동 열기
├── web/                  # 앱 (정적 파일만으로 동작)
│   ├── index.html
│   ├── style.css
│   ├── models/           # hed.onnx (기본), edge_v2.onnx (TEED)
│   └── src/
│       ├── main.js           # 카메라 + 손 추적 루프
│       ├── coloringMode.js   # 상태 전환·화면 그리기
│       ├── gestures.js       # 브이·주먹·집기 판별
│       ├── coloringBook.js   # 색칠판·팔레트 생성
│       ├── edgeModel.js      # 경계 검출 ONNX 추론
│       ├── personMask.js     # 사람 마스크
│       ├── personParts.js    # 부위 분할
│       └── partsRefine.js    # 부위 지도 다듬기
├── edge/                 # 경계 검출: 데이터셋·평가(ODS/OIS/AP)·파인튜닝
├── segmentation/         # 영역 분할: Watershed/RAG 튜닝·평가 노트북과 스크립트
└── deploy/               # 웹에 넣을 모델 만들기: TEED 학습, HED·DexiNed ONNX 변환
    ├── models/
    └── samples/
```

자세한 내용: [edge/README.md](edge/README.md), [edge/MODELS.md](edge/MODELS.md), [edge/data/README.md](edge/data/README.md)

## 실행

> `index.html`을 더블클릭해서 열면 **작동하지 않습니다.** (브라우저가 `file://`에서는 모델 파일 로딩을 막습니다.) 아래처럼 로컬 서버로 열어야 합니다.

**준비물:** 웹캠, Chrome 또는 Edge, Python 3 (설치 확인: 터미널에 `python --version`), 인터넷 연결 (손 추적 모델을 CDN에서 받아옴)

**1. 저장소 받기**

```bash
git clone https://github.com/kyeun293/Coloring-people.git
cd Coloring-people
```

이미 받았다면 터미널에서 이 폴더(`README.md`가 있는 곳)로 이동만 하면 됩니다.

**2. 실행** — 이 명령 하나로 서버가 켜지고 브라우저에 앱이 자동으로 열립니다.

```bash
python serve.py
```

이 터미널은 끄지 말고 그대로 두세요. 브라우저가 안 열리면 주소창에 직접 `http://localhost:5500/web/`을 입력하세요 (끝의 `/web/`까지).

> **Windows에서 `python`을 쳤는데 `Python`만 출력되거나 Microsoft Store가 열리면**, 그건 진짜 파이썬이 아니라 Windows 기본 바로가기입니다. 대신 이렇게 실행하세요:
>
> ```powershell
> py serve.py
> ```
>
> (macOS·Linux에서 `python`이 없으면 `python3 serve.py`)

**3. 카메라 허용**

주소창 아래에 카메라 권한 팝업이 뜨면 **허용**을 누릅니다. 첫 실행은 모델을 받느라 몇 초 걸릴 수 있습니다.

**끄기:** 서버를 켠 터미널에서 `Ctrl + C`

> **VS Code를 쓴다면:** Live Server 확장을 설치 → `web/index.html`을 우클릭 → **Open with Live Server**. 위 2단계를 대신합니다.

- 경계 모델 바꾸기: `?edge=teed` 또는 `?edge=dexined` (기본 `hed`). DexiNed는 용량 때문에 저장소에 없으므로 `deploy/export_dexined.py`로 먼저 만듭니다.
- 카메라를 다른 앱이 쓰고 있으면 `NotReadableError`가 납니다. 다른 탭·앱을 닫고 새로고침하세요.

## 모델 만들기

```bash
pip install torch scipy opencv-python-headless onnx onnxruntime numpy kornia

# HED: 파인튜닝 체크포인트(deploy/models/hed_ft_best.pt) → web/models/hed.onnx
python deploy/export_hed.py

# DexiNed: 공개 가중치 → web/models/dexined.onnx
python deploy/export_dexined.py

# TEED: BSDS500으로 직접 학습 → web/models/edge_v2.onnx
git clone --depth 1 https://github.com/BIDS/BSDS500.git deploy/data/bsds_repo
python deploy/train_edge.py --name edge_v2 --pos 0.5
```

## 실험 재현

```bash
python edge/data/unified_data.py          # BSDS500 + PASCAL-Context 통일 데이터셋 (한 번만)
python edge/eval_edge.py --splits val     # 경계 검출 모델 평가
python edge/train_edge_models.py --help   # 경계 검출 모델 파인튜닝 (Colab: edge/train_colab.ipynb)
python segmentation/eval_ws_dataset.py --dataset pascal   # 분할 평가 (HED 체크포인트 필요)
```

분할 튜닝 과정은 [segmentation/bsds_segmentation_eval.ipynb](segmentation/bsds_segmentation_eval.ipynb)에 있습니다.
