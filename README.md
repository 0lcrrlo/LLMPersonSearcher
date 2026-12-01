# LLMPersonSearcher

**LLM 기반 자연어·이미지 질의 CCTV 인물 검색 관제 모듈**

목격자의 한국어 진술("40대쯤 여자 같았고, 아마 갈색 코트였던 것 같아요. 가방은 안 멨어요.")이나
사진 한 장으로 CCTV 인물 crop을 찾아 후보 순위를 보여주는 로컬 검색 모듈입니다.

- **질의 해석:** LLM(Qwen2.5-7B)이 진술을 *제약 그래프*로 바꿉니다. 각 조건은 부위·종류·색, 극성(있음·없음·기억 안 남), 확신도 c_s를 갖습니다.
- **속성 색인:** VLM(Qwen2.5-VL-7B)이 crop마다 의류, 성별, 연령대를 읽고, 3회 응답의 일치율로 신뢰도 c_p를 매깁니다.
- **점수 실행:** 조건을 필터로 쓰지 않고 모두 점수로 반영하므로, 진술이나 판독이 틀려도 정답이 후보에서 사라지지 않습니다.
- **임베딩 결합:** 보행자 검색 모델 IRRA의 텍스트-이미지 유사도와 속성 점수를 0.5:0.5로 결합합니다.
- **이미지 질의:** 사진을 올리면 YOLO로 인물을 잘라 IRRA 이미지 임베딩의 유사도로 찾습니다. 진술과 함께 쓸 수도 있습니다.

평가 결과(영상이 겹치지 않는 평가 세트, 갤러리 350장)는 [eval/RESULTS.md](eval/RESULTS.md)에 있습니다.
생성 질의 기준 R@5는 SQL 필터 0.03, 속성 점수만 0.15, IRRA 단독 0.20, 제안 방식 0.28입니다.

## 구성

```text
src/person_searcher/
  app/          로컬 웹 데모 (표준 라이브러리 http.server, localhost 전용)
  query/        질의 해석: 제약 그래프 파서, 추측 표지어 규칙, 용어 분해
  retrieval/    제약 그래프 실행 (점수 계산, IRRA 결합)
  vision/       VLM 속성 추출, IRRA / OpenCLIP 임베딩, YOLO 인물 탐지
  ingestion/    annotation / YOLO 기반 crop 생성
  storage/      SQLite 저장소
  domain/       제약 그래프, 어휘, 속성 스키마
scripts/        색인·평가·분석 스크립트 (scripts/README.md)
tests/          단위 테스트 (pytest)
eval/           라벨, 사람이 작성한 질의, 평가 결과 기록
docs/           개발 기록, SW 등록 자료
```

## 설치

Python 3.10 이상(개발 환경은 Windows 11, Python 3.12, CPU)이 필요합니다.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[demo,dev]"
```

외부 모델은 별도로 준비합니다(저장소에 포함하지 않음).

| 구성요소 | 준비 방법 |
|---|---|
| Ollama + Qwen2.5-7B | [Ollama](https://ollama.com) 설치 후 `ollama pull qwen2.5:7b` |
| Qwen2.5-VL-7B (색인 시) | `ollama pull qwen2.5vl:7b` |
| IRRA 가중치 | [IRRA](https://github.com/anosorae/IRRA) 저장소의 "Model & log for CUHK-PEDES"를 받아 `artifacts/third_party/irra_ckpt/best.pth`에 둡니다. 텐서만 읽고(`weights_only=True`) IRRA 코드는 실행하지 않습니다 |
| YOLO11n (이미지 질의 시) | `yolo11n.pt`를 저장소 루트에 둡니다(Ultralytics가 처음 실행할 때 자동으로 받습니다) |

## 데모 실행

```powershell
$env:PYTHONPATH = "src"
python -m person_searcher.app --database artifacts/test2_gallery.db --warmup
# 또는 설치 후: person-searcher-demo --database artifacts/test2_gallery.db
```

브라우저에서 <http://127.0.0.1:8765>를 엽니다.

- **목격자 진술로 찾기:** 진술을 입력하고 검색 방식(제안 방식, 속성 점수만, IRRA 단독, SQL 필터)을 고릅니다. "4가지 방식 비교"를 누르면 같은 질의의 상위 5명을 방식별로 나란히 보여줍니다. 화면에는 해석된 제약 그래프, IRRA 입력 문장, 남은 후보 수, 후보별 VLM 판독이 표시됩니다.
- **사진으로 찾기:** 사진을 올리거나 갤러리 crop을 고릅니다. 결과 카드의 "이 사람으로 다시 찾기"로도 이미지 질의를 시작할 수 있습니다. 진술을 함께 쓰면 두 점수를 0.5씩 결합합니다.
- **주소로 바로 검색:** `?q=질의문`을 붙이면 페이지를 열 때 바로 검색합니다.

질의 해석은 CPU에서 수십 초가 걸립니다. 같은 질의는 한 번만 해석하므로 방식 비교는 빠르게 끝납니다.
서버는 `127.0.0.1`에만 열립니다. 갤러리는 CCTV 영상이므로 외부에 공개하지 마세요.

> 이미지 질의와 진술+이미지 결합은 데모 기능이며 논문 평가에는 포함되지 않았습니다.

## 갤러리 만들기

데모는 다음 세 테이블을 가진 SQLite DB를 읽습니다. `person_detection`(crop 경로), `person_attribute`(VLM 판독), `crop_embedding`(IRRA 임베딩, 없으면 데모가 처음 실행할 때 계산)입니다.

```powershell
$env:PYTHONPATH = "src"
$data = "data\지하철 역사 내 CCTV 이상행동 영상\Training"

# 1) 인물 crop: annotation 박스 또는 YOLO 탐지
python scripts\ingest_annotations.py --annotations $data --images $data --database artifacts\my_gallery.db --limit 200
python scripts\ingest_yolo.py --images $data --event-class "개집표기 무단진입" --limit 10   # annotation이 없을 때

# 2) VLM 속성: 의류, 의류 세부(신발·무늬 등), 성별·연령대
foreach ($b in "vlm", "vlm-cues", "vlm-person") {
  python scripts\ingest_attributes.py --database artifacts\my_gallery.db --backend $b --model qwen2.5vl:7b --limit 0
}

# 3) 데모 실행 (IRRA 임베딩은 --warmup에서 계산해 DB에 저장)
python -m person_searcher.app --database artifacts\my_gallery.db --warmup
```

데이터셋은 AI Hub "지하철 역사 내 CCTV 이상행동 영상"입니다. 이용 약관상 재배포할 수 없으므로 `data/`와 `artifacts/`는 git에 올리지 않습니다.

## 테스트

```powershell
python -m pytest -q
```

## 외부 구성요소와 라이선스

[THIRD_PARTY.md](THIRD_PARTY.md)를 참고하세요. YOLO(Ultralytics)는 AGPL-3.0이고, IRRA 가중치는 연구용 데이터셋(CUHK-PEDES)으로 학습되었으므로 이 모듈은 비상업용 연구 목적으로 사용합니다.
