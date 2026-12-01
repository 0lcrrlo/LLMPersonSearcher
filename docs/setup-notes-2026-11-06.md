# 11.6 변경 사항
기존 스크립트는 해당 브랜치로 보존하며, 통합된 개발 환경은 `src/person_searcher` 내부를 기준으로 시작

## 1. 환경 설정 및 설치

Python 버전 3.10 이상

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install -e ".[dev,ollama]"
```

## 2. Annotation 크롭 생성
--annotations: [라벨] 디렉터리가 포함된 경로

--images: [원천] 디렉터리가 포함된 경로
(두 경로 모두 공통 데이터셋 경로로 지정)


```PowerShell
# 전체 데이터셋 처리
python scripts\ingest_annotations.py `
  --annotations "data\지하철 역사 내 CCTV 이상행동 영상\Training" `
  --images "data\지하철 역사 내 CCTV 이상행동 영상\Training"

# 소량 데이터 검증용
python scripts\ingest_annotations.py `
  --annotations "data\지하철 역사 내 CCTV 이상행동 영상\Training" `
  --images "data\지하철 역사 내 CCTV 이상행동 영상\Training" `
  --limit 10 `
  --batch-size 3
```

```Bash
PYTHONPATH=src python scripts/ingest_annotations.py \
  --annotations "data/지하철 역사 내 CCTV 이상행동 영상/Training" \
  --images "data/지하철 역사 내 CCTV 이상행동 영상/Training" \
  --limit 10 \
  --batch-size 3
```

* 기본적으로 artifacts/crops와 artifacts/search.db에 저장
* 이벤트별 annotation에 포함된 `person`/`child` 객체만 저장하며, 일반 프레임 전체를 DB에 저장하지 않음
* `Training`/`Validation`과 이벤트 클래스, 원본 영상명을 detection metadata에 보존
* 중복 실행은 unique index로 방지하며 이벤트/분할, 영상/프레임, global ID, category 인덱스를 생성
* 현재 구현 단계: Annotation의 바운딩 박스를 직접 활용 중이며, 향후 실제 탐지 이벤트 입력에는 YOLO 검출 및 의류 속성 추출 모듈을 별도로 연동할 예정

## 2-2. LLM/vision attribute schema

`person_detection`은 crop과 이벤트 정보를 저장하고, `person_attribute`는
다음 canonical 필드를 detection별로 저장합니다.

```text
attribute_group: clothing | accessories
category: upper_body | lower_body | outerwear | bag | ...
color: blue | black | ...
item_type: t_shirt | jeans | ...
confidence: 0.0 ~ 1.0
source: vision | llm | manual
```

기존 LLM 출력의 `color`/`type` 및 새 출력의 `colors`/`item_type`을 모두
받아 canonical 값으로 변환합니다. 하나의 조건에 여러 색상이 있으면 DB에는
색상별 attribute row로 분리해 저장합니다.

## 2-1. YOLO 인물 탐지

```bash
python -m pip install -e ".[yolo]"
PYTHONPATH=src python scripts/ingest_yolo.py \
  --images "data/지하철 역사 내 CCTV 이상행동 영상/Training" \
  --event-class "개집표기 무단진입" \
  --limit 10 \
  --confidence 0.25
```

`ultralytics`와 모델 가중치 설치/다운로드는 환경에 따라 오래 걸릴 수
있습니다. `--limit`으로 먼저 확인한 뒤 전체 처리를 실행합니다.

## 3. 자연어 Parser 실행 및 평가
### 3-1. Ollama 설치 및 모델 준비
```Bash
pip install ollama
ollama pull qwen2.5:7b
```
### 3-2. 대화형 파서 실행
```Bash
PYTHONPATH=src python scripts/interactive_parser.py --model qwen2.5:7b
```
### 3-3. 파서 배치 평가
```Bash
PYTHONPATH=src python scripts/evaluate_parser.py \
  --count 10 \
  --seed 42 \
  --model qwen2.5:7b
```
* 평가에서는 프로토타입과 마찬가지로 JSON/Pydantic 파싱 성공률을 측정
* 의미 정확도 및 이미지 검색 정확도는 향후 정답(=Ground Truth) 데이터셋이 추가된 뒤 별도로 평가될 예정

## 4. 실제 Ollama 연동 테스트

현재 parser는 외부 API가 아닌 로컬 Ollama와 `qwen2.5:7b`를 사용합니다.

```bash
ollama serve
ollama pull qwen2.5:7b
python -m pip install -e ".[ollama]"
PYTHONPATH=src python scripts/test_ollama_parser.py \
 "파란 상의에 검은 하의를 입은 사람 찾아줘"
```
## 5. 불확실성 인지 제약 그래프 검색 (feat/uncertainty-constraint-graph)

목격자형 한국어 진술을 **가중 제약 그래프**로 파싱하고, 세 가지 불확실성을 결합해
엣지별로 실행 방식을 결정합니다.

| 불확실성 | 기호 | 출처 |
|---|---|---|
| 화자 (목격자가 확신하는가) | `c_s` | LLM 판단 + 한국어 표지어 규칙(`query/hedge.py`) 교차 확인 |
| 지식 (용어를 제대로 이해했는가) | `c_k` | 고정 사전 1.0 / 자가학습 사전: self-consistency × 핵심 명사 일관성 × 스키마 유효성 |
| 지각 (영상 속성 추출이 정확한가) | `c_p` | `person_attribute.confidence` (attribute extractor 출력) |

- `w = c_s × c_k`. `w ≥ 0.8`이면 SQL hard filter, 그 미만이면 soft score, 부정은 NOT EXISTS 또는 감점, 기억 안 남은 무시합니다.
- 후보 제외는 **목격자와 카메라가 모두 확신할 때만** 일어납니다 (`c_p ≥ 0.7`인 모순 행이 있을 때).
- 결과가 0건이면 is-a 그래프를 따라 단계적으로 완화합니다 (`padded_coat → coat → outerwear`).
- 스키마 밖 수식어(cropped, oversized 등)는 `--clip` 옵션으로 CLIP 재정렬에 사용합니다.

```bash
PYTHONPATH=src python scripts/search_graph.py "아마 남색 패딩이었던 것 같은데 검정일 수도 있어요, 모자는 안 썼어요"
```

### 평가
```bash
# E1: 미등록 용어 매핑 검증 (eval/ood_terms.json, 56개 dev/test)
PYTHONPATH=src python scripts/evaluate_term_decomposer.py --samples 5
# E2: 쿼리 → 제약 그래프 파싱 (eval/graph_queries.json, 60개 dev/test)
PYTHONPATH=src python scripts/evaluate_graph_parser.py --split test --with-legacy
# E3-sim: 합성 갤러리 ablation (실제 정답 라벨이 생기기 전까지 사용하는 시뮬레이션)
PYTHONPATH=src python scripts/simulate_uncertainty.py --people 500 --queries 300 --seeds 3
```
- 평가셋의 few-shot 예시와 평가 항목은 겹치지 않게 분리되어 있습니다.
- E3-sim의 오류율은 모두 인자로 주어진 가정값이며, 결과 JSON에 함께 저장됩니다. 논문에는 시뮬레이션으로 명시해야 합니다.
