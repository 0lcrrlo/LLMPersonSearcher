# LLMPersonSearcher

## YOLO 인물 탐지

YOLO는 현재 환경에 자동으로 포함되지 않는 선택 의존성입니다. 설치하면
Ultralytics가 모델 가중치(`yolo11n.pt`)를 처음 실행할 때 다운로드합니다.

```bash
python -m pip install -e ".[yolo]"
```

annotation이 없는 이벤트 입력 frame에서 인물 탐지와 crop 저장을 실행합니다.
`--limit`은 frame 수 제한이며, 먼저 소량으로 모델과 경로를 확인하세요.

```bash
PYTHONPATH=src python scripts/ingest_yolo.py \
  --images "data/지하철 역사 내 CCTV 이상행동 영상/Training" \
  --event-class "개집표기 무단진입" \
  --split inference \
  --limit 10 \
  --confidence 0.25
```

탐지 결과는 annotation ingestion과 동일하게 `artifacts/search.db`의
`person_detection`에 저장되고, crop은 `artifacts/crops`에 저장됩니다.
YOLO 탐지에는 `global_id`가 없으므로 실행별 synthetic ID를 사용합니다.
동일 frame을 다시 넣을 때는 기존 unique index에 의해 중복이 무시됩니다.

## 저장된 인물 detection 조회

먼저 annotation ingestion으로 SQLite DB를 생성합니다.

```bash
PYTHONPATH=src python scripts/ingest_annotations.py \
  --annotations "data/지하철 역사 내 CCTV 이상행동 영상/Training" \
  --images "data/지하철 역사 내 CCTV 이상행동 영상/Training" \
  --event-class "개집표기 무단진입" \
  --limit 10 \
  --batch-size 3
```

그 다음 CLI로 저장된 인물을 조회합니다.

```bash
PYTHONPATH=src python scripts/query_detections.py \
  --database artifacts/search.db \
  --event-class "개집표기 무단진입" \
  --category person \
  --limit 20
```

사용 가능한 필터는 `--event-class`, `--split`, `--video-id`,
`--global-id`, `--category`, `--limit`입니다.

## Person attribute schema

LLM/parser 또는 vision attribute extractor의 조건은 다음 canonical field로
정규화됩니다.

```text
category: upper_body | lower_body | outerwear | bag | ...
color: blue | black | ...
item_type: t_shirt | jeans | ...
```

`person_detection`이 사람 crop의 위치/이벤트 메타데이터를 보관하고,
`person_attribute`가 detection별 의류/액세서리 속성을 보관합니다.
`colors`처럼 한 조건에 여러 색상이 있으면 DB에는 색상별 행으로 저장해
각 필드를 인덱싱할 수 있도록 했습니다.

## 실제 Ollama parser 테스트

현재 LLM provider는 외부 API가 아니라 로컬 Ollama입니다. 먼저 Ollama가
실행 중이고 모델이 준비되어 있어야 합니다.

```bash
ollama serve
ollama pull qwen2.5:7b
python -m pip install -e ".[ollama]"
```

한 문장을 실제 모델에 전달해 구조화 결과를 확인합니다.

```bash
PYTHONPATH=src python scripts/test_ollama_parser.py \
  "파란 상의에 검은 하의를 입은 사람 찾아줘"
```

출력은 DB 검색 전에 사용하는 canonical 조건입니다.

```json
{
  "clothing": [
    {"category": "upper_body", "colors": ["blue"], "item_type": "t_shirt"},
    {"category": "lower_body", "colors": ["black"], "item_type": "jeans"}
  ],
  "accessories": [],
  "gender": ""
}
```

`pytest`는 비용과 서버 상태에 영향을 받지 않도록 FakeClient를 사용하고,
위 명령이 실제 Ollama integration test입니다.

## 자연어로 저장된 crop 검색

`person_attribute`에 저장된 속성이 있는 detection을 대상으로 Ollama가
자연어 조건을 파싱하고, 모든 의류/액세서리 조건을 같은 detection에 적용해
일치하는 crop 경로를 반환합니다. 의류 속성은 `feat/person-attribute-extractor`
단계에서 실제 crop 이미지로부터 저장해야 검색 결과가 생성됩니다.

```bash
PYTHONPATH=src python scripts/search_person.py \
  "파란 상의에 검은 하의를 입은 사람 찾아줘" \
  --database artifacts/search.db
```

한 조건 안의 여러 색상은 OR로, 서로 다른 의류/액세서리 조건은 AND로
검색합니다. 현재 gender는 DB에 저장하지 않으므로 검색할 수 없습니다.

## 초기 attribute extractor: 수동 JSON

현재 YOLO는 사람 위치만 찾고 의류 속성은 생성하지 않습니다. 가장 빠른
end-to-end 시연을 위해 detection별 수동 attribute JSON을 검증·정규화한 뒤
`person_attribute`에 저장할 수 있습니다.

`attributes.json` 예시:

```json
[
  {
    "detection_id": 1,
    "confidence": 0.9,
    "clothing": [
      {"category": "상의", "colors": ["파란색"], "item_type": "반팔티"},
      {"category": "하의", "colors": ["검은색"], "item_type": "청바지"}
    ],
    "accessories": []
  }
]
```

실행 순서:

```bash
PYTHONPATH=src python scripts/attach_attributes.py \
  --database artifacts/search.db \
  --attributes attributes.json

PYTHONPATH=src python scripts/search_person.py \
  "파란 상의에 검은 하의를 입은 사람 찾아줘" \
  --database artifacts/search.db
```

수동 JSON의 `source`는 `manual`로 저장됩니다. 이후 CLIP, 의류 attribute
모델 또는 VLM extractor도 같은 `PersonAttribute` 저장 계약을 사용하면 됩니다.

실제 Ollama는 로컬 모델 상태에 따라 같은 입력을 다르게 해석할 수 있으므로,
검색 결과보다 먼저 `Parsed condition`이 의도한 canonical 값인지 확인하세요.
파서가 `blue`와 `black` 대신 다른 색상을 출력하면 해당 검색 결과는 신뢰하지
말고 parser 실행을 다시 확인해야 합니다.

## 경량 Re-ID 프로토타입

현재 Re-ID 시연은 추가 학습 없이 crop의 RGB 색상 히스토그램을 임베딩으로
만들고 cosine similarity로 후보를 재랭킹합니다. 이는 복장 색상 기반의
개념증명이며, 실제 사람 Re-ID 모델이나 동일인 보장을 의미하지 않습니다.

기준 crop과 DB의 모든 인물 crop 비교:

```bash
PYTHONPATH=src python scripts/search_reid.py \
  --reference artifacts/crops/training/.../1_0.jpg \
  --database artifacts/search.db \
  --limit 20
```

자연어 조건으로 후보를 먼저 좁힌 뒤 Re-ID 유사도로 재랭킹:

```bash
PYTHONPATH=src python scripts/search_reid.py \
  --reference artifacts/crops/training/.../1_0.jpg \
  --query "파란 상의에 검은 하의를 입은 사람 찾아줘" \
  --database artifacts/search.db \
  --limit 20
```

출력의 `similarity`가 높을수록 기준 crop과 색상 분포가 유사합니다.

## 스키마-다중모달 라우터

표준 속성 검색과 다중모달 검색을 쿼리 난이도에 따라 분기합니다.

- 기존 표준 속성만 존재: `standard_sql`
- 검증된 지식사전 용어가 존재: `dictionary_sql`
- 정형 속성으로 해석할 수 없는 모호한 쿼리: `multimodal_fallback`

```bash
PYTHONPATH=src python scripts/demo_schema_router.py \
  "크롭톱과 버뮤다 팬츠를 입은 사람이 어두운 CCTV에서 보이는 사람"
```

실제 CCTV crop과 OpenCLIP을 결합한 hybrid ranking은 다음 명령으로 실행합니다.

```bash
PYTHONPATH=src python scripts/demo_multimodal_search.py \
  "파란 상의에 검은 하의를 입은 사람" \
  --database artifacts/search.db \
  --limit 10 \
  --output artifacts/multimodal_search_report.json
```

최종 점수는 다음 세 신호를 결합합니다.

```text
hybrid = SQL exact match
       + CLIP text-image similarity
       + color histogram Re-ID similarity
```

## 미학습 패션 용어 지식 사전

`knowledge_dictionary` 테이블은 기본 패션 용어와 Ollama가 검증한 신조어
매핑을 저장합니다. 기본 confidence threshold는 `0.9`입니다.

```bash
PYTHONPATH=src python scripts/demo_knowledge_dictionary.py \
  "크롭톱과 버뮤다 팬츠를 입은 사람 찾아줘"
```

처리 흐름:

```text
natural-language query
→ unknown-term detection
→ Ollama inference
→ confidence threshold
→ verified dictionary cache
→ standard SQL taxonomy
```

`0.9` 미만 매핑은 `rejected` 상태로 기록하며 검색 캐시에서 사용하지 않습니다.
0.9 이상 매핑만 다음 쿼리의 즉시 치환에 사용합니다.

## 지식 사전 교차 평가

threshold별로 여러 번 실행해 precision, recall, 잘못 학습한 매핑 수,
Ollama 호출 수, 캐시 hit 수, 평균 latency를 측정합니다.

```bash
PYTHONPATH=src python scripts/evaluate_knowledge_dictionary.py \
  --runs 3 \
  --output artifacts/knowledge_dictionary_evaluation.json
```

평가는 고정 사전 baseline과 `0.7`, `0.8`, `0.9`, `0.95` threshold를
교차 비교하며, 실제 `artifacts/search.db`의 detection/crop 준비 상태도 함께
보고합니다. 수동 attribute는 실제 의류 ground truth가 아니므로 검색 정확도
평가와 분리해서 해석합니다.

30개 신조어 세트로 한 차례 실행한 결과는 별도 보고서에 저장할 수 있습니다.

```bash
PYTHONPATH=src python scripts/evaluate_knowledge_dictionary.py \
  --runs 1 \
  --output artifacts/knowledge_dictionary_evaluation_30terms.json
```

첫 30개 확장 평가에서는 threshold를 변경해도 wrong-learning이 약 11건으로
동일하게 남았습니다. 이는 threshold보다 canonical mapping과 few-shot 범주를
추가로 개선해야 한다는 근거가 됩니다.

## CLIP zero-shot 임시 attribute 추출

전용 attribute 모델이 없는 상태에서도 실제 crop에서 clothing attribute를
추정할 수 있도록 CLIP zero-shot extractor를 제공합니다.

상체와 하체 crop을 각각 분리해 item type과 color 후보를 비교하며,
유사도와 후보 간 margin이 부족하면 attribute를 저장하지 않거나
`unknown` color로 표시합니다.

```bash
PYTHONPATH=src python scripts/ingest_clip_attributes.py \
  --database artifacts/search.db \
  --limit 10 \
  --confidence 0.20 \
  --device cpu \
  --output artifacts/clip_attribute_batch_report.json
```

이 방식은 임시 baseline으로만 사용합니다.

- 실제 의류 ground truth가 아니다.
- 특히 작은 crop과 복잡한 배경에서 오분류가 발생할 수 있다.
- zero-shot confidence를 최종 정확도로 해석하면 안 된다.
- 전용 attribute 모델이나 VLM ground truth가 준비되면
  `source=clip_zero_shot` 대신 `source=vision`으로 교체한다.