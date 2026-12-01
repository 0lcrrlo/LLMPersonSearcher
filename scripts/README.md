# scripts

모든 스크립트는 저장소 루트에서 `PYTHONPATH=src`로 실행합니다. 각 파일 맨 위 docstring에 사용법이 있습니다.

## 색인 (갤러리 만들기)

| 스크립트 | 내용 |
|---|---|
| `ingest_annotations.py` | annotation 박스로 인물 crop 생성 → `person_detection` |
| `ingest_yolo.py` | annotation이 없는 frame에서 YOLO로 인물 탐지·crop |
| `ingest_attributes.py` | VLM 속성 추출 (`--backend vlm / vlm-cues / vlm-person`) → `person_attribute` |
| `ingest_clip_attributes.py`, `attach_attributes.py` | 초기 방식: CLIP zero-shot 속성, 수동 JSON 속성 |

## 검색 (명령줄)

| 스크립트 | 내용 |
|---|---|
| `search_graph.py` | 제약 그래프 해석 + 실행, 조건별 설명 출력 |
| `search_person.py`, `search_reid.py`, `query_detections.py` | 초기 버전: 평평한 스키마 검색, 색 히스토그램 Re-ID, DB 조회 |
| `interactive_parser.py`, `test_ollama_parser.py` | 파서 대화형 확인 |
| `demo_*.py` | 초기 기능별 데모 (지식 사전, 다중모달, 스키마 라우터) |

웹 데모는 `python -m person_searcher.app`입니다(루트 README 참고).

## 평가 (논문 결과)

| 스크립트 | 내용 |
|---|---|
| `evaluate_test2.py` | **최종 평가** (평가 세트, 설계 고정 후 1회 실행) |
| `posthoc_test2.py` | 평가 후 사후 분석 (인물 단위 재분석, c_s/c_p 제거, 오판독 확인) |
| `evaluate_test_set.py` | 첫 번째 평가 세트 (이전 설계) |
| `evaluate_graph_parser.py`, `evaluate_parser.py` | 질의 해석 평가 (표 1(a)) |
| `evaluate_attributes.py` | 속성 추출 평가 (표 1(b)) |
| `evaluate_real_search.py`, `evaluate_search.py`, `evaluate_person_cues.py` | 개발 데이터 검색 실험 |
| `compare_clip_models.py`, `attribute_ceiling.py`, `diagnose_failures.py` | 모델 선택, 상한 계산, 실패 분석 |
| `evaluate_clarification.py`, `significance.py`, `ablation_routing.py`, `simulate_uncertainty.py` | 추가 실험 (재질문, 라우팅, 시뮬레이션) |
| `evaluate_knowledge_dictionary.py`, `evaluate_term_decomposer.py` | 미학습 용어 사전 실험 |

## 라벨링과 그림

| 스크립트 | 내용 |
|---|---|
| `make_labeling_sheet.py`, `make_query_sheet.py`, `make_witness_sheet.py` | 오프라인 라벨링 / 질의 작성 HTML |
| `merge_labels.py`, `label_agreement.py`, `convert_human_queries.py` | 라벨 병합, 일치도, 형식 변환 |
| `figure_example.py`, `make_figure1.py` | 논문 그림 1 |
| `package_source.py` | SW 등록용 소스 묶음 생성 |
