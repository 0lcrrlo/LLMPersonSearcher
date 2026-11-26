# 실험 결과 요약 (2026-11-20, branch feat/uncertainty-constraint-graph)

환경: qwen2.5:7b (Q4_K_M, Ollama, **100% CPU**), OpenCLIP 미사용(E3-sim), Windows 11.
원본 JSON은 `artifacts/`(gitignore)에 있으며, 아래 명령으로 재현할 수 있습니다.

## E1. 미등록 패션 용어 매핑 (보조 실험)

`scripts/evaluate_term_decomposer.py --terms eval/ood_terms_holdout.json` (k=5, T=0.7)

판정 기준: exact = category(상의/아우터는 같은 그룹)와 base_type이 정답,
safe = 상위 개념으로 일반화, harmful = 그 외. 오학습 = 채택된 harmful.

| 방법 (holdout 36) | exact 비율 | 채택 | 오학습 | 엄격 P | Coverage | AUROC(exact) | AUROC(harmful) |
|---|---|---|---|---|---|---|---|
| 고정 사전 | 0.00 | 0 | 0 | – | 0.00 | – | – |
| 핵심 명사 규칙 | 0.64 | 24 | 1 | 0.96 | 0.64 | – | – |
| LLM 자기 신뢰도 ≥0.9 | 0.78 | 31 | 1 | 0.87 | 0.75 | 0.78 | 0.98 |
| 자기 일관성 ≥0.8 | 0.78 | 30 | 4 | 0.87 | 0.72 | 0.75 | 0.65 |
| 검증 전용 ≥0.8 | 0.78 | 24 | 2 | 0.92 | 0.61 | 0.86 | 0.82 |
| head-anchored ≥0.8 | 0.78 | 27 | 3 | 0.89 | 0.67 | 0.86 | 0.79 |

- 개발용 셋(`ood_terms.json` test 41)에서는 head-anchored가 exact 0.59 → 0.73, 오학습 6 → 3이었지만,
  이 셋은 결과를 본 뒤 방법을 수정했으므로 **오염되었습니다**. holdout도 이번 결과를 확인했으므로 이후 수정 평가에는 쓰지 않습니다.
- 지연 시간: 단일 호출 4.1 s, k=5 19.3 s, adaptive(평균 2.75회) 10.5 s, 캐시 적중 1.6 ms.
- 실패 유형: (1) 가짜 핵심 명사(스냅'백'→가방), (2) 핵심 명사가 없을 때 enum 편향(클러치·숏 트렌치 → tote_bag).
- 결론: 핵심 명사 규칙이 고정밀(0.96)이지만 적용 범위가 64%로 제한됩니다. 자기 신뢰도 대비 우위는 이 규모(n=36)로는 주장할 수 없습니다.

## E2. 목격자형 질의 → 제약 그래프 파싱 (주 실험)

`scripts/evaluate_graph_parser.py --split test --with-legacy` (40개 질의, 71개 항목)

| 방법 | 항목 F1 | 극성 정확도 | 확신 구간 정확도 | soft 재현율 | 항목 완전 일치 | 질의 완전 일치 |
|---|---|---|---|---|---|---|
| 현행 파서 (자유 문자열 category) | 0.22 | 0.69 | 0.73 | 0.00 | 0.13 | 0.00 |
| 같은 LLM + 평평한 스키마 | 0.88 | (부정·망각 표현 불가) | 0.72 | 0.00 | 0.64 | 0.18 |
| 제약 그래프 (LLM 단독) | 0.96 | 0.99 | 0.91 | 0.68 | 0.80 | 0.55 |
| **제약 그래프 (LLM + 규칙 교차)** | **0.96** | **1.00** | **0.94** | **0.89** | **0.83** | **0.60** |

- dev 20개: 교차 확인 시 질의 완전 일치 0.85 → 0.95.
- 교차 확인의 이득은 주로 **soft 재현율**(추측 표현 검출)에서 나옵니다(0.68 → 0.89). 대신 hard 재현율이 1.00 → 0.96으로 떨어집니다(q38 "아니라" 절, q47 "아마"의 범위).
- 지연 시간(CPU): 파싱만 할 때 중앙값 13.1 s, 미등록 용어 첫 조회 포함 평균 16.7 s.
- 남은 오류: LLM 색상 환각(청바지 → blue, 3건), 부정·망각 항목 누락(4건), 미등록 용어 type 비움(맨투맨 등), "아니면" 선택 표현 미검출.
- 이 test 셋도 오류 분석을 위해 결과를 확인했으므로, 이후 수정은 새 질의 셋으로 평가해야 합니다.

## E3-sim. 세 불확실성 ablation (주 실험, 시뮬레이션)

`scripts/simulate_uncertainty.py --people 500 --queries 300 --seeds 3`, c_k는 E1 holdout 분포에서 표본 추출.
가정: 지각 색상 오류 15%, 타입 오류 10%, 추측 비율 35%, 기억 오류 P(err|추측)=0.40, P(err|단정)=0.08.

| 설정 (correlated) | R@1 | R@5 | R@10 | 정답 제외율 | 결과 0건 |
|---|---|---|---|---|---|
| 평평한 스키마 (전부 hard) | 0.30 | 0.33 | 0.33 | 0.67 | 0.57 |
| + 완화 검색 | 0.43 | 0.48 | 0.48 | 0.52 | 0.00 |
| **제안 (c_s + c_k + c_p)** | **0.54** | **0.73** | **0.79** | **0.09** | 0.00 |
| − c_s | 0.52 | 0.68 | 0.71 | 0.21 | 0.00 |
| − c_k | 0.54 | 0.72 | 0.78 | 0.12 | 0.00 |
| − c_p | 0.44 | 0.58 | 0.61 | 0.35 | 0.00 |

- 표준편차는 모두 0.03 이하입니다.
- uninformative 시나리오(추측과 오류가 무관, P(err)=0.15)에서는 제안 R@5 0.66, − c_s 0.68로 c_s의 이득이 사라집니다. c_s의 효과는 목격자 확신-정확도 관계(Wixted & Wells, 2017)라는 전제에 의존합니다.
- is-a 완화는 perception-aware 필터가 이미 결과 0건을 없애므로 시뮬레이션에서는 효과가 없습니다.

---

# 추가 결과 (2026-11-20 오후, branch feat/vision-attribute-extractor)

실행기 변경: 의류 종류(item_type)는 후보를 제외하지 않고 점수에만 반영한다(라벨러 간 상의 종류 κ=0.67 근거).
하위 종류만 다른 부정("치마가 아니라")은 감점으로 처리한다. CLIP은 동점 해소(tiebreak) 또는 혼합(가중치 0.2, 사전 고정)으로 쓴다.

## 라벨 신뢰도

`eval/attribute_labels_final.json`: 150 crop 중 106장 사용 가능. 2차 라벨러 50장, 불일치 31장은 합의로 확정.

| 항목 | 일치율 | κ |
|---|---|---|
| 상의 색 | 0.97 | 0.96 |
| 하의 종류 | 0.91 | 0.84 |
| 가방 | 0.88 | 0.80 |
| 하의 색 | 0.84 | 0.76 |
| 상의 종류 | 0.72 | 0.67 |
| 판단 불가 여부 | 0.70 | 0.20 |

## 속성 추출 (106 crop)

`scripts/evaluate_attributes.py --source vlm:qwen2.5vl:7b --source clip_zero_shot`
VLM: Qwen2.5-VL-7B, k≤3 샘플(조기 종료), c_p = 일치율 × min(1, 높이/160). CPU 약 60~100 s/crop.

| 방법 | 상의 색 | (답한 것 중 / 답한 비율) | 상의 종류 엄격/완화 | 하의 색 | (답한 것 중 / 답한 비율) | 하의 종류 | 가방 P/R | c_p AUROC |
|---|---|---|---|---|---|---|---|---|
| 최빈값 기준선 | 0.55 | – | 0.26 / – | 0.71 | – | 0.79 | – | – |
| CLIP zero-shot | 0.21 | 0.73 / 0.28 | 0.14 / 0.15 | 0.31 | 0.63 / 0.50 | 0.46 | – / 0.00 | 0.55 |
| **VLM + 일치율 c_p** | **0.73** | **0.87 / 0.84** | 0.28 / 0.33 | 0.63 | **0.81 / 0.77** | **0.85** | 0.73 / 0.53 | 0.63 |

- c_p 구간별 정답률: [0, 0.5) 0.21 (n=14), [0.5, 0.75) 0.28 (n=57), [0.75, 1] 0.53 (n=126). 단조 증가.
- 하의 색 오류의 대부분은 오답이 아니라 판단 보류(검은 바지 → unknown 14건)이다. 보류는 검색에서 후보를 제외하지 않는다.
- 상의 종류는 VLM도 기준선 수준(0.28 vs 0.26)으로, 사람 간 일치도가 낮은 항목과 일치한다. 종류를 필터에서 뺀 근거다.

## E3-real. 실제 CCTV 검색 (oracle 질의 그래프)

`scripts/evaluate_real_search.py --mode oracle --with-clip`. 갤러리 150 crop, 대상 106명, 질의 212개
(라벨에서 생성: clean 106 + witness 106; witness는 E3-sim과 같은 오류율). 동점은 기대 순위로 계산.

| 설정 (all, n=212) | R@1 | R@5 | R@10 | MRR | 정답 제외율 | 결과 0건 |
|---|---|---|---|---|---|---|
| 평평한 스키마 SQL | 0.02 | 0.06 | 0.06 | 0.04 | 0.83 | 0.60 |
| + 완화 검색 | 0.09 | 0.21 | 0.22 | 0.16 | 0.58 | 0.00 |
| CLIP 단독 | 0.09 | 0.20 | 0.33 | 0.16 | 0.00 | 0.00 |
| 제안 (속성) | 0.10 | 0.26 | 0.33 | 0.20 | 0.21 | 0.00 |
| 제안, 종류도 필터 (이전 설계) | 0.06 | 0.17 | 0.21 | 0.13 | 0.45 | 0.00 |
| 제안 − c_s | 0.09 | 0.25 | 0.33 | 0.19 | 0.25 | 0.00 |
| 제안 − c_p | 0.09 | 0.25 | 0.25 | 0.17 | 0.47 | 0.00 |
| **제안 + CLIP 동점 해소** | **0.14** | **0.33** | **0.39** | **0.23** | 0.21 | 0.00 |
| 제안 + CLIP 혼합 0.2 | 0.15 | 0.33 | 0.39 | 0.23 | 0.21 | 0.00 |

- clean 질의: 제안 + CLIP 동점 해소 R@5 0.37 (평평한 스키마 0.06, CLIP 단독 0.21).
- witness 질의: 제안(속성만) R@5 0.19로 완화 검색과 같고, − c_p(0.23)보다 낮다. CLIP 동점 해소를 더하면 0.29.
  c_p는 정답 제외율을 크게 낮추지만(0.44 → 0.24), 낮은 c_p가 정답 행의 점수까지 깎아 순위에서 손해를 보는 경우가 있다.
- 절대 수치가 낮은 이유: 갤러리의 다수가 검은 상의 + 검은 하의(겨울)라 속성만으로는 동점이 많다.

## E3-sim 재실행 (종류는 점수 전용)

`artifacts/uncertainty_simulation_v2.json`. correlated 시나리오 R@5: 평평한 스키마 0.33, 제안 0.72, − c_s 0.67, − c_k 0.73, − c_p 0.61.
정답 제외율: 제안 0.07, − c_s 0.18, − c_p 0.31. 종류 오류가 더는 제외를 일으키지 않아 c_k의 효과는 사라졌다.

## E4. 신뢰도 기반 되묻기 (2026-11-20 밤)

`scripts/evaluate_clarification.py --turns 2 [--gt-gallery]`. 갤러리 150 crop, 질의 212개(E3-real과 동일).
추가 라벨(무늬·신발 색·모자, 106장)과 VLM 추가 속성(`vlm-cues:qwen2.5vl:7b`, 150장, 평균 49 s/crop) 사용.
모의 목격자: 사람 라벨로 답하며 15%는 "모르겠어요", r_f 확률로 정답, 그 외 오답(오답은 더 자주 망설임).

### 추가 속성의 상한 (사람 라벨 기준, 106명)

| 정보 | 같은 조합 평균 | R@1 상한 | R@5 상한 |
|---|---|---|---|
| 상의 색 + 하의 색 | 17.9명 | 0.30 | 0.64 |
| + 신발 색 | 5.6명 | 0.47 | 0.81 |
| + 무늬 | 4.7명 | 0.55 | 0.85 |
| + 모자 + 가방 | 3.0명 | 0.65 | 0.92 |

### VLM 속성 갤러리 (실제 시스템)

| 방식 | 질문 수 | R@5 | R@10 | MRR | 확인 부담 평균 / 중앙값 |
|---|---|---|---|---|---|
| 되묻기 없음 | 0 | 0.26 | 0.33 | 0.20 | 21.2 / 13.5 |
| 무작위 | 2 | 0.27 | 0.39 | 0.21 | 18.0 / 9.5 |
| 정보 이득만 | 1 | 0.31 | 0.41 | 0.23 | 18.9 / 8.0 |
| 정보 이득만 | 2 | 0.29 | 0.40 | 0.20 | 17.8 / 7.5 |
| 신뢰도 반영 | 1 | 0.31 | 0.42 | 0.23 | 18.8 / 8.0 |
| 신뢰도 반영 | 2 | 0.30 | 0.40 | 0.22 | 17.9 / 8.0 |
| **신뢰도 반영 + 카메라 보정** | 1 | **0.32** | **0.42** | 0.23 | 18.3 / 8.0 |
| **신뢰도 반영 + 카메라 보정** | 2 | 0.31 | 0.41 | **0.23** | 18.1 / 8.0 |

- 질문 1회로 R@5 0.26 → 0.32, R@10 0.33 → 0.42, 확인 부담 중앙값 13.5장 → 8장(−41%).
- 두 번째 질문은 R@5를 조금 떨어뜨린다(오답의 영향). 1회 질문 또는 정지 규칙이 적절하다.
- 카메라 보정(2겹 교차 검증) 항목별 VLM 정확도: 상의 종류 0.25/0.33, 신발 색 0.85/0.67, 무늬 0.98/0.93, 가방 0.76/0.78.
  보정 방식은 상의 종류를 한 번도 묻지 않고(다른 방식은 20~30회) 무늬·신발 색을 묻는다.
- 정책 간 차이(0.31 vs 0.32)는 작아 유의성을 주장하기 어렵다. 무작위 대비 정보 이득 기반 선택의 이득(R@5 0.27 → 0.31~0.32)이 더 분명하다.

### 사람 라벨 갤러리 (추출이 완벽할 때의 상한 쪽)

| 방식 (질문 2회) | R@5 | MRR | 확인 부담 평균 |
|---|---|---|---|
| 되묻기 없음 | 0.73 | 0.54 | 4.60 |
| 무작위 | 0.75 | 0.57 | 3.97 |
| 정보 이득만 | 0.78 | 0.61 | 3.71 |
| 신뢰도 반영 (보정 포함, 동일) | 0.78 | 0.62 | 3.52 |

### 최종 시스템: CLIP 동점 해소 + 되묻기 (VLM 갤러리, 212 질의)

| 방식 | 질문 수 | R@5 | R@10 | MRR | 확인 부담 평균 / 중앙값 |
|---|---|---|---|---|---|
| 되묻기 없음 (CLIP 동점 해소만) | 0 | 0.33 | 0.39 | 0.23 | 20.4 / 12.0 |
| 무작위 | 1 | 0.30 | 0.38 | 0.23 | 18.4 / 9.0 |
| 무작위 | 2 | 0.27 | 0.38 | 0.22 | 17.6 / 9.0 |
| 정보 이득만 | 1 | 0.32 | 0.42 | 0.24 | 18.4 / 8.0 |
| 신뢰도 반영 | 1 | 0.32 | 0.42 | 0.24 | 18.4 / 8.0 |
| **신뢰도 반영 + 카메라 보정** | 1 | **0.33** | **0.43** | **0.24** | **17.7 / 7.5** |
| 신뢰도 반영 + 카메라 보정 | 2 | 0.32 | 0.43 | 0.25 | 17.5 / 8.0 |

- CLIP이 이미 동점을 풀어 R@5는 0.33으로 유지되고, 질문의 효과는 R@10(0.39 → 0.43)과 확인 부담(중앙값 12 → 7.5장, −38%)에 나타난다.
- 무작위 질문은 오히려 R@5를 0.33 → 0.27로 떨어뜨린다. 질문 선택이 필요한 이유.
- 보정 방식은 상의 종류를 묻지 않고 신발 색(241)·무늬(127) 위주로 묻는다.

### 유의성 검정 (2026-11-20, 212 질의, 짝지은 검정)

R@k: McNemar 정확 검정(+얻은/−잃은 질의). MRR·확인 부담: 부트스트랩 1만 회. 확인 부담은 놓친 질의를 150(갤러리 전체)으로 계산.

**주의: 위 표의 "확인 부담 중앙값 −38~41%"는 찾은 질의만 센 값이라 철회한다.**
기존 방식(답변 c_s = 0.9 → 하드 필터)은 오답 하나로 정답이 결과에서 빠졌다(질문 1회 7~11건, 2회 8~17건).

**사후 수정: 답변 간선 가중치 = c_s × r_f** (`--reliability-weighted-answers`). 검정 결과를 본 뒤 정한 규칙이므로 사후 분석으로 명시한다.
기억 신뢰도가 낮은 항목(신발·무늬·모자 0.8)의 답은 0.72가 되어 점수로만 반영된다. 이 수정으로 정답 탈락이 모든 방식에서 0건이 되었다.

| 설정 | 방식 (질문 1회) | R@5 | p | R@10 | p | MRR p | 확인 부담 Δ (p) |
|---|---|---|---|---|---|---|---|
| CLIP 없음, 기존 답변 | 신뢰도+보정 | +19/−7 | 0.029 | +27/−8 | 0.002 | 0.044 | +2.0 (0.30) |
| CLIP 없음, 가중 답변 | 무작위 | +5/−3 | 0.73 | +11/−5 | 0.21 | 0.001 | +0.7 (0.15) |
| CLIP 없음, 가중 답변 | 정보 이득만 | +14/−3 | 0.013 | +20/−5 | 0.004 | 0.001 | −0.9 (0.08) |
| CLIP 없음, 가중 답변 | **신뢰도+보정** | **+15/−3** | **0.007** | **+21/−5** | **0.003** | **<0.001** | **−1.2 (0.04)** |
| CLIP 동점 해소, 기존 답변 | 신뢰도+보정 | +12/−13 | 1.00 | +19/−10 | 0.14 | 0.35 | +2.2 (0.25) |
| CLIP 동점 해소, 가중 답변 | 신뢰도+보정 | +9/−9 | 1.00 | +14/−7 | 0.19 | 0.06 | −1.0 (0.10) |

가중 답변 수치(R@5 / R@10): CLIP 없음 0.26/0.33 → 0.32/0.41(보정 1회), 0.32/0.40(보정 2회).
CLIP 동점 해소 0.33/0.39 → 0.33/0.42(보정 1회).

- 속성 점수만 쓰는 시스템에서는 질문 1회가 R@5·R@10·MRR·확인 부담 모두 유의하게 개선한다(가중 답변).
- 가중 답변에서는 두 번째 질문이 더 이상 해치지 않는다(보정 2회 R@5 +18/−5, p = 0.011).
- CLIP 동점 해소 위에서는 유의한 개선이 없다. CLIP과 질문이 같은 동점 후보를 나누기 때문으로 보인다.
- 정보 이득만 vs 신뢰도 반영의 차이는 가중 답변에서 작다. 둘 다 무작위보다는 분명히 낫다.

---

# 방향 B (2026-11-21): 전부 점수 실행 + 신뢰도 기반 되묻기 (개발 세트)

## 멘토 요청 비교표 (`scripts/ablation_routing.py --unknown-as-prior`, 212 질의)

| 설정 | R@5 [95% CI] | R@10 | MRR | 정답 제외율 |
|---|---|---|---|---|
| 전부 SQL 필터 | 0.06 [0.03, 0.09] | 0.06 | 0.04 | 0.83 |
| 전부 필터 + 완화 | 0.22 [0.16, 0.27] | 0.22 | 0.15 | 0.58 |
| 전부 점수 (확신도 없음) | 0.32 [0.25, 0.38] | 0.38 | 0.22 | 0.00 |
| 전부 점수 + c_s | 0.31 | 0.39 | 0.22 | 0.00 |
| 전부 점수 + c_p | 0.30 | 0.37 | 0.22 | 0.00 |
| 전부 점수 + c_s + c_p | 0.30 | 0.37 | 0.22 | 0.00 |
| 확신도 분기, c_s만 | 0.25 | 0.25 | 0.17 | 0.47 |
| 확신도 분기, 전체 (기존 제안) | 0.29 [0.23, 0.35] | 0.37 | 0.22 | 0.14 |

- 확신도 가중·분기는 실제 데이터에서 이득이 없다(시뮬레이션과 다름). 정보가 아니라 신뢰 재분배일 뿐이고,
  c_p 변별력이 약하며(AUROC 0.63) 갤러리가 동질적이기 때문.
- 정정: 위 "속성 추출" 절의 "보류는 후보를 제외하지 않는다"는 틀렸다. 색이 비어도 신뢰도 ≥ 0.7인 행이 있으면 제외되었다
  (`unknown_as_prior`로 수정, 제외 28 → 16건).

## 전부 점수 실행 위의 되묻기 (`--all-score`, 212 질의, 정답 제외 0이라 확인 부담은 전 질의 기준)

| 실행 | 방식 | 질문 | R@5 | R@10 | MRR | 확인 부담 평균 / 중앙값 |
|---|---|---|---|---|---|---|
| 속성만 | 없음 | 0 | 0.30 | 0.37 | 0.22 | 31.0 / 15.5 |
| 속성만 | 무작위 | 1 | 0.31 | 0.41 | 0.24 | 30.2 / 16.5 |
| 속성만 | 신뢰도+보정 | 1 | 0.34 | **0.49** (p<0.001) | 0.26 (p=0.014) | **27.0** (p=0.018) / 12.8 |
| 속성만 | 신뢰도+보정 | 2 | **0.37** (p=0.020) | 0.47 (p=0.001) | 0.26 | 26.8 / 13.0 |
| + CLIP 동점 해소 | 없음 | 0 | 0.33 | 0.44 | 0.26 | 30.5 / 16.5 |
| + CLIP 동점 해소 | 무작위 | 1 | 0.33 | 0.42 | 0.26 | 29.7 / 17.0 |
| + CLIP 동점 해소 | 신뢰도+보정 | 1 | 0.35 | **0.51** (p=0.011) | 0.27 | **26.6** (p=0.023) / 10.0 |
| + CLIP 동점 해소 | 신뢰도+보정 | 2 | 0.36 | 0.50 (p=0.041) | 0.29 | 26.4 / 10.5 |

- 하드 필터가 없으니 오답 답변이 정답을 지우지 않는다. CLIP 동점 해소 위에서도 질문 1회가 R@10과 확인 부담을 유의하게 개선한다.
- 무작위 질문은 어떤 지표도 유의하지 않다. 정보 이득 기반 선택(정보 이득만 / 신뢰도 반영) 사이 차이는 작다.
- 보정 방식은 상의 종류(VLM 정확도 0.25~0.33)와 모자·가방을 묻지 않고 신발 색·무늬 위주로 묻는다.

## E2-human. 사람이 작성한 질의·정답 조건 (2026-11-21, 멘토 요청)

`scripts/evaluate_graph_parser.py --queries eval/human_graph_queries.json --split human --with-legacy`.
평가 세트 사진 40장을 보고 사람이 목격자처럼 쓴 질의 40개(단정·추측·부정망각·복합 각 10), 조건 95개.
정답 조건은 문장 기준으로, 시스템 출력을 보기 전에 작성. 작성자는 속성 라벨러와 동일인.

| 방법 | 항목 F1 | 종류 | 색 일치 | 극성 | 확신 구간 | 추측 재현율 | 항목 완전 일치 | 질의 완전 일치 |
|---|---|---|---|---|---|---|---|---|
| 현행 파서 (자유 문자열) | 0.23 | 0.14 | 0.62 | 0.90 | 0.47 | 0.00 | 0.05 | 0.00 |
| 같은 LLM + 평평한 스키마 | 0.87 | 0.88 | 1.00 | (표현 불가) | 0.66 | 0.00 | 0.61 | 0.23 |
| 제약 그래프 (LLM 단독) | **0.98** | 0.89 | 0.99 | **0.95** | 0.89 | 0.68 | **0.74** | **0.48** |
| 제약 그래프 (LLM + 규칙 교차) | **0.98** | 0.89 | 0.99 | 0.92 | 0.89 | **0.80** | 0.72 | 0.43 |

유형별 질의 완전 일치(LLM 단독 / 교차): 단정 0.8 / 0.8, 추측 0.6 / 0.6, 부정·망각 0.5 / 0.2, 복합 0.0 / 0.1.

- 제약 그래프가 평평한 스키마보다 항목 F1(0.87 → 0.98)과 질의 완전 일치(0.23 → 0.48)에서 크게 앞선다. 현행 파서는 0.23.
- 규칙 교차는 추측 검출을 높이지만(0.68 → 0.80) 부정 질의에서 손해다. 원인은 실제 문장의 오타·변이형
  ("안 맸어요", "안 멧어요", "매진 않았고")을 부정 규칙이 못 잡아 LLM과 충돌 → 확실성이 0.6으로 깎임(3건),
  "자켓 말고는 기억 안 나요"에서 망각 신호의 범위를 잘못 잡음(1건). 손으로 쓴 E2 질의에서는 드러나지 않았던 약점.
- 공통 오류: 문장에 없는 종류를 정답이 요구(h1·h2), "코드(코트)"·"바람막이" 같은 오타·별칭 종류, "색은 기억 안 나요"
  (항목은 있고 속성만 모름)를 항목 전체의 망각으로 해석(3건, 검색 결과에는 영향이 거의 없음).
- 겹쳐 입음 관계: 정답 4건 중 정방향 검출 3건(h13·h32·h40), 역방향 1건(h38), 오탐 3개 질의(h14·h18·h25).
- 지연 시간(CPU) 평균 16.1 s, LLM 호출 평균 1.43회.

---

# 최종 평가 세트 (2026-11-21, 1회 실행, `scripts/evaluate_test_set.py`, 설계 고정 커밋 4cacdf3)

갤러리 250 crop(개발 150 + 평가 100), 정답 인물 82명(평가 세트, 개발 세트와 영상 비중복).
생성 질의 164개(clean 82 + witness 82), 사람이 쓴 질의 40개(제약 그래프 파서 출력 사용).
확인 부담: 걸러진 정답은 250장으로 계산.

| 설정 | 생성 R@5 [95% CI] | 생성 R@10 | 확인 부담 평균 / 중앙값 | 정답 제외율 | 사람 질의 R@5 | 사람 R@10 | 사람 제외율 |
|---|---|---|---|---|---|---|---|
| 전부 SQL 필터 | 0.07 [0.04, 0.12] | 0.07 | 214.7 / 250 | 0.85 | 0.08 | 0.08 | 0.70 |
| 전부 필터 + 완화 | 0.20 [0.13, 0.26] | 0.22 | 152.9 / 250 | 0.57 | 0.15 | 0.23 | 0.53 |
| CLIP 단독 | 0.23 [0.17, 0.30] | 0.33 | 58.0 / 37 | 0.00 | 0.23 | 0.33 | 0.00 |
| 확신도 분기 c_s + c_p (이전 설계) | 0.21 [0.15, 0.27] | 0.27 | 79.1 / 44.5 | 0.15 | 0.25 | 0.33 | 0.13 |
| 전부 점수, 확신도 없음 | 0.27 [0.21, 0.35] | 0.35 | 58.8 / 31.5 | 0.00 | 0.23 | 0.35 | 0.00 |
| 전부 점수 + c_s | 0.27 | 0.34 | 60.2 / 31.5 | 0.00 | 0.23 | 0.35 | 0.00 |
| 전부 점수 + c_p | 0.28 | 0.35 | 58.8 / 27.3 | 0.00 | 0.28 | 0.38 | 0.00 |
| 전부 점수 + c_s + c_p | 0.27 [0.21, 0.34] | 0.34 | 60.7 / 27.3 | 0.00 | 0.28 | 0.35 | 0.00 |
| **+ CLIP 동점 해소 (최종, 질문 없음)** | **0.31 [0.24, 0.38]** | **0.38** | 59.2 / 31.5 | 0.00 | **0.28** | **0.40** | 0.00 |
| + 질문 1회 무작위 | 0.34 | 0.38 | 56.8 / 27 | 0.00 | 0.28 | 0.43 | 0.00 |
| + 질문 1회 정보 이득만 | 0.33 | 0.39 | 60.8 / 30 | 0.00 | 0.28 | 0.38 | 0.00 |
| + 질문 1회 신뢰도 반영 | 0.33 | 0.39 | 60.8 / 30 | 0.00 | 0.25 | 0.40 | 0.00 |
| + 질문 1회 신뢰도 + 카메라 보정 | 0.33 [0.26, 0.40] | 0.39 | 60.8 / 30 | 0.00 | 0.23 | 0.38 | 0.00 |

R@1: 전부 SQL 0.00, 전부 점수 + c_s + c_p 0.07, 최종 0.13(CLIP 동점 해소).

짝지은 검정(최종 질문 없음 대비, 생성 질의): 보정 정책 1회 R@5 +9/−6 (p = 0.61), R@10 +7/−5 (p = 0.77),
확인 부담 +1.6장 (95% CI [−3.8, +7.0]). 무작위 1회 R@5 +8/−3 (p = 0.23). 어떤 정책·질문 수도 유의하지 않다.

**재현된 것 (개발 → 평가)**
- 고정 스키마 SQL은 정답 대부분을 탈락시킨다(생성 0.85, 사람 질의 0.70). 점수 실행 + CLIP 동점 해소로 R@5 0.07 → 0.31(사람 질의 0.08 → 0.28), 제외 0.
- 확신도 가중은 이득이 없고(0.27 / 0.27 / 0.28 / 0.27), 확신도 분기는 전부 점수보다 낮다(0.21 vs 0.27).
- 신뢰도 반영 정책은 상의 종류를 거의 묻지 않고(보정 시 0회) 신발 색·무늬를 묻는다.

**재현되지 않은 것**
- 되묻기의 이득(개발 세트 R@10 0.44 → 0.51, p = 0.011)이 평가 세트에서 사라졌다.
  가장 많이 묻는 신발 색이 평가 세트에서 덜 유용했다. 신발이 보이는 정답 인물 비율은 개발 0.77 → 평가 0.66이고,
  라벨과 VLM 추출이 모두 있는 비율은 0.69 → 0.54이다(VLM 신발 색 정확도 0.75 / 0.73).
  또한 개발 세트에서 여러 차례 설계를 고치며 본 결과라 낙관적으로 추정되었을 수 있다.

### 평가 세트 짝지은 검정 (최종 = 전부 점수 + c_s + c_p + CLIP 동점 해소, 질문 없음)

| 비교 | 생성 질의 R@5 | 생성 R@10 | 사람 질의 R@5 | 사람 R@10 |
|---|---|---|---|---|
| 최종 vs CLIP 단독 | +22/−9 (p=0.029) | +19/−11 (p=0.20) | +9/−7 (p=0.80) | +9/−6 (p=0.61) |
| 최종 vs 전부 필터 + 완화 | +21/−2 (p<0.001) | +27/−1 (p<0.001) | +5/−0 (p=0.06) | +7/−0 (p=0.016) |
| 최종 vs 확신도 분기 | +19/−3 (p=0.001) | +21/−4 (p=0.001) | +3/−2 (p=1.0) | +4/−1 (p=0.38) |
| 최종 vs 속성만(CLIP 없음) | +8/−1 (p=0.039) | +7/−0 (p=0.016) | +1/−1 | +2/−0 |
| 전부 점수 + c_s + c_p vs 확신도 없음 | +3/−4 (p=1.0) | +0/−2 (p=0.5) | +2/−0 (p=0.5) | +1/−1 |

생성 + 사람 질의 합산(204개): 최종 vs CLIP 단독 R@5 +31/−16 (p=0.040).

---

# 개선 시도 2차 (2026-11-21, 새 개발 세트 = 기존 개발 + 기존 평가, 정답 188명, 갤러리 250)

## c_p 항목별 보정 (`scripts/evaluate_search.py`, 2겹 교차 적합)

보정 표(구간 [0, .5) / [.5, .75) / [.75, 1]의 실제 정확도, fold 0):
상의 색 0.86 / 0.56 / 0.94, 상의 종류 0.13 / 0.36 / 0.26, 하의 색 0.81 / 0.64 / 0.89,
하의 종류 0.67 / 0.73 / 0.85, 무늬 0.93 / 0.81 / 0.94, 신발 색 0.84 / 0.67 / 0.91.

| 설정 (376 질의) | R@5 [95% CI] | R@10 | 확인 부담 평균 / 중앙값 |
|---|---|---|---|
| 전부 점수, 확신도 없음 | 0.26 [0.22, 0.30] | 0.35 | 53.2 / 30.5 |
| 전부 점수 + c_s + c_p (원래 c_p) | 0.26 [0.21, 0.30] | 0.34 | 55.2 / 24.5 |
| 전부 점수 + c_s + c_p (보정) | 0.26 [0.22, 0.31] | 0.33 | 54.5 / 24.0 |
| 전부 점수 + c_p (보정) | 0.27 [0.22, 0.31] | 0.34 | 53.8 / 24.0 |

- 보정해도 차이가 없다(R@5 +10/−6, p = 0.45).
- 원인: 일치율 c_p가 색 정확도와 단조 관계가 아니다(상의 색 0.86 / 0.56 / 0.94). c_p가 낮은 구간도 대부분 맞으므로
  보정하면 거의 상수가 되고, 상수 가중은 순위를 바꾸지 않는다. 종류는 어느 구간에서도 정확도가 낮다.
- 결론: c_p 보정은 새 평가 세트에 "개선"으로 가져가지 않고 분석 행으로만 둔다.

## Apparent gender / age-group cues (development, 2026-11-23)

`scripts/evaluate_person_cues.py --sets dev test --oracle-person --clip`; gallery 250, 376 synthetic
queries (seed 13), 361 of them get a person phrase ("40대쯤 남자였고, ...", own RNG, witness noise).
Same clothing text with and without the phrase, so differences are paired.
(A first run had a label-merge bug that dropped dev clothing labels; discarded.)

VLM (qwen2.5vl:7b, 3-sample agreement) vs human labels on 188 crops:
gender accuracy 0.76 (labeled male read as female 34 times); age group exact 0.36, within one group 0.96
(mostly people labeled middle_aged read as young_adult, 79 of 182; corrected 2026-11-23, the first note had the direction reversed). Gender accuracy by c_p: 0.83 at agreement 1.0 vs 0.59 below;
age shows no such relation (0.29 vs 0.37).

| setting | clothing only R@5 | + person cue, VLM rows | + person cue, human labels (ceiling) |
|---|---|---|---|
| CLIP only | 0.176 | 0.202 (p = 0.08) | - |
| all-score, no confidence | 0.261 | 0.269 (p = 0.79) | 0.447 (p < 0.001) |
| all-score + c_s + c_p | 0.258 | 0.282 (p = 0.22) | 0.457 (p < 0.001) |
| final (+ CLIP tiebreak) | 0.290 | 0.306 (p = 0.48) | 0.476 (p < 0.001) |

Reading: the cue is very informative when read correctly (+0.19 R@5, median inspection 28 -> 7), but with the
current VLM reading it gives only +0.01 to +0.03 (not significant).  The bottleneck is perception, especially age.
The ceiling is optimistic: queries were generated from the same labels.

### Confusion-calibrated person scoring (development, cross-fitted)

Instead of c_p, score a person field by the posterior over true values given the VLM reading,
m = sum_v P(true = v | read, agreement bin) * sim(query, v), estimated from the dev labels
(Laplace, 2-fold cross-fit by crop; `ConfusionCalibration`, `--calibrate-on`).

| setting (+ person cue, VLM rows) | c_p mixing | confusion posterior | paired |
|---|---|---|---|
| all-score + c_s + c_p | 0.282 | 0.287 | 18 gained / 16 lost, p = 0.86 |
| final (+ CLIP tiebreak) | 0.306 | 0.301 | 15 / 17, p = 0.86 |

No gain.  The table shows why: a "young_adult" reading means P(young_adult) = 0.35, P(middle_aged) = 0.50;
the age reading carries almost no information, and calibration cannot add information.  Gender readings are
informative (male read unanimously: P(male) = 0.81; female: P(female) = 0.85), and already used through c_p.
Decision: the frozen design does not use the confusion table (simpler, same result).

## Image-text model and how it is combined (development, 2026-11-23)

`scripts/compare_clip_models.py`; gallery 250, 376 queries with the person phrase, VLM person rows.
R@5 (median inspection):

| model | CLIP only | final, CLIP as tiebreak | final, blend a=0.2 | final, blend a=0.5 |
|---|---|---|---|---|
| ViT-B/32 laion2b (current) | 0.202 (34.5) | 0.306 (24.5) | 0.311 (21) | 0.290 (24) |
| Marqo FashionSigLIP | **0.346** (13) | 0.309 (23.5) | 0.340 (15) | **0.391** (9) |
| ViT-B/16 DataComp | 0.189 | 0.301 | - | - |
| ViT-L/14 DataComp | 0.213 | 0.303 | - | - |

* A fashion-trained model, not a bigger general one, is what helps (B/16 and L/14 are no better than B/32).
* FashionSigLIP alone beats the current final system.  As a tiebreak it is wasted (only orders exact ties).
* Blending attribute and FashionSigLIP scores (a = 0.5) beats both: vs FashionSigLIP alone 43 gained / 26 lost,
  p = 0.053; vs current final 53 / 15, p < 0.001.  The structured attributes still add to a strong image-text model.
* a was chosen from {0.2, 0.5} on this set; it is frozen for the test run.

### Pedestrian-specific model: IRRA (CVPR 2023, CUHK-PEDES weights)

IRRA's released CUHK-PEDES checkpoint, backbone only, loaded into open_clip ViT-B-16 at 384x128
(`person_searcher.vision.irra`; no IRRA code executed, weights read with weights_only).

| model | CLIP only | final, tiebreak | blend a=0.2 | blend a=0.5 |
|---|---|---|---|---|
| ViT-B/32 (current) | 0.202 | 0.306 | 0.311 | 0.290 |
| FashionSigLIP | 0.346 | 0.309 | 0.340 | 0.391 |
| **IRRA** | **0.391** (R@1 0.197) | 0.306 | 0.362 | **0.460** (R@1 0.202, median inspection 7) |

* IRRA alone is the strongest baseline so far (vs FashionSigLIP alone 0.391 vs 0.346).
* Attributes still add on top of it: IRRA + attribute blend a=0.5 vs IRRA alone, 54 gained / 28 lost, p = 0.005.
* a = 0.5 was best for both strong models; frozen.

## Second held-out test (test2, Validation split) - run once, 2026-11-23

Frozen design and script committed before the run (075e1bd, `scripts/evaluate_test2.py`).
Gallery 350 (dev + old test + test2), 87 test2 targets; 174 synthetic queries; 40 human queries written
on test2 crops before any system output.  R@5 [95% CI], median inspection; paired tests are NEW vs row.

| setting | synthetic R@5 | insp. | human R@5 | insp. |
|---|---|---|---|---|
| flat SQL (all-filter) | 0.034 | 350 | 0.050 | 350 |
| ViT-B/32 only | 0.080 | 83.5 | 0.100 | 117 |
| FashionSigLIP only | 0.207 | 51 | 0.175 | 33 |
| IRRA only | 0.195 | 19 | 0.275 | 32 |
| PREVIOUS frozen system (attributes + ViT-B/32 tiebreak) | 0.126 | 79.5 | 0.125 | 85.5 |
| **NEW** (attributes + person cues + IRRA blend 0.5) | **0.276** [0.213, 0.345] | 24 | 0.225 [0.10, 0.375] | 33 |
| NEW without person cues | 0.161 | 40.5 | 0.125 | 48.5 |
| NEW with IRRA as tiebreak | 0.155 | 75.5 | 0.200 | 75.5 |
| NEW attributes only | 0.149 | 76.5 | 0.175 | 75.5 |

Paired (synthetic): NEW vs PREVIOUS 33/7, p < 0.001; vs IRRA only 25/11, p = 0.029 (mean inspection +5.6,
p = 0.07); vs FashionSigLIP only 22/10, p = 0.050; vs without person cues 30/10, p = 0.002; vs tiebreak 24/3,
p < 0.001; vs attributes only 26/4, p < 0.001; vs flat SQL 45/3, p < 0.001.
Paired (human, n = 40): vs flat SQL 7/0, p = 0.016; vs PREVIOUS 4/0, p = 0.125 (inspection p = 0.047);
vs IRRA only 2/4, p = 0.69; other differences not significant.

Person readings on test2 (qwen2.5vl:7b vs labels): gender 0.65, age group exact 0.37 (within one 0.88).
The person-cue gain therefore probably comes largely through the IRRA text ("a middle-aged man wearing ..."),
which the ablation removes together with the attribute nodes; not separated in the frozen run.

### Parser on the 40 test2 human queries (`parser_test2_human_*.json`)

| view | item F1 | clothing items exact | person items exact | query exact (clothing only) | query exact (all) |
|---|---|---|---|---|---|
| fixed-schema LLM parser (legacy) | 0.21 | - | - | 0.00 | 0.00 |
| flat (graph without polarity/band) | 0.84 | 0.65 | 0.54 | 0.25 | 0.225 |
| graph, LLM only | 0.96 | 0.85 | 0.51 | 0.60 | 0.25 |
| graph, asymmetric fusion (frozen) | 0.96 | 0.83 | 0.50 | 0.55 | 0.225 |
| graph, symmetric fusion (previous) | 0.96 | 0.82 | 0.50 | 0.525 | 0.225 |

* The graph reproduces (clothing query exact 0.25 -> 0.55-0.60).
* Asymmetric fusion is not confirmed: slightly above symmetric, still below the LLM alone.
* Person conditions are the main new error: 17 of 23 person errors are the band (the LLM marks plain
  "40대 남자였고" as probable, copying the hedged few-shot example) and 4 are negations
  ("여자 아니예요" read as gender = female positive, or rewritten as male).  Observed on test; not fixed.

## Post-hoc analyses of the test2 run (2026-11-26, after mentor review; `scripts/posthoc_test2.py`)

Frozen design and reported numbers unchanged; everything below is post hoc.

**Person-level reanalysis.** The 174 synthetic queries are 2 per person (87 persons), not independent.
Cluster bootstrap over persons (10000) and exact sign test over persons whose mean R@5 hit differs:

| synthetic, NEW vs | R@5 diff [95% CI] | persons better/worse | sign p | cluster-bootstrap p |
|---|---|---|---|---|
| IRRA only | +0.08 [0.00, 0.16] | 18 / 8 | 0.076 | 0.063 |
| attributes only | +0.13 [0.06, 0.20] | 18 / 3 | 0.002 | < 0.001 |
| without person cues | +0.11 [0.03, 0.20] | 21 / 8 | 0.024 | 0.010 |
| flat SQL | +0.24 [0.16, 0.33] | 27 / 1 | < 0.001 | < 0.001 |
| FashionSigLIP only | +0.07 [-0.01, 0.15] | 14 / 7 | 0.19 | 0.078 |

NEW R@5 person-level CI: 0.28 [0.20, 0.36].  The gain over IRRA alone is **not significant** at the
person level (query-level McNemar p = 0.029 ignored the pairing).  Human queries: 40 distinct persons, so
query level = person level.

**c_s / c_p ablation on test2.** R@5 (mean inspection): full 0.276 (54.4); without c_s 0.276 (53.5);
without c_p 0.287 (58.1); without both 0.287 (57.1).  Human: 0.225 / 0.225 / 0.200 / 0.200.  No effect,
as on the first test set.

**Misreading check.** Synthetic queries where IRRA only is in the top 5 and NEW is not: 10 of 11 have a
queried attribute of the target misread by the VLM (gender 9, age 5, colours 3); where NEW only is in the
top 5: 11 of 25 (44%); the rest: 83 of 138 (60%).

**Corrections found while answering the review.**
* Dev black lower-body share: 68/106 = 64% counts 10 people without a lower-body colour label; among the
  96 labelled it is 71% (= the majority baseline). Same data, different denominators.
* The 17.9 is the mean, over the 106 dev people, of the number of dev people (self included) sharing
  the labelled (upper colour, lower colour); the R@5 ceiling is mean(min(1, 5 / group size)).
* Person-condition parse errors (fused, 46 matched of 54 gold): 17 band, 4 negation lost (read positive),
  2 negated gender rewritten as the other value ("남자 아닙니다" -> female positive, "여자는 아니고" ->
  male negative); 8 gold conditions not produced (5 "모르겠어요", 3 extra disjunct/negated age groups).
