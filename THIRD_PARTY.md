# 외부 구성요소

이 저장소의 소스 코드는 팀이 작성했습니다. 아래 구성요소는 저장소에 포함하지 않고, 사용자가 각자 설치하거나 받아서 씁니다.
라이선스는 각 배포처의 원문을 따릅니다. 아래 표는 확인용 요약입니다.

| 구성요소 | 용도 | 라이선스 / 조건 |
|---|---|---|
| Qwen2.5-7B (Ollama `qwen2.5:7b`) | 질의 해석 | Apache-2.0 |
| Qwen2.5-VL-7B (Ollama `qwen2.5vl:7b`) | 속성 추출 | Apache-2.0 |
| Ollama, `ollama` Python 클라이언트 | 로컬 LLM 실행 | MIT |
| IRRA 가중치 (CUHK-PEDES) | 텍스트·이미지 임베딩 | 코드 MIT. 학습 데이터 CUHK-PEDES는 연구 목적 이용 조건 |
| OpenCLIP (`open-clip-torch`) | IRRA 가중치를 불러오는 모델 구조 | MIT |
| PyTorch, torchvision | 추론 | BSD-3-Clause |
| Ultralytics YOLO11n (`ultralytics`, `yolo11n.pt`) | 인물 탐지, 이미지 질의의 인물 자르기 | AGPL-3.0 |
| Pydantic, Pillow | 데이터 모델, 이미지 처리 | MIT, MIT-CMU |
| AI Hub "지하철 역사 내 CCTV 이상행동 영상" | 개발·평가 데이터 | AI Hub 이용 약관 (재배포 금지) |

- 데이터(`data/`)와 crop·DB·가중치(`artifacts/`, `*.pt`)는 git과 SW 등록 소스에 포함하지 않습니다.
- AGPL-3.0 구성요소와 연구용 가중치를 쓰므로, 이 모듈은 비상업용 연구 목적으로만 사용합니다.
