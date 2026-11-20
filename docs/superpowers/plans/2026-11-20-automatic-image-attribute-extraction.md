# Automatic Image Attribute Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an optional local Ollama vision workflow that extracts searchable clothing/accessory attributes and confidence-aware demographic estimates from stored person crops.

**Architecture:** Add typed extraction and demographic models, additive SQLite persistence, an injected Ollama vision client, a batch service/CLI, and demographic filters in the existing attribute query path. Keep model loading optional and reuse the repository's canonical taxonomy and detection records.

**Tech Stack:** Python 3.10+, Pydantic 2, SQLite, Pillow, optional Ollama Python client, pytest.

**Spec:** `docs/superpowers/specs/2026-11-20-automatic-image-attribute-extraction-design.md`

## Global Constraints

- Do not change existing detection IDs, crop metadata, or `person_attribute` schema compatibility.
- Do not download Ollama models or initialize/overwrite a database during extraction.
- Use age groups `child`, `teen`, `adult`, `older_adult`; use apparent presentation `feminine`, `masculine`, `androgynous`; uncertain values remain null.
- Include source/model and 0..1 confidence in stored outputs.
- Keep Ollama imports optional and lazy so base package import/search works without Ollama installed.
- Repeated extraction from the same model skips by default; `--force` replaces only records from that model/source.

## Review Focus

- Existing databases created before this change: initialization must add the demographic table without disturbing detections or manual attributes.
- Bad/empty crop images: report a detection-scoped failure and continue processing the remaining batch.
- Malformed or unsupported VLM JSON: reject it without persisting partial attributes for that detection.
- Model/source changes: cached/previous outputs from one model must not suppress or overwrite another model's outputs.
- No Ollama package/service: base imports and CLI help must still work, while extraction gives a clear setup error.

---

### Task 1: Typed extraction and demographic persistence

**Files:**
- Modify: `src/person_searcher/domain/models.py`
- Modify: `src/person_searcher/domain/taxonomy.py`
- Modify: `src/person_searcher/domain/attribute_mapping.py`
- Modify: `src/person_searcher/storage/sqlite.py`
- Test: `tests/test_attribute_extraction.py`

**Interfaces:**
- Produces `ExtractedItem`, `VisualAttributeExtraction`, and `PersonDemographicAttribute` Pydantic models.
- Produces `extraction_to_attributes(detection_id, extraction, source)` and `extraction_to_demographic(detection_id, extraction, source)`.
- Produces `SQLiteStore.has_extraction(detection_id, source)` and `save_extraction(detection_id, source, visual_attributes, demographic)` with atomic source-scoped replacement and a completion marker.

- [x] Write tests proving schema initialization preserves old detection/manual attribute records and creates demographic/run tables; prove source-scoped save, skip marker, and replacement preserve other-source rows.
- [x] Run those tests; expected failure: demographic table/model/store methods are missing.
- [x] Implement typed prediction models, confidence-aware attribute mappings, canonical aliases, additive tables, atomic source-scoped save/replace/skip helpers.
- [x] Run focused storage/model tests; expected: all pass and existing rows remain intact.
- [x] Commit Task 1 with message `feat: add visual attribute storage models`.

### Task 2: Ollama vision extractor

**Files:**
- Create: `src/person_searcher/vision/attributes.py`
- Modify: `src/person_searcher/vision/__init__.py`
- Test: `tests/test_attribute_extraction.py`

**Interfaces:**
- `OllamaVisionAttributeExtractor(model: str, client: object | None = None)`.
- `extract(image_path: Path) -> VisualAttributeExtraction`.
- Injected client exposes `chat(model=..., messages=..., format=..., options=...)`.

- [x] Add tests for image attachment, JSON schema request, parsed/normalized clothing and accessory fields, demographic labels, and unknown/invalid output.
- [x] Run focused tests; expected failure: extractor module is absent.
- [x] Implement lazy optional Ollama client construction and structured Pydantic response validation.
- [x] Run focused tests; expected: pass without contacting a live model.
- [x] Commit Task 2 with message `feat: add local vision attribute extractor`.

### Task 3: Batch extraction service and CLI

**Files:**
- Create: `src/person_searcher/attribute_extraction.py`
- Create: `src/person_searcher/attribute_cli.py`
- Modify: `pyproject.toml`
- Test: `tests/test_attribute_extraction.py`

**Interfaces:**
- `AttributeExtractionService(database_path, extractor).run(*, model, split=None, event_class=None, video_id=None, limit=None, force=False) -> dict[str, object]`.
- CLI entry point: `person-attribute-extract = person_searcher.attribute_cli:main`.

- [x] Test filtered iteration across stored person/child categories, idempotent skip, force replacement, and continuation after a bad image/model response.
- [x] Run service/CLI tests; expected failure: service and command are absent.
- [x] Implement batch processing with per-detection atomic persistence and JSON/human-readable summaries.
- [x] Test CLI help/error handling and verify missing Ollama is a clear optional-dependency error.
- [ ] Commit Task 3 with message `feat: add batch image attribute extraction CLI`.
- [ ] Commit Task 3 with message `feat: add batch image attribute extraction CLI`.

### Task 4: Attribute search and user documentation

**Files:**
- Modify: `src/person_searcher/domain/models.py`
- Modify: `src/person_searcher/domain/taxonomy.py`
- Modify: `src/person_searcher/storage/detection_repository.py`
- Modify: `src/person_searcher/query/ollama_parser.py`
- Modify: `README.md`
- Modify: `docs/image-search.md`
- Test: `tests/test_query_builder.py`, `tests/test_attribute_extraction.py`

**Interfaces:**
- `PersonSearchCondition` gains canonical `gender`/`age_group` values.
- `DetectionRepository.search_attributes(...)` applies demographic filters alongside existing clothing/accessory filters.

- [ ] Add tests for demographic-only search and combined clothing+demographic filters.
- [ ] Run those tests; expected failure: current repository rejects gender search and has no age group.
- [ ] Implement prompt/schema and SQL changes while retaining old clothing/accessory semantics.
- [ ] Document Ollama vision model setup, sample command, unknown/confidence behavior, age/presentation limitations, and search examples.
- [ ] Run the complete test suite and `git diff --check`; use the customer's local dataset for a bounded real-model smoke test only if a compatible local Ollama vision model is available.
- [ ] Commit Task 4 with message `feat: search extracted visual demographics`.

## Execution Notes

- Execute inline on the existing `feature/image-based-search` branch as requested.
- Do not push the new work until the full verification results are reviewed.
