# Automatic Image Attribute Extraction Design

## Intent

Add an optional local vision-language extraction path for person crops already ingested into LLMPersonSearcher. Its purpose is to turn visible clothing and accessory details into searchable database attributes, including rough confidence-aware estimates for apparent gender presentation and broad age group.

## Goals

- Analyze each stored person crop, not an entire raw CCTV video or scene.
- Extract clothing/accessory category, color, and item type into the existing `person_attribute` contract.
- Store apparent gender presentation and coarse age group with separate confidence values, without changing existing attribute rows.
- Record successful extraction runs even when all predicted fields are unknown, so repeat runs remain idempotent.
- Let the existing natural-language attribute search filter by extracted clothing, accessories, gender presentation, and age group.
- Run locally through the project's existing optional Ollama integration; do not download models automatically.
- Make batch extraction repeatable, filterable, and reviewable; skip already processed detections unless explicitly forced.
- Treat uncertain or occluded traits as unknown and preserve confidence/source metadata.

## Non-goals

- Detect people in new footage; the input crops must already exist in `person_detection`.
- Claim exact age, identity, biological sex, or gender identity from appearance.
- Replace annotation ingestion, YOLO, manual attribute JSON, or the image Re-ID feature.
- Add a cloud inference provider or automatically fetch model weights.

## Constraints and assumptions

- The existing `person_attribute` schema supports clothing/accessories only and must remain compatible with existing databases.
- Store demographic estimates in a new additive `person_demographic_attribute` table rather than rebuilding or broadening the existing table's CHECK constraint.
- Store completion/source in an additive `person_attribute_extraction` table; saving one detection's output updates its run marker, clothing/accessory rows, and demographic row in a single transaction.
- Use coarse age groups (`child`, `teen`, `adult`, `older_adult`) and apparent presentation (`feminine`, `masculine`, `androgynous`); absent/uncertain values are null and are not searchable.
- The vision model is configurable and user-installed in Ollama. Extraction is opt-in and uses structured JSON output validated by Pydantic.
- Human review remains appropriate for low-confidence output and for age/presentation estimates.

## Approaches considered

1. **Local Ollama vision model (chosen):** analyzes each crop and returns structured clothing/accessory and demographic estimates. This fits the existing Ollama parser and avoids sending CCTV images to a hosted service. It requires a compatible local vision model and its output can be uncertain.
2. **Existing handcrafted Re-ID descriptor:** can produce coarse dominant color but cannot reliably identify item types, bags, age groups, or presentation. It is insufficient for the requested attributes.
3. **Hosted vision API:** could offer another model choice, but adds cloud data transfer, credentials, cost, and a new provider integration. It is outside the current project direction.

## Proposed behavior

An `OllamaVisionAttributeExtractor` accepts one crop path and an injected Ollama-compatible client. It asks for only visible attributes, requests the Pydantic JSON schema through Ollama's structured output support, validates the response, normalizes values through the existing taxonomy, and returns clothing/accessory predictions plus nullable demographic estimates.

A batch service reads detection IDs and crop paths from SQLite. It records extracted clothing/accessory rows with an `ollama-vision:<model>` source and per-item confidence. It upserts one demographic record per detection/source in the new table. It also records successful extraction completion, including empty/unknown results. Re-running the same model/source skips completed detections unless `--force` is passed; forced runs replace only that source's derived values atomically.

The CLI provides database, model, video/split/event filters, limit, force, and JSON output. It processes all categories already stored in the `person_detection` table so person/child labels are both eligible. Model connection, unavailable model, malformed output, and per-image failures are reported clearly. No model pull or database initialization that could overwrite data happens implicitly.

Natural-language attribute search gains optional filters for canonical apparent presentation and coarse age group. Existing clothing/accessory searches and manual records continue to work unchanged.

## Verification

- Unit tests use an injected fake Ollama client for structured output and never require a running service.
- SQLite tests cover existing-database compatibility, idempotent runs, forced replacement by source, and demographic search.
- CLI tests cover help, invalid input, structured summary, and per-detection failures.
- When the user's local Ollama vision model is available, run a small smoke extraction on the customer sample crops and report the model name and observed labels as estimates, not accuracy claims.

## Open implementation choices

- Use the repository's current canonical category/color/type aliases and add only the small alias set needed by observed model output.
- Reuse the existing optional Ollama dependency and add a dedicated console entry point; the feature remains absent from normal imports and normal image search.
- Extraction considers existing person-detection records across stored categories; users can filter by video, split, or event class.
