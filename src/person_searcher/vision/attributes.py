"""Optional Ollama vision-language adapter for structured appearance attributes."""

import json
from pathlib import Path
from typing import Any

from PIL import Image

from pydantic import ValidationError

from person_searcher.domain.models import VisualAttributeExtraction


_ATTRIBUTE_PROMPT = """Analyze the person crop and report only visual details clearly visible.
Do not identify the person or guess details hidden by blur, occlusion, distance, or lighting.
List each visible clothing item and accessory (including bags) with its category, common
item type, visible colors, and confidence from 0 to 1. Use canonical English values where
possible (upper_body, lower_body, outerwear, bag, shoes, hat; common colors such as blue,
black, red, white, gray, brown). When uncertain, omit the item or use an empty list.
Apparent gender presentation and broad age group are optional visual estimates, not facts
about identity. Return them only when reasonably visible; otherwise use null. Use age groups
child, teen, adult, or older_adult. Never provide an exact age. Return only the requested
JSON object matching the supplied schema."""


class OllamaVisionAttributeExtractor:
    """Extract confidence-aware visual attributes using a local Ollama vision model."""

    def __init__(self, model: str, client: Any | None = None) -> None:
        if not model or not model.strip():
            raise ValueError("model name must not be empty")
        self.model = model.strip()
        if self.model.lower().endswith(":cloud"):
            raise ValueError("cloud Ollama models are not allowed; use a locally installed model")
        self._local_model_verified = False
        if client is None:
            try:
                import ollama
            except ImportError as exc:
                raise RuntimeError(
                    "Ollama attribute extraction requires the optional 'ollama' package. "
                    "Install it with `python -m pip install -e \".[ollama]\"`."
                ) from exc
            client = ollama.Client(
                host="http://127.0.0.1:11434", trust_env=False
            )
        self.client = client

    def extract(self, image_path: Path) -> VisualAttributeExtraction:
        """Analyze one stored person crop and validate the structured response."""

        image_path = Path(image_path)
        if not image_path.is_file():
            raise ValueError(f"Person crop does not exist or is not a file: {image_path}")

        try:
            with Image.open(image_path) as image:
                image.verify()
        except Exception as exc:
            raise ValueError(f"Person crop is not a valid image: {image_path}") from exc

        if not self._local_model_verified:
            try:
                response = self.client.list()
                models = response.get("models", []) if isinstance(response, dict) else getattr(response, "models", [])
                available = {
                    (entry.get("model") if isinstance(entry, dict) else getattr(entry, "model", None))
                    for entry in models
                }
            except Exception as exc:
                raise RuntimeError(f"Could not verify locally installed Ollama models: {exc}") from exc
            if self.model not in available:
                raise RuntimeError(
                    f"Ollama model '{self.model}' is not installed locally. Pull it locally before extraction."
                )
            self._local_model_verified = True

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": _ATTRIBUTE_PROMPT,
                        "images": [str(image_path.resolve())],
                    }
                ],
                format=VisualAttributeExtraction.model_json_schema(),
                options={"temperature": 0},
            )
        except Exception as exc:
            raise RuntimeError(
                f"Ollama vision extraction failed for model '{self.model}': {exc}"
            ) from exc

        if isinstance(response, dict):
            message = response.get("message")
        else:
            message = getattr(response, "message", None)
        if isinstance(message, dict):
            content = message.get("content")
        else:
            content = getattr(message, "content", None)
        if not isinstance(content, str):
            raise ValueError("Ollama vision model returned no attribute JSON content")
        try:
            return VisualAttributeExtraction.model_validate_json(content)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError("Ollama vision model did not return valid attribute JSON") from exc
