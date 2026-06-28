from __future__ import annotations

import base64
import io
import json
import textwrap
from pathlib import Path
from typing import Any

try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

from ..config import Settings


def _require_genai() -> None:
    if not HAS_GENAI:
        raise RuntimeError(
            "google-genai is not installed. Run: pip install google-genai"
        )


class LLMClient:
    """Thin wrapper around google-genai supporting both Vertex AI and AI Studio."""

    def __init__(self, settings: Settings):
        _require_genai()
        if settings.use_vertexai:
            if not settings.gcp_project:
                raise ValueError(
                    "GOOGLE_CLOUD_PROJECT must be set when GOOGLE_GENAI_USE_VERTEXAI=true"
                )
            self._client = genai.Client(
                vertexai=True,
                project=settings.gcp_project,
                location=settings.gcp_location,
            )
        else:
            if not settings.gemini_api_key:
                raise ValueError(
                    "GEMINI_API_KEY must be set when not using Vertex AI"
                )
            self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.gemini_model

    def generate_json(self, prompt: str) -> dict[str, Any]:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.4,
            ),
        )
        return json.loads(response.text)

    def generate_text(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(temperature=0.4),
        )
        return response.text.strip()

    def generate_json_with_frames(
        self, prompt: str, frame_paths: list[Path]
    ) -> dict[str, Any]:
        parts: list[Any] = [genai_types.Part(text=prompt)]
        for path in frame_paths:
            data = path.read_bytes()
            parts.append(
                genai_types.Part.from_bytes(data=data, mime_type="image/jpeg")
            )
        response = self._client.models.generate_content(
            model=self._model,
            contents=parts,
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        return json.loads(response.text)

    def generate_json_with_frames_raw(
        self, prompt: str, frames: list[bytes]
    ) -> dict[str, Any]:
        parts: list[Any] = [genai_types.Part(text=prompt)]
        for frame in frames:
            parts.append(
                genai_types.Part.from_bytes(data=frame, mime_type="image/jpeg")
            )
        response = self._client.models.generate_content(
            model=self._model,
            contents=parts,
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        return json.loads(response.text)
