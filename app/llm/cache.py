from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from app.llm.base import BaseLLM, LLMResponse

logger = logging.getLogger(__name__)


class CachedLLM(BaseLLM):
    """
    Disk cache in front of any BaseLLM.

    The key is a SHA-256 of everything that can change the output: model,
    sampling parameters, provider extras, prompt and a caller `namespace`
    (e.g. a sample index, so several samples of one prompt at temperature
    > 0 stay distinct). Same inputs → same output, so eval reruns are
    free and deterministic, and an interrupted batch job resumes where
    it stopped.

    Entries are one JSON file each, sharded by key prefix, written
    atomically so a crash never leaves a truncated entry.
    """

    def __init__(
        self,
        inner: BaseLLM,
        cache_dir: str | Path,
        namespace: str = "",
    ) -> None:
        self._inner = inner
        self._dir = Path(cache_dir)
        self._namespace = namespace
        self.hits = 0
        self.misses = 0

    @property
    def model(self) -> str:
        return self._inner.model

    def with_namespace(self, namespace: str) -> CachedLLM:
        """
        Same cache and model, different namespace.
        """
        clone = CachedLLM(self._inner, self._dir, namespace)
        return clone

    def _key_material(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self._inner.model,
            "temperature": getattr(self._inner, "temperature", None),
            "max_tokens": getattr(self._inner, "max_tokens", None),
            "extra_params": getattr(self._inner, "extra_params", None),
            "namespace": self._namespace,
            "prompt": prompt,
        }

    def key(self, prompt: str) -> str:
        material = json.dumps(self._key_material(prompt), sort_keys=True, default=str)
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self._dir / key[:2] / f"{key}.json"

    def complete(self, prompt: str) -> LLMResponse:
        key = self.key(prompt)
        path = self._path(key)

        if path.is_file():
            try:
                cached = LLMResponse.model_validate_json(
                    json.loads(path.read_text(encoding="utf-8"))["response"]
                )
                self.hits += 1
                return cached.model_copy(update={"cached": True})
            except (ValueError, KeyError) as exc:
                logger.warning("Ignoring corrupt cache entry %s: %s", path, exc)

        response = self._inner.complete(prompt)
        self.misses += 1
        self._write(path, response)
        return response

    def _write(self, path: Path, response: LLMResponse) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "namespace": self._namespace,
                "response": response.model_dump_json(),
            }
        )
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
