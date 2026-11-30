"""Adapter between the HTTP service and the benchmark's rewrite strategy.

Like the classifier, the rewriter runs pinned ``privacy_bench`` conditions, one per
rewrite style: each names the GGUF file, the prompt file, the seed, and the output
limit, so the service rewrites a passage exactly as a benchmark run of that style's
condition does. The conditions differ only in the prompt, so one loaded model writes
every style.
"""

from dataclasses import dataclass
import gc
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from typing import Protocol

from privacy_bench.core.conditions import load_condition
from privacy_bench.tasks import get_task
from privacy_bench.tasks.rewrite.scoring import output_text, status


@dataclass(frozen=True)
class Rewrite:
    text: str
    # The benchmark's verdict on the output: valid, truncated (the output limit cut it), empty, or reasoning.
    status: str
    output_tokens: int
    # The name of the prompt file that produced the text.
    prompt: str


class Rewriter(Protocol):
    def load(self) -> dict:
        """Load the model unless it is loaded and return its safe provenance metadata."""

    def metadata(self) -> dict | None:
        """Return the model's metadata, or None before its first load. A release keeps it, and it never waits."""

    def rewrite(self, text: str, style: str) -> Rewrite:
        """Rewrite one passage in one style. Raises ValueError for a passage that does not fit the model's context."""

    def release(self) -> None:
        """Free the model's memory. The next load brings the model back."""


def _apart_from_the_prompt(condition) -> dict:
    values = condition.as_dict()
    return {**values, "name": None, "options": {**values["options"], "prompt": None}}


class PrivacyBenchRewriter:
    """Run each style's pinned rewrite condition on arbitrary passages, with one model for all of them."""

    def __init__(self, condition_paths: dict[str, Path]):
        conditions = {style: load_condition(path) for style, path in condition_paths.items()}
        for style, condition in conditions.items():
            if condition.task != "rewrite":
                raise ValueError(f"The rewrite route needs a rewrite condition, not {condition.task!r}: "
                                 f"{condition_paths[style]}")
        # The model is loaded from the first condition and writes for all of them.
        self._condition = next(iter(conditions.values()))
        shared = _apart_from_the_prompt(self._condition)
        for condition in conditions.values():
            other = _apart_from_the_prompt(condition)
            differing = [key for key in shared if shared[key] != other[key]]
            if differing:
                raise ValueError(f"The rewrite conditions of the styles may differ only in their prompt, but "
                                 f"{condition.name} differs from {self._condition.name} in: {', '.join(differing)}")
        task = get_task(self._condition.task)
        # Building a strategy reads its prompt file and loads no model, so a missing prompt fails here, at startup.
        self._prompts = {style: task.build_strategy(condition).prompt for style, condition in conditions.items()}
        self._strategy = task.build_strategy(self._condition)
        self._lock = RLock()
        self._loaded = False
        self._metadata: dict | None = None

    @property
    def condition(self):
        return self._condition

    def load(self) -> dict:
        with self._lock:
            if self._loaded:
                return dict(self._metadata)
            loaded = self._strategy.load()
            self._metadata = {
                "id": loaded.get("model"),
                "revision": loaded.get("revision"),
                "resolved_revision": loaded.get("resolved_revision"),
                "precision": loaded.get("precision"),
                "device": loaded.get("device"),
                "strategy": self._strategy.name,
                "prompts": {style: prompt["name"] for style, prompt in self._prompts.items()},
                "max_new_tokens": loaded.get("max_new_tokens"),
            }
            self._loaded = True
            return dict(self._metadata)

    def metadata(self) -> dict | None:
        # No lock, so /health never waits for a rewrite: load() sets the dict in one step and release() keeps it.
        metadata = self._metadata
        return dict(metadata) if metadata is not None else None

    def release(self) -> None:
        with self._lock:
            # Building a strategy loads no model, so a fresh one replaces the one that holds the model.
            self._strategy = get_task(self._condition.task).build_strategy(self._condition)
            self._loaded = False
            # The collection makes sure the dropped model is freed now, even if something holds it in a
            # reference cycle. llama.cpp then returns its memory, whichever thread releases.
            gc.collect()

    def rewrite(self, text: str, style: str) -> Rewrite:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a nonempty string")
        prompt = self._prompts[style]
        with self._lock:
            self.load()
            # prepare() refuses a passage whose prompt and output do not fit the context; nothing is truncated.
            response = self._strategy.predict(self._strategy.prepare(SimpleNamespace(text=text), prompt))
            return Rewrite(text=output_text(response), status=status(response),
                           output_tokens=response["output_tokens"], prompt=prompt["name"])
