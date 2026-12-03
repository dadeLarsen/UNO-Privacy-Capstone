"""Adapter between the HTTP service and the benchmark's rewrite strategy.

Like the classifier, the rewriter runs pinned ``privacy_bench`` conditions, one per
rewrite style: each names the GGUF file, the prompt file, the seed, and the output
limit, so the service rewrites a passage exactly as a benchmark run of that style's
condition does. The conditions differ only in the prompt, so one loaded model writes
every style.

A style may also name a layout prompt. The same model then reads the finished rewrite
as numbered sentences and marks where a paragraph starts, and the breaks are put into
the rewrite's own text. The layout changes spacing only, never a word.
"""

from dataclasses import dataclass
import gc
import logging
from pathlib import Path
import re
from threading import RLock
from types import SimpleNamespace
from typing import Protocol

from privacy_bench.core.conditions import load_condition
from privacy_bench.models.gguf_chat_model import ControlTokenError
from privacy_bench.tasks import get_task
from privacy_bench.tasks.rewrite.data import load_prompt
from privacy_bench.tasks.rewrite.scoring import output_text, status

from .sentences import split_sentences

logger = logging.getLogger(__name__)
# One line of a layout reply: a sentence's number, then whether it starts a paragraph.
MARK = re.compile(r"(\d+) (NEW|SAME)")
# The layout prompt asks for paragraphs of two to four sentences, so a rewrite this short is one paragraph.
ONE_PARAGRAPH_SENTENCES = 4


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
        """Rewrite one passage in one style.

        Raises ValueError for a passage that does not fit the model's context, and its subclass
        ControlTokenError for a passage that holds a chat control token.
        """

    def release(self) -> None:
        """Free the model's memory. The next load brings the model back."""


def _apart_from_the_prompt(condition) -> dict:
    values = condition.as_dict()
    return {**values, "name": None, "options": {**values["options"], "prompt": None}}


def paragraph_starts(reply: str, count: int) -> list[int] | None:
    """The numbers of the sentences after the first that start a paragraph.

    None unless the reply marks every one of the `count` sentences, in order, and holds nothing else.
    """
    marks = [MARK.fullmatch(line.strip()) for line in reply.splitlines()]
    if not all(marks) or [int(mark[1]) for mark in marks] != list(range(1, count + 1)):
        return None
    return [int(mark[1]) for mark in marks[1:] if mark[2] == "NEW"]


class PrivacyBenchRewriter:
    """Run each style's pinned rewrite condition on arbitrary passages, with one model for all of them."""

    def __init__(self, condition_paths: dict[str, Path], paragraph_prompts: dict[str, str] | None = None):
        unknown = sorted(set(paragraph_prompts or {}) - set(condition_paths))
        if unknown:
            raise ValueError(f"A layout prompt needs a style that has a rewrite condition, not: {', '.join(unknown)}")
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
        self._layouts = {style: load_prompt(name) for style, name in (paragraph_prompts or {}).items()}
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
                "paragraph_prompts": {style: prompt["name"] for style, prompt in self._layouts.items()},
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
            rewrite = output_text(response)
            if style in self._layouts:
                rewrite = self._in_paragraphs(rewrite, self._layouts[style])
            return Rewrite(text=rewrite, status=status(response),
                           output_tokens=response["output_tokens"], prompt=prompt["name"])

    def _in_paragraphs(self, rewrite: str, prompt: dict) -> str:
        """The rewrite with a blank line before each sentence the model marks as the start of a paragraph."""
        sentences = split_sentences(rewrite)
        if len(sentences) <= ONE_PARAGRAPH_SENTENCES:
            return rewrite
        numbered = "\n".join(f"[{number}] {sentence.text}" for number, sentence in enumerate(sentences, 1))
        try:
            prepared = self._strategy.prepare(SimpleNamespace(text=numbered), prompt)
        except ControlTokenError:
            # The model wrote a control token out as text. The rewrite is finished; only its layout is given up.
            logger.warning("The rewrite holds a control token, so it stays in one paragraph")
            return rewrite
        reply = output_text(self._strategy.predict(prepared))
        starts = paragraph_starts(reply, len(sentences))
        if starts is None:
            # The layout is not worth failing a finished rewrite for. The count is logged, never the text.
            logger.warning("The layout reply did not mark all %d sentences; the rewrite stays in one paragraph",
                           len(sentences))
            return rewrite
        # A paragraph starts where the sentence before it ends, so a mark in front of its first sentence stays with it.
        cuts = [sentences[number - 2].end for number in starts]
        return "\n\n".join(rewrite[start:end].strip() for start, end in zip([0, *cuts], [*cuts, len(rewrite)]))
