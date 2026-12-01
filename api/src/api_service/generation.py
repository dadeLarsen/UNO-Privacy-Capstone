"""Generation behind the API jobs.

Summaries are extractive: they quote the already-classified sentences, so they need
no download and cannot change what the policy says. Rewrites call the local model
service's pinned GGUF rewriter, one section of the policy at a time; every rewrite
points back to the sentence IDs of its section. The model receives all of them but
the headings, which a rewrite leaves as they are.
"""

from __future__ import annotations

from threading import Event
from uuid import UUID, uuid4

from .client import ModelServiceClient
from .schemas import (
    Classification,
    ModelProfile,
    Rewrite,
    RewriteRequest,
    RewriteStyle,
    SentenceClassification,
    Summary,
    SummaryResult,
)

MAX_SENTENCES_PER_SUMMARY = 2
# About the longest passage whose rewrites were judged (2,154 characters), so a section stays within
# what privacy-research/docs/rewriting-findings.md measured.
SECTION_CHARACTERS = 2000
# modelService's `status` is the benchmark's verdict on a rewrite; `empty` fails the job instead.
STATUS_WARNINGS = {
    "valid": None,
    "truncated": "The rewrite reached the output token limit and may be incomplete.",
    "reasoning": "The rewrite contains reasoning tags; review it before using it.",
}


class JobCancelled(Exception):
    """Raised when a job's cancel event was set before it finished."""


def extractive_summaries(
    policy_id: UUID,
    classification: Classification,
    *,
    category_ids: list[int] | None,
    sentence_ids: list[int] | None,
    cancel: Event,
) -> SummaryResult:
    allowed = set(sentence_ids) if sentence_ids else None
    sentences = [
        sentence
        for sentence in classification.sentences
        if (allowed is None or sentence.id in allowed) and sentence.label_id is not None
    ]
    wanted = set(category_ids) if category_ids else None
    summaries: list[Summary] = []

    for count in classification.counts:
        if cancel.is_set():
            raise JobCancelled
        if wanted is not None and count.label_id not in wanted:
            continue
        matches = [sentence for sentence in sentences if sentence.label_id == count.label_id]
        if not matches:
            continue
        chosen = matches[:MAX_SENTENCES_PER_SUMMARY]
        summaries.append(
            Summary(
                label_id=count.label_id,
                category=count.name,
                text=" ".join(sentence.text for sentence in chosen),
                source_sentence_ids=[sentence.id for sentence in chosen],
            )
        )

    if cancel.is_set():
        raise JobCancelled

    return SummaryResult(
        policy_id=policy_id,
        model=ModelProfile(
            id="local/extractive-summary",
            revision="extractive-v1",
            precision="n/a",
            device="local",
            strategy="extractive",
            taxonomy_id=classification.taxonomy_id,
            taxonomy_version=classification.taxonomy_version,
        ),
        taxonomy_id=classification.taxonomy_id,
        taxonomy_version=classification.taxonomy_version,
        summaries=summaries,
    )


def rewrite_sections(
    text: str,
    classification: Classification,
    request: RewriteRequest,
) -> list[list[SentenceClassification]]:
    """Cut the sentences to rewrite, in policy order, into sections of about SECTION_CHARACTERS.

    A section ends at a paragraph break where it can. A paragraph over the limit is cut between
    sentences, and a sentence over the limit is a section of its own. A marked heading starts a section
    and stands first in it; the model never receives it, so it does not count toward the limit.
    """
    wanted = None if request.sentence_ids is None else {*request.sentence_ids, *request.context_sentence_ids}
    selected = [sentence for sentence in classification.sentences if wanted is None or sentence.id in wanted]
    if not selected:
        raise ValueError("No classified sentences were selected for rewriting.")

    # A paragraph ends at a newline in the policy, or where the selection skips a sentence. A line that
    # does not end a sentence is a heading or opens a list, so it stays with the paragraph after it. A
    # marked heading starts a paragraph, after any marked headings right before it.
    paragraphs: list[list[SentenceClassification]] = []
    for sentence in selected:
        previous = paragraphs[-1][-1] if paragraphs else None
        if previous is None or sentence.id != previous.id + 1:
            joins = False
        elif sentence.heading or previous.heading:
            joins = previous.heading
        else:
            joins = "\n" not in text[previous.end : sentence.start] or not _ends_a_sentence(previous.text)
        if joins:
            paragraphs[-1].append(sentence)
        else:
            paragraphs.append([sentence])
    # Headings with nothing after them, at the policy's end or where the selection stops, are not rewritten.
    paragraphs = [paragraph for paragraph in paragraphs if not paragraph[-1].heading]
    if not paragraphs:
        raise ValueError("Only headings were selected, and a rewrite leaves a heading as it is.")

    sections: list[list[SentenceClassification]] = []
    size = 0
    for paragraph in paragraphs:
        if sections and not paragraph[0].heading and size + _characters(paragraph) <= SECTION_CHARACTERS:
            sections[-1].extend(paragraph)
            size += _characters(paragraph)
            continue
        sections.append([])
        size = 0
        for sentence in paragraph:
            # `size` and not the section's length: headings add nothing, and never stand in a section alone.
            if size and size + _characters([sentence]) > SECTION_CHARACTERS:
                sections.append([])
                size = 0
            sections[-1].append(sentence)
            size += _characters([sentence])
    return sections


def _ends_a_sentence(text: str) -> bool:
    return text.rstrip("\"')]}”’").endswith((".", "!", "?"))


def _characters(sentences: list[SentenceClassification]) -> int:
    """The length these sentences add to a passage, with the space that joins each to the next."""
    return sum(len(sentence.text) + 1 for sentence in sentences if not sentence.heading)


def rewritten_section(
    section: list[SentenceClassification],
    style: RewriteStyle,
    model_client: ModelServiceClient,
) -> tuple[ModelProfile, Rewrite]:
    # The style picks modelService's prompt; the model profile it returns names the prompt that wrote the rewrite.
    body = model_client.rewrite(" ".join(sentence.text for sentence in section if not sentence.heading), style.value)
    model = ModelProfile.model_validate(body["model"])
    status = body["status"]
    if status == "empty":
        raise ValueError("The model service returned an empty rewrite.")
    if status not in STATUS_WARNINGS:
        raise ValueError(f"The model service returned an unknown rewrite status: {status!r}.")

    return model, Rewrite(
        id=uuid4(),
        text=body["rewrite"],
        source_sentence_ids=[sentence.id for sentence in section],
        warnings=[STATUS_WARNINGS[status]] if STATUS_WARNINGS[status] else [],
    )
