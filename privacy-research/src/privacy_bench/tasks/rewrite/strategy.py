"""Ask a chat model to rewrite one passage, with the system message and template from a prompt file."""

from ...core.conditions import Condition, take_settings
from ...core.files import digest_text
from ...models.gguf_chat_model import CHAT_TEMPLATE_KWARGS, GgufChatModel
from ...models.hub import download_snapshot, require_commit, resolve_snapshot, snapshot_identity
from .data import load_prompt, render


class PromptedRewriteStrategy:
    name = "prompted"
    timing_scope = "prompt_processing_and_generation"
    timing_description = "prompt processing + generation"
    generates_text = True

    @staticmethod
    def condition_label(spec: dict) -> str:
        return spec["prompt"]["name"]

    def __init__(self, condition: Condition):
        context = f"Condition {condition.name!r} [model]"
        if "file" not in condition.model:
            raise ValueError(f"{context} names no GGUF file. The prompted strategy runs a GGUF file through "
                             "llama.cpp; its transformers backend is retired. Recorded transformers runs still "
                             "compare, and History in README.md names the last commit that runs one")
        # llama.cpp has no compute type and no default device.
        self.model = take_settings(condition.model, context,
                                   required=("id", "revision", "precision", "file", "device"))
        require_commit(self.model["id"], self.model["revision"])
        self.options = take_settings(condition.options, f"Condition {condition.name!r} [options]",
                                     required=("prompt",), optional={"max_new_tokens": 1024, "seed": 42})
        self.prompt = load_prompt(self.options["prompt"])
        self._backend = None

    @property
    def input_spec(self) -> dict:
        return {"name": "prompted-rewrite", "prompt": self.prompt, "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
                "max_new_tokens": self.options["max_new_tokens"], "seed": self.options["seed"], "batch_size": 1}

    def download(self) -> dict:
        snapshot = download_snapshot(self.model["id"], self.model["revision"], only=self.model["file"])
        return snapshot_identity(self.model["id"], self.model["revision"], snapshot)

    def load(self) -> dict:
        snapshot = resolve_snapshot(self.model["id"], self.model["revision"], self.model["file"])
        self._backend = GgufChatModel(snapshot / self.model["file"], precision=self.model["precision"],
                                      device=self.model["device"], max_new_tokens=self.options["max_new_tokens"],
                                      seed=self.options["seed"])
        identity = snapshot_identity(self.model["id"], self.model["revision"], snapshot)
        return {**identity, **self._backend.load()}

    def prepare(self, passage, prompt: dict | None = None) -> dict:
        # A run renders the condition's prompt. The model service passes another loaded prompt, so that one
        # model in memory writes for several conditions that differ only in their prompt.
        messages = render(prompt or self.prompt, passage)
        return {"messages": messages, "chat": self._backend.encode(messages["user"], system=messages["system"])}

    def describe(self, prepared) -> dict:
        return {"input_tokens": len(prepared["chat"]["encoded"]["input_ids"])}

    def predict(self, prepared) -> dict:
        # Each call is an independent conversation; no history carries over.
        return {"prompt_sha256": digest_text(prepared["messages"]["user"]), **self._backend.generate(prepared["chat"])}
