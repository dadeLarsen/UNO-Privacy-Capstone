from threading import Event, Thread
import time

import pytest
from privacy_bench.core.conditions import load_condition

from model_service.rewriter import PrivacyBenchRewriter
from model_service.settings import DEFAULT_CONDITIONS, DEFAULT_REWRITE_CONDITIONS, REWRITE_PROMPTS

STYLES = tuple(REWRITE_PROMPTS)
CPU = DEFAULT_REWRITE_CONDITIONS["cpu"]


class FakeStrategy:
    """Answers as the benchmark's prompted rewrite strategy does."""

    name = "prompted"
    loads = 0

    def __init__(self):
        self.rendered = []

    def load(self):
        self.loads += 1
        return {"model": "fake/rewriter", "revision": "0" * 40, "resolved_revision": "0" * 40,
                "precision": "q4_k_m", "device": "cpu", "max_new_tokens": 1024}

    def prepare(self, passage, prompt):
        if "endless" in passage.text:
            raise ValueError("Input has 5000 tokens; exceeds the 4096-token context.")
        self.rendered.append(prompt["name"])
        return passage.text

    def predict(self, prepared):
        return {"raw_output": f"  Short: {prepared}\n", "output_tokens": 9,
                "reached_output_token_limit": "cut" in prepared}


class SlowStrategy(FakeStrategy):
    """Generates until the test lets it finish, as a long rewrite on the CPU does."""

    def __init__(self):
        super().__init__()
        self.generating, self.finish = Event(), Event()

    def predict(self, prepared):
        self.generating.set()
        self.finish.wait(5)
        return super().predict(prepared)


def conditions_with(tmp_path, changes):
    """A copy of the CPU default conditions, each under its style's name, with some of their text replaced."""
    paths = {}
    for style, path in CPU.items():
        text = path.read_text(encoding="utf-8")
        for old, new in changes.get(style, {}).items():
            assert old in text
            text = text.replace(old, new)
        paths[style] = tmp_path / f"{style.replace('_', '-')}.toml"
        paths[style].write_text(text, encoding="utf-8")
    return paths


@pytest.mark.parametrize("device", ["gpu", "cpu"])
def test_default_conditions_build_without_loading_the_model(device):
    rewriter = PrivacyBenchRewriter(DEFAULT_REWRITE_CONDITIONS[device])
    assert (rewriter.condition.task, rewriter.condition.strategy) == ("rewrite", "prompted")
    assert rewriter.condition.model["device"] == device
    assert rewriter.metadata() is None


@pytest.mark.parametrize("style", STYLES)
def test_a_style_runs_the_same_file_and_prompt_on_both_devices(style):
    gpu, cpu = (load_condition(DEFAULT_REWRITE_CONDITIONS[device][style]) for device in ("gpu", "cpu"))
    assert gpu.options == cpu.options
    assert gpu.options["prompt"] == REWRITE_PROMPTS[style]
    assert {**gpu.model, "device": "cpu"} == cpu.model


def test_a_classification_condition_is_refused():
    with pytest.raises(ValueError, match="needs a rewrite condition, not 'classification'"):
        PrivacyBenchRewriter({**CPU, "paraphrase": DEFAULT_CONDITIONS["cpu"]})


@pytest.mark.parametrize("old, new, differing", [
    ("max_new_tokens = 1024", "max_new_tokens = 512", "options"),
    ('device = "cpu"', 'device = "gpu"', "model"),
])
def test_conditions_that_differ_in_more_than_the_prompt_are_refused(tmp_path, old, new, differing):
    paths = conditions_with(tmp_path, {"simplify_for_kids": {old: new}})
    with pytest.raises(ValueError, match=f"may differ only in their prompt, but simplify-for-kids differs from "
                                         f"paraphrase in: {differing}$"):
        PrivacyBenchRewriter(paths)


def test_a_missing_prompt_file_stops_the_rewriter_from_being_built(tmp_path):
    prompt = f'prompt = "{REWRITE_PROMPTS["simplify_for_adults"]}"'
    paths = conditions_with(tmp_path, {"simplify_for_adults": {prompt: 'prompt = "no-such-prompt"'}})
    with pytest.raises(ValueError, match="Prompt file does not exist: .*no-such-prompt"):
        PrivacyBenchRewriter(paths)


def test_each_style_renders_its_own_prompt_on_the_one_loaded_model(tmp_path, monkeypatch):
    prompts = dict(zip(STYLES, ("summary-baseline", "summary-v2", "summary-v3")))
    paths = conditions_with(tmp_path, {style: {f'prompt = "{REWRITE_PROMPTS[style]}"': f'prompt = "{prompt}"'}
                                       for style, prompt in prompts.items()})
    rewriter = PrivacyBenchRewriter(paths)
    strategy = FakeStrategy()
    monkeypatch.setattr(rewriter, "_strategy", strategy)
    assert {style: rewriter.rewrite("We keep data.", style).prompt for style in STYLES} == prompts
    assert (strategy.rendered, strategy.loads) == (list(prompts.values()), 1)
    assert rewriter.metadata()["prompts"] == prompts


def test_a_rewrite_is_the_benchmark_s_text_and_verdict_for_the_passage(monkeypatch):
    rewriter = PrivacyBenchRewriter(CPU)
    monkeypatch.setattr(rewriter, "_strategy", FakeStrategy())
    result = rewriter.rewrite("We keep data.", "paraphrase")
    assert (result.text, result.status, result.output_tokens) == ("Short: We keep data.", "valid", 9)
    assert result.prompt == REWRITE_PROMPTS["paraphrase"]
    assert rewriter.rewrite("We cut data.", "paraphrase").status == "truncated"
    assert rewriter.metadata() == {
        "id": "fake/rewriter", "revision": "0" * 40, "resolved_revision": "0" * 40, "precision": "q4_k_m",
        "device": "cpu", "strategy": "prompted", "prompts": REWRITE_PROMPTS, "max_new_tokens": 1024,
    }
    # A passage that does not fit is refused, never truncated, and an empty one is not sent to the model.
    with pytest.raises(ValueError, match="exceeds the 4096-token context"):
        rewriter.rewrite("This endless passage.", "paraphrase")
    with pytest.raises(ValueError, match="nonempty string"):
        rewriter.rewrite("   ", "paraphrase")


def test_a_release_drops_the_loaded_strategy_keeps_the_metadata_and_the_next_use_loads_again(monkeypatch):
    rewriter = PrivacyBenchRewriter(CPU)
    loaded = FakeStrategy()
    monkeypatch.setattr(rewriter, "_strategy", loaded)
    metadata = rewriter.load()

    rewriter.release()
    # The strategy held the model. Its replacement is built from the condition and has loaded nothing.
    assert rewriter._strategy is not loaded
    assert rewriter._strategy.name == "prompted"
    assert rewriter.metadata() == metadata

    reloaded = FakeStrategy()
    monkeypatch.setattr(rewriter, "_strategy", reloaded)
    assert rewriter.rewrite("We keep data.", "paraphrase").text == "Short: We keep data."
    assert (loaded.loads, reloaded.loads) == (1, 1)


def test_the_metadata_does_not_wait_for_a_rewrite_under_way(monkeypatch):
    rewriter = PrivacyBenchRewriter(CPU)
    strategy = SlowStrategy()
    monkeypatch.setattr(rewriter, "_strategy", strategy)
    metadata = rewriter.load()
    rewriting = Thread(target=rewriter.rewrite, args=("We keep data.", "paraphrase"))
    rewriting.start()
    assert strategy.generating.wait(5)
    # /health reads the metadata, so it must answer while a rewrite holds the model.
    started = time.monotonic()
    assert rewriter.metadata() == metadata
    waited = time.monotonic() - started
    strategy.finish.set()
    rewriting.join(5)
    assert waited < 1
