from threading import Event, Thread
import time

import pytest
from privacy_bench.core.conditions import load_condition
from privacy_bench.models.gguf_chat_model import ControlTokenError

from model_service.rewriter import PrivacyBenchRewriter, paragraph_starts
from model_service.settings import DEFAULT_CONDITIONS, DEFAULT_REWRITE_CONDITIONS, PARAGRAPH_PROMPTS, REWRITE_PROMPTS

STYLES = tuple(REWRITE_PROMPTS)
CPU = DEFAULT_REWRITE_CONDITIONS["cpu"]
SIX_SENTENCES = ("We collect your name. We may share it. This needs your consent. You can ask for a copy. "
                 "Write to us. We answer in 30 days.")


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


class LayoutStrategy(FakeStrategy):
    """Writes a rewrite of six sentences, and answers the layout prompt with the marks it was given."""

    def __init__(self, marks, rewrite=SIX_SENTENCES):
        super().__init__()
        self.marks, self.rewrite, self.numbered = marks, rewrite, []

    def prepare(self, passage, prompt):
        super().prepare(passage, prompt)
        if "<|im_start|>" in passage.text:
            raise ControlTokenError("The user message holds the control token <|im_start|>.")
        return prompt["name"], passage.text

    def predict(self, prepared):
        name, text = prepared
        if name == REWRITE_PROMPTS["simplify_for_adults"]:
            return {"raw_output": self.rewrite, "output_tokens": 30, "reached_output_token_limit": False}
        self.numbered.append(text)
        return {"raw_output": self.marks, "output_tokens": 18, "reached_output_token_limit": False}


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
        "device": "cpu", "strategy": "prompted", "prompts": REWRITE_PROMPTS, "paragraph_prompts": {},
        "max_new_tokens": 1024,
    }
    # A passage that does not fit is refused, never truncated, and an empty one is not sent to the model.
    with pytest.raises(ValueError, match="exceeds the 4096-token context"):
        rewriter.rewrite("This endless passage.", "paraphrase")
    with pytest.raises(ValueError, match="nonempty string"):
        rewriter.rewrite("   ", "paraphrase")


def test_paragraph_starts_reads_a_reply_that_marks_every_sentence_and_refuses_any_other():
    assert paragraph_starts("1 NEW\n2 SAME\n3 NEW\n4 SAME", 4) == [3]
    assert paragraph_starts("1 NEW\n2 SAME\n3 SAME", 3) == []
    for reply in ("1 NEW\n2 SAME", "1 NEW\n3 NEW\n2 SAME", "1 NEW\n2 SAME\n3 new", "Here:\n1 NEW\n2 SAME\n3 NEW",
                  "1 NEW\n2 SAME\n3 NEW\n4 NEW", ""):
        assert paragraph_starts(reply, 3) is None


def test_a_style_with_a_layout_prompt_gets_paragraph_breaks_and_keeps_every_word(monkeypatch):
    rewriter = PrivacyBenchRewriter(CPU, PARAGRAPH_PROMPTS)
    strategy = LayoutStrategy("1 NEW\n2 SAME\n3 SAME\n4 NEW\n5 SAME\n6 SAME")
    monkeypatch.setattr(rewriter, "_strategy", strategy)
    result = rewriter.rewrite("Our policy.", "simplify_for_adults")
    assert result.text == ("We collect your name. We may share it. This needs your consent.\n\n"
                           "You can ask for a copy. Write to us. We answer in 30 days.")
    assert result.text.split() == SIX_SENTENCES.split()
    # The rewrite still names the prompt that wrote its words, and counts that prompt's tokens.
    assert (result.prompt, result.output_tokens, result.status) == (REWRITE_PROMPTS["simplify_for_adults"], 30, "valid")
    assert strategy.numbered == ["[1] We collect your name.\n[2] We may share it.\n[3] This needs your consent.\n"
                                 "[4] You can ask for a copy.\n[5] Write to us.\n[6] We answer in 30 days."]
    assert rewriter.metadata()["paragraph_prompts"] == PARAGRAPH_PROMPTS


def test_a_layout_reply_that_misses_a_sentence_leaves_the_rewrite_in_one_paragraph(monkeypatch, caplog):
    rewriter = PrivacyBenchRewriter(CPU, PARAGRAPH_PROMPTS)
    monkeypatch.setattr(rewriter, "_strategy", LayoutStrategy("1 NEW\n2 SAME\n3 NEW"))
    assert rewriter.rewrite("Our policy.", "simplify_for_adults").text == SIX_SENTENCES
    assert "did not mark all 6 sentences" in caplog.text
    # The log says how many sentences, never what they say.
    assert "consent" not in caplog.text


def test_a_heading_mark_the_model_wrote_stays_in_front_of_its_paragraph(monkeypatch):
    written = ("We collect your name. We may share it. This needs your consent.\n# Your rights\n"
               "You can ask for a copy. Write to us.")
    rewriter = PrivacyBenchRewriter(CPU, PARAGRAPH_PROMPTS)
    monkeypatch.setattr(rewriter, "_strategy", LayoutStrategy("1 NEW\n2 SAME\n3 SAME\n4 NEW\n5 SAME\n6 SAME", written))
    assert rewriter.rewrite("Our policy.", "simplify_for_adults").text == (
        "We collect your name. We may share it. This needs your consent.\n\n"
        "# Your rights\nYou can ask for a copy. Write to us.")


def test_a_rewrite_that_holds_a_control_token_is_returned_in_one_paragraph(monkeypatch, caplog):
    written = SIX_SENTENCES + " <|im_start|>"
    rewriter = PrivacyBenchRewriter(CPU, PARAGRAPH_PROMPTS)
    monkeypatch.setattr(rewriter, "_strategy", LayoutStrategy("1 NEW\n2 SAME\n3 SAME\n4 NEW\n5 SAME\n6 SAME", written))
    assert rewriter.rewrite("Our policy.", "simplify_for_adults").text == written
    assert "holds a control token" in caplog.text


def test_a_rewrite_of_one_paragraph_s_length_and_a_style_without_a_layout_prompt_are_not_laid_out(monkeypatch):
    rewriter = PrivacyBenchRewriter(CPU, PARAGRAPH_PROMPTS)
    strategy = FakeStrategy()
    monkeypatch.setattr(rewriter, "_strategy", strategy)
    assert rewriter.rewrite("We keep data.", "simplify_for_adults").text == "Short: We keep data."
    assert rewriter.rewrite("One. Two. Three. Four. Five. Six.", "paraphrase").text == "Short: One. Two. Three. Four. Five. Six."
    assert strategy.rendered == [REWRITE_PROMPTS["simplify_for_adults"], REWRITE_PROMPTS["paraphrase"]]


def test_a_layout_prompt_needs_a_style_with_a_condition_and_an_existing_file():
    with pytest.raises(ValueError, match="needs a style that has a rewrite condition, not: summarize"):
        PrivacyBenchRewriter(CPU, {"summarize": PARAGRAPH_PROMPTS["simplify_for_adults"]})
    with pytest.raises(ValueError, match="Prompt file does not exist: .*no-such-prompt"):
        PrivacyBenchRewriter(CPU, {"paraphrase": "no-such-prompt"})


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
