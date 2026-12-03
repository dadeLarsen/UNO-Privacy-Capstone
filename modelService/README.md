# modelService

A localhost-only Python service that runs the project's chosen classifier on a privacy
policy and returns one category per sentence, and that rewrites a passage in plain
language. The browser reaches it only through [`api/`](../api/), which turns its
answers into the app's policies, summaries, and rewrite jobs.

The service reuses `privacy-research/` rather than loading a model itself. A
**condition** file pins the model file, the fitted head, the instruction prefix, and
the category order, and the benchmark's strategy checks the fitted weight hashes
before inference. By default the service runs the prior-shifted EmbeddingGemma 2
linear head, the classifier that met NFR-05 on both APPSI-139 samples. The embeddings
come from a Q8_0 GGUF build of EmbeddingGemma 2 (296 MiB) through llama.cpp. The
service has one condition for the GPU and one for the CPU, with the same file and
head, and picks between them at startup, so every computer gets the same classifier.

The rewriter runs conditions too, one for each rewrite style: Paraphrase with the
benchmark's `paraphrase-v1` prompt, Simplify for Kids with `kids-v1`, and Simplify for
Adults with `adults-v1`. All of them run Qwen3.5-4B in a 4-bit GGUF file (Q4_K_M,
2.55 GiB) and differ only in the prompt, so the service loads the model once and
writes every style with it. It checks that at startup: it refuses to start if a
style's condition differs from the others in anything but the prompt, or if a prompt
file is missing. The prompts are read at startup, so restart the service to try an
edited one. `privacy-research/docs/rewriting-findings.md` reports how each style's
rewrites were judged. Checked on the desktop's GPU, the service's rewrites of 80
benchmark passages, asked for in the three styles in turn, equal the benchmark runs'
word for word. The classifier and the rewriter are never in memory together.

A Simplify for Adults rewrite gets a second step, which lays it out in short paragraphs
(FR-11). The same loaded model reads the finished rewrite as numbered sentences, under
the `paragraphs-v1` prompt, and marks each sentence as the start of a paragraph or as
part of the one before. The service then puts a blank line before each sentence marked
as a start, in the rewrite's own text, so the step cannot change a word. It skips a
rewrite of four sentences or fewer. If the reply does not mark every sentence, the
rewrite stays in one paragraph and the log says so. The paragraphs are a step of their
own because asking for them in the rewrite prompt made the model drop key facts
(`privacy-research/docs/rewriting-findings.md`).

## What it does

| Route | Input | Output |
| --- | --- | --- |
| `GET /health` | — | Whether the service is ready to analyze, plus each model's pinned identity |
| `GET /categories` | — | The ten categories, definitions, display names, and colors |
| `POST /analyze` | JSON `{"text": "...", "include_scores": false}` | One label per sentence, with exact character offsets |
| `POST /analyze/upload` | multipart `.txt` file, optional `include_scores` query | Same response as `/analyze` |
| `POST /rewrite` | JSON `{"text": "...", "style": "paraphrase"}` | One rewrite of the passage in that style |

Each sentence in the response has `id`, `text`, `start`, `end`, `heading`, `label_id`,
and `label`. `start` and `end` are offsets into the policy exactly as submitted, so the
UI can highlight the original text without re-splitting it. `label_id` follows
`privacy_bench.tasks.classification.taxonomy`, the category order the model was
fitted on.

A blank line ends a sentence, also in a file with Windows line ends. A line that starts
with one to six `#` and a space is a heading, as in Markdown. It is one sentence
whatever punctuation it holds, `heading` is true for it, and its `text` and offsets
leave out the mark. A heading gets a label like any sentence. The service does not
guess at headings: a line without the mark is ordinary text.

A sentence the model cannot classify, such as one over the condition's token limit,
does not fail the request. It comes back with `label_id` and `label` set to `null` and
an `error` that gives the reason, and every other sentence keeps its label. With
`include_scores`, its `scores` is `null` too. The default conditions take 2,048 tokens
per sentence; the longest sentence in the benchmark's two datasets has 472.

`/rewrite` needs a `style`: `paraphrase`, `simplify_for_kids`, or
`simplify_for_adults`. The style picks one of the service's own prompts. A request
cannot name a prompt or a file, and one with any other field is refused with status 422.

`/rewrite` returns `rewrite`, the text, with `status`, `output_tokens`, and the `model`
that wrote it, whose `prompt` names the prompt file that produced this rewrite.
`/health` lists every style's prompt under `rewriter.prompts` once the rewriter has
loaded, and the layout prompt of each style that has one under
`rewriter.paragraph_prompts`. A blank line in `rewrite` separates two paragraphs.
`status` is the benchmark's check of the output:
`valid`, `truncated` when the output limit of 1,024 tokens cut it, `empty`, or
`reasoning` when the model left reasoning tags in it. The passage, the prompt, and the
output must fit the model's context of 4,096 tokens together. A passage that does not
fit is refused with status 413 and its token count; nothing is truncated. The benchmark's
passages have 86 to 340 words and take 592 to 998 tokens with a style's prompt.

A passage that holds a chat control token, such as `<|im_end|>`, is refused with status
422 and the token's name. The prompt and the passage reach the model as one text, so
such a token written out in a policy would end the instructions and start a turn of its
own. No benchmark passage holds one. If the model writes one into a Simplify for Adults
rewrite, that rewrite is returned in one paragraph, because the layout step would send
it back to the model.

The service never logs policy text. It binds to a loopback address only, loads models
from the local Hugging Face cache, and never downloads at request time (NFR-01,
NFR-02).

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12. `modelService`
depends on `privacy-research` by path, so both folders must stay side by side. Run
every command below from this folder. Installing the service also installs the
benchmark and its `pbench` command, so `privacy-research/` needs no setup of its own.

From the repository root, `python run.py setup` runs one of these setups, without the
tests, together with the setup of `api/` and `frontend/`: the first when it finds
`nvidia-smi`, else the second. After the second, set `UV_NO_SYNC` as it says before you
run `uv` in this folder yourself.

Choose one of the two setups. Each installs the service, caches the two pinned model
files while online (296 MiB and 2.55 GiB), and runs the tests. A model's default
conditions all pin the same file, so either pair of downloads serves the GPU and the
CPU, and the one rewrite download serves all three styles.

**With an NVIDIA GPU.** This installs the CUDA 13.2 build of llama.cpp and the NVIDIA
libraries it needs. CUDA 13.2 needs a recent NVIDIA driver: NVIDIA names 595.45.04 as
the oldest for Linux and gives no number for Windows, where it was checked on driver
610.88:

```powershell
uv sync
uv run pbench download ../privacy-research/conditions/classification/appsi139/embeddinggemma2-gguf-q8-gpu-head-linear-balanced-tuned-limit2048-appsi139-test-half.toml
uv run pbench download ../privacy-research/conditions/rewrite/qwen3.5-4b-q4km-gpu-paraphrase-v1.toml
uv run pytest
```

This setup also works without an NVIDIA GPU, because the CUDA build of llama.cpp also
runs on the CPU. The service then prints one line at startup, `ggml_cuda_init: failed
to initialize CUDA`, and runs the CPU condition. That was checked with the GPU hidden
(`CUDA_VISIBLE_DEVICES=-1`), not yet on a computer without an NVIDIA driver.

**Without an NVIDIA GPU.** This compiles llama.cpp for the CPU alone and installs none
of NVIDIA's libraries:

```powershell
$env:UV_NO_SYNC = "1"    # keep `uv run` from installing the CUDA build; set it in your profile
uv sync --no-group cu132 --group cpu
uv run pbench download ../privacy-research/conditions/classification/appsi139/embeddinggemma2-gguf-q8-cpu-head-linear-balanced-tuned-limit2048-appsi139-test-half.toml
uv run pbench download ../privacy-research/conditions/rewrite/qwen3.5-4b-q4km-cpu-paraphrase-v1.toml
uv run pytest
```

Set `UV_NO_SYNC` before any other `uv` command. After pulling a change to `uv.lock`,
rerun the `uv sync` line.

Both setups install `llama-cpp-python`, which runs both GGUF files through
llama.cpp. It is the only model library that the service and the benchmark install.
With an NVIDIA GPU, Windows and Linux on x64 get a built CUDA wheel and NVIDIA's cuBLAS
library for it; only Windows is checked. Without one, and on every other platform,
`uv sync` compiles the package: that needs CMake and a C++ compiler, which are the
Visual Studio build tools on Windows and the Xcode command line tools on a Mac. A Mac's
build includes llama.cpp's Metal GPU backend. The benchmark's README says more under
Setup.

Some checkpoints may require accepting their license on Hugging Face first. The service
itself never downloads; it reads the snapshot from the local cache.

## Run

```powershell
uv run model-service
# or: uv run python -m model_service
```

The service listens on `http://127.0.0.1:8000`. At startup it runs the GPU condition
when the installed llama.cpp build has a GPU backend that finds a GPU: CUDA with an
NVIDIA GPU on Windows and Linux, Metal on a Mac. Every other computer runs the CPU
condition. `/health` reports the device in use. The service was run on the desktop's
RTX 4090 and on its CPU; on a Mac only the benchmark has run these files.

Only one model is in memory at a time (NFR-03). The classifier loads at startup and the
rewriter on the first rewrite. Before a request uses one model, the service releases
the other, and a request waits while the other model still has a request under way, so
no model is released in the middle of one. On the desktop, a rewrite of an 86-word
passage that had to load the rewriter first took 2.0 s on the GPU and 8.0 s on the CPU,
against 0.5 s and 6.2 s with the rewriter loaded. Labeling 42 sentences right after a
rewrite took 1.4 s and 1.9 s, against 0.6 s and 1.0 s. Through label, rewrite, label,
rewrite, the process's working set peaked at 4.4 GiB on the CPU, and its GPU memory
at 3.6 GiB on the GPU. These figures are from the `summary-v3` prompt, which the
service ran for every style before. The style prompts write longer rewrites, and in
the benchmark a passage takes about one and a half times as long with them
(`privacy-research/docs/rewriting-findings.md`). The layout step of Simplify for Adults
comes on top: on the benchmark's passages it added 0.16 s a passage on the GPU and
2.9 s on the CPU, about a fifth of the CPU's time for the rewrite.

The service also releases the loaded model after 300 seconds without an analyze or
rewrite request, on the GPU and on the CPU; `MODEL_SERVICE_IDLE_RELEASE_SECONDS`
changes the time. The next request loads the model again before it answers, which took
0.4 to 0.5 s for the classifier on the desktop, and `/health` reports ready throughout.
Measured on the desktop, a release of the classifier returned about 0.7 GiB of system
memory on the CPU and left the process with a working set of 0.3 GiB. On the GPU it
took the process from about 790 MiB of GPU memory to 390 MiB: the process keeps its
CUDA context until it exits, so its GPU memory falls but not to zero.

These examples work in Windows PowerShell 5.1 and in PowerShell 7. They call
`curl.exe` because 5.1 makes `curl` an alias of `Invoke-WebRequest`, and they pipe the
JSON in because 5.1 strips the double quotes inside a program's arguments.

```powershell
curl.exe http://127.0.0.1:8000/health

'{"text":"We collect your email address. We share it with marketing partners."}' |
  curl.exe -X POST http://127.0.0.1:8000/analyze -H "Content-Type: application/json" -d "@-"

curl.exe -X POST "http://127.0.0.1:8000/analyze/upload?include_scores=true" -F "file=@policy.txt"

'{"style":"simplify_for_kids","text":"We may retain account records for up to 30 days after you delete your account, except where a longer period is required by law."}' |
  curl.exe -X POST http://127.0.0.1:8000/rewrite -H "Content-Type: application/json" -d "@-"
```

In cmd, the first and third commands work as written. Escape the JSON's quotes instead:

```bat
curl -X POST http://127.0.0.1:8000/analyze -H "Content-Type: application/json" -d "{\"text\":\"We collect your email address. We share it with marketing partners.\"}"
```

Example response (abridged):

```json
{
  "text_sha256": "…",
  "characters": 67,
  "sentences": [
    {
      "id": 0,
      "text": "We collect your email address.",
      "start": 0,
      "end": 30,
      "label_id": 8,
      "label": "First Party Collection/Use"
    }
  ],
  "model": {
    "id": "ggml-org/embeddinggemma-2-GGUF",
    "revision": "6ea3e3a309d12a4779cfda98b8c19800d2d5da71",
    "precision": "q8_0",
    "device": "gpu",
    "strategy": "embedding-head",
    "head": "linear-balanced-tuned",
    "taxonomy_id": "opp115-10-other",
    "taxonomy_version": 1
  }
}
```

Example `/rewrite` response (abridged):

```json
{
  "text_sha256": "…",
  "characters": 124,
  "rewrite": "…",
  "status": "valid",
  "output_tokens": 38,
  "model": {
    "id": "unsloth/Qwen3.5-4B-GGUF",
    "revision": "e87f176479d0855a907a41277aca2f8ee7a09523",
    "precision": "q4_k_m",
    "device": "gpu",
    "strategy": "prompted",
    "max_new_tokens": 1024,
    "prompt": "kids-v1"
  }
}
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_SERVICE_CONDITION` | unset | Condition TOML to run instead of a default condition. It must name a GGUF file. It names its own device, so it cannot be combined with a device |
| `MODEL_SERVICE_REWRITE_CONDITION` | unset | One rewrite condition TOML to run for every style instead of the three default ones, so all three styles then use its prompt. It names its own device, and a device may be set beside it |
| `MODEL_SERVICE_DEVICE` | the detected hardware | `gpu` or `cpu`: which default conditions to run, for the classifier and for the rewriter. Cannot be combined with `MODEL_SERVICE_CONDITION` |
| `MODEL_SERVICE_HOST` | `127.0.0.1` | Must be a loopback address |
| `MODEL_SERVICE_PORT` | `8000` | Listening port |
| `MODEL_SERVICE_MAX_CHARACTERS` | `200000` | Maximum length of a policy or of a passage |
| `MODEL_SERVICE_CACHE_SIZE` | `4096` | Sentences kept in the in-memory cache |
| `MODEL_SERVICE_PRELOAD` | `true` | Load the classifier at startup |
| `MODEL_SERVICE_IDLE_RELEASE_SECONDS` | `300` | Seconds without an analyze or rewrite request before the service releases the loaded model, on the GPU and on the CPU |
| `MODEL_SERVICE_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173` | Allowed browser origins |

Command-line flags `--condition`, `--rewrite-condition`, `--device`, `--host`,
`--port`, and `--no-preload` override the environment for one run. The service refuses
to start with both a classification condition and a device, whether each comes from a
flag or a variable.

## Layout

```
src/model_service/
  app.py         FastAPI routes, upload handling, and response shape
  classifier.py  privacy_bench condition/strategy adapter and sentence cache
  idle.py        keeps one model in memory, and none once the service has been idle
  rewriter.py    privacy_bench condition/strategy adapter for the rewrite route
  sentences.py   offset-preserving sentence splitter
  settings.py    environment and CLI configuration, and the GPU or CPU choice
  taxonomy.py    the ten categories: names and order from privacy_bench, the rest from taxonomy.json
  taxonomy.json  each category's display name, definition, and color, keyed by its name
tests/
  test_api.py        routes with a fake classifier and rewriter (no model or GPU needed)
  test_classifier.py default conditions, the label and its scores, and releasing the model
  test_idle.py       when a model is released, with fake models and a fake clock
  test_rewriter.py   each style's default rewrite condition and prompt, the rewrite's text and status, and releasing the model
  test_sentences.py  splitter behavior and offsets
  test_settings.py   the GPU or CPU choice, and the condition and device rule
  test_taxonomy.py   taxonomy.json names exactly the benchmark's ten categories
```

## Not implemented yet

- **The rest of rewriting.** `/rewrite` rewrites one passage in one of the three styles
  (FR-09 to FR-11). The service itself does not link a
  rewrite to its source sentences (FR-12), cut a policy into sections (FR-13), report
  progress, or stop a generation (FR-17, FR-18); `api/` does the first three around
  it. It cuts a policy into sections of about 2,000 characters, sends one `/rewrite`
  request for each, links each rewrite to the sentences it sent, and runs them as a job
  that the browser polls for "Rewriting section k of n" and can cancel. A cancel takes
  effect between two sections and keeps the finished ones. The service still finishes
  the section it has under way, because nothing stops a generation in the middle; that
  waits on the target for Cancel (NFR-04).
- **Model choice by memory tier.** The service chooses between the GPU and the CPU
  at startup and runs the same head on both. Choosing a model by memory tier is
  FR-19. An NVIDIA GPU is used through CUDA and an Apple GPU through Metal; a
  computer with an AMD or Intel GPU runs on the CPU.
- **History and caching across restarts.** The service keeps an in-memory cache only.
  Nothing is written to disk.
