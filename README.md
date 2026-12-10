# Privacy Policy Reader

*Working name.* A local web app that helps people understand privacy policies. It runs entirely on the user's computer: after a one-time setup, launching it and using every feature need no internet connection, and the policy text never leaves the machine.

The app rebuilds the parent thesis's classify-and-rewrite tool so that it runs locally. It is a capstone project for Dr. Alfredo J. Perez, built by Ethan McGee, Dade Larsen, Tim Pippin, and Nathan Johnson.

## What it does

The interface is a conversation: the policy you send and each action you take appear as your messages, and the app answers in the thread. You act only through the fixed actions below; there are no free-text questions.

1. **Send a policy.** Paste it into the message box or open a `.txt` file, then send it. The text is kept exactly as entered and split into sentences, which every label and rewrite points back to. The message box starts empty, and **Reset demo** clears the conversation, its saved answers and the message box.
2. **Categories.** The reply labels each sentence with one of ten categories and shades it in that category's color, and the category list shows per-category counts. Clicking a category selects its sentences for the next rewrite.
3. **Rewrite.** **Paraphrase**, **Simplify for Kids**, and **Simplify for Adults** rewrite a selection, or the whole policy when nothing is selected. Each rewrite is its own reply, linked to the sentences it came from, and may not drop a condition, number, or hedge to read more simply.

The categories are the thesis's ten: First Party Collection/Use, Third Party Sharing/Collection, User Choice/Control, Do Not Track, International and Specific Audiences, Data Security, Policy Change, Data Retention, User Access, Edit and Deletion, and Other.

Not planned for the first version: chat about a policy, PDF or DOCX import, languages other than English, user-added models, and accounts, update checks, or telemetry.

## Targets

- **Hardware:** every core feature on a desktop or laptop with 8–12 GB of total memory and no dedicated GPU. Lighter and heavier tiers (2–4 GB, 16 GB or more) may get different models. All targets are provisional until tested.
- **Platform:** Windows 10/11 (x64), run from this repository: a JavaScript/TypeScript interface in the browser and a Python process for the models, both on localhost. Setup installs the dependencies and downloads the pinned models once; there is no installer. macOS (Apple Silicon) and Linux are optional.

## Status

The interface calls [`api/`](api/), which forwards policies to [`modelService/`](modelService/) and returns one category per sentence, source-linked category summaries, and source-linked rewrites. Classification, summaries, and rewriting all run locally. The summaries quote classified sentences. Each of the three rewrite styles, Paraphrase, Simplify for Kids, and Simplify for Adults, has its own prompt, and one loaded model writes all three. A Simplify for Adults rewrite is then laid out in short paragraphs, in a second step that only places the breaks. A rewrite goes one section at a time and shows which section it is on, and a cancel keeps the sections that are finished. A paste from a web page keeps the page's headings and list items as marks in the text (`# ` and `- `); a rewrite starts a section at each marked heading and shows the heading above it unchanged, and text without marks is cut by length as before. A passage that holds a chat control token such as `<|im_end|>` is refused, not rewritten. Each rewrite is a reply in the conversation; its links dim every sentence but its sources, and the whole rewrite can be copied; regenerating one is not built. Sentences are selected one at a time, by range with Shift, or by category. The work so far also chooses the models:

- **Classifier:** a linear head on EmbeddingGemma 2 embeddings leads, with accuracy close to much larger models. The service runs it from a 296 MiB file through llama.cpp, at about 0.01 s per sentence on a GPU and 0.02 s on a CPU, timed on the desktop and on a MacBook. It has not yet been timed on a computer of the 8–12 GB target.
- **Rewriter:** Qwen3.5-4B at 4-bit through llama.cpp, with one prompt for each rewrite style (`paraphrase-v1`, `kids-v1`, `adults-v1`). A blind judge found that each style keeps more of a passage's key facts than the summary prompt the app used before, and Simplify for Kids reads at about school grade 7 to 8, its target ([the rewriting findings](privacy-research/docs/rewriting-findings.md)). The reading level for Simplify for Adults is not set yet, and the rewriter has not been timed on a computer of the 8–12 GB target (AR-02).
- **Runtime:** AirLLM layer streaming, the original plan, was far too slow to use interactively and is now only a fallback for larger rewriters.

Results and their caveats are in the [model research README](privacy-research/README.md).

## Release notes

### Milestone 1 — October 26, 2026

**Status: Completed.** The repository and benchmark framework were established, initial classifier experiments were completed, and the first requirements and system context were documented. Work included pinned benchmark conditions, frozen datasets, recorded runs and comparisons, and classifier evaluations on OPP-115 and APPSI-139. The team drafted the requirements document, goal model and wireframes and built the first interface scaffold. Initial model work used separate platform installers and AirLLM, but AirLLM was measured and found too slow for interactive use.

### Milestone 2 — November 10, 2026

**Status: Completed.** Milestone 1 work was complete, and the rewrite benchmark and nine candidate rewriters for 40 passages were added. The benchmark framework supported recorded classification and rewriting comparisons. The team also added fitted classifier-head and prior-shift work, refined the requirements and goal model, and decided to run from the repository rather than maintain separate platform installers. Runtime analysis was dropped in favor of the benchmarked prototype direction.

### Milestone 3 — November 25, 2026

**Status: Completed.** The team completed the work accumulated for Milestones 1 and 2 and implemented the first model service, including its CPU path, idle-model release and one-model-at-a-time behavior. The mid-semester report was submitted on November 13. Both models moved to llama.cpp, PyTorch was removed, and the API, launcher and frontend were integrated. The setup command, rewrite jobs, progress reporting, cancellation and fixes identified by the first review were also in place.

### Milestone 4 — December 5, 2026

**Status: Completed.** The team completed all work accumulated for Milestone 3 and added source links, labeling on send and the conversation interface. It wrote and selected the three rewrite style prompts, added paragraph layout and heading recovery, and implemented refusal of control-token prompts. The API/model integration, Doxygen site, setup command and progress and cancellation behavior were complete. The team completed the poster on December 4 and the final memory fix and loopback, log and storage privacy check on December 5.

### Milestone 5 — December 18, 2026

**Status: In progress.** The final implementation, evidence and report accumulated through Milestones 1–4 are being finalized. The final presentation was completed on December 8, and remaining work includes final report submission, repository handoff and confirmation of sponsor acceptance or remaining limitations.

## Run locally

Setup needs [uv](https://docs.astral.sh/uv/), [Node.js](https://nodejs.org/) with npm, and the internet once. From this folder, run:

```bash
python3 run.py setup
```

It installs the model service, the API, and the frontend, and downloads the two pinned model files (296 MiB and 2.55 GiB). It stops at the first step that fails and names it. Where it finds `nvidia-smi`, it installs the CUDA 13.2 build of llama.cpp; elsewhere it compiles llama.cpp for the CPU, which needs CMake and a C++ compiler, as Setup in [`modelService/README.md`](modelService/README.md) explains. Run it again after pulling a change to a `uv.lock` or to `package-lock.json`.

Then start the whole app from this folder with:

```bash
python3 run.py
```

On Windows, use `python` in place of `python3`. The launcher starts the model service on `127.0.0.1:8000`, the API on `127.0.0.1:8001`, and Vite on `127.0.0.1:5173`, wires their URLs together, prefixes their logs, and stops all three when you press Ctrl+C. The first model start can take a while. A policy sent before the launcher says that the model service, API, and frontend are listening waits in the conversation, which says which of them it waits for, and is labeled once they are up.

Override any port with an environment variable:

```bash
MODEL_SERVICE_PORT=8100 API_PORT=8101 FRONTEND_PORT=5174 python3 run.py
```

## Repository

Generated source and API documentation is published to
[GitHub Pages](https://dadelarsen.github.io/UNO-Privacy-Capstone/) by the
repository workflow after Pages is configured to use GitHub Actions. Its
Doxygen configuration and local build instructions are in [`doxygen/`](doxygen/).

| Path | Contents |
| --- | --- |
| [docs/](docs/) | The [requirements](docs/Requirements-Document.md): goal model, functional and nonfunctional requirements, wireframes, object model, and the analyses that choose the models. The draft of Chapter 2 of the final report. |
| [api/](api/) | The localhost-only FastAPI layer the browser calls: uploads, classifications, summaries, and cancellation. Calls `modelService/`. Has its own setup. |
| [modelService/](modelService/) | The localhost-only Python service that classifies a policy and returns one category per sentence. Reuses the benchmark's pinned models. Has its own setup. |
| [privacy-research/](privacy-research/) | The model benchmark (`pbench`): run conditions, datasets, tracked run records, and results. Has its own setup. |

[INDEX.md](INDEX.md) maps every folder and file.
