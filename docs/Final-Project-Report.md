# Privacy Policy Reader

**UNO Privacy Capstone — Final Project Report**

*A local-first web application that labels privacy-policy sentences and rewrites selected passages in plain language while keeping policy text on the user's computer.*

**Team:** UNO Privacy Capstone  
**Team members:** Dade Larsen, Tim Pippin, Ethan McGee, and Nathan Johnson  
**Sponsor:** Professor Alfredo Perez, Capstone course instructor  
**Report date:** December 3, 2026

> **Before submission:** Replace or resolve every **[TEAM ACTION]** marker. These identify facts, screenshots, meeting records, journals, client communications, and acceptance evidence that are not in the repository and should be supplied or confirmed by the team.

**[TEAM ACTION: Confirm the official team name, sponsor title, and course name/number; the draft uses the repository/project name and generic course wording.]**

Report prepared in partial fulfillment of the Computer Science Capstone Project.

## Table of Contents

1. [Introduction](#1-introduction)
   1. [Motivation](#11-motivation)
   2. [Similar Applications](#12-similar-applications)
   3. [Theoretical Foundations of the Project](#13-theoretical-foundations-of-the-project)
   4. [Software Engineering Challenges](#14-software-engineering-challenges)
   5. [System Context](#15-system-context)
2. [Requirements](#2-requirements)
   1. [Goals](#21-goals)
   2. [Functional Requirements](#22-functional-requirements)
   3. [Wireframes](#23-wireframes)
   4. [Object Model](#24-object-model)
   5. [Nonfunctional Requirements](#25-nonfunctional-requirements)
   6. [Analysis Requirements](#26-analysis-requirements)
   7. [External System Interfaces](#27-external-system-interfaces)
   8. [Requirements Not Implemented](#28-requirements-not-implemented)
3. [Architecture and Design](#3-architecture-and-design)
   1. [Overview](#31-overview)
   2. [Logical Decomposition View](#32-logical-decomposition-view)
   3. [Technology Stack](#33-technology-stack)
   4. [Deployment View](#34-deployment-view)
   5. [Development View](#35-development-view)
   6. [Data View](#36-data-view)
   7. [Concurrency View](#37-concurrency-view)
   8. [Execution Flow View](#38-execution-flow-view)
   9. [Screenshots](#39-screenshots)
   10. [Summary of Design Changes](#310-summary-of-design-changes)
   11. [Design Modularity and Extensibility](#311-design-modularity-and-extensibility)
4. [Implementation](#4-implementation)
   1. [Directory Structure](#41-directory-structure)
   2. [Technical Issues Encountered](#42-technical-issues-encountered)
   3. [User-Reported Bugs](#43-user-reported-bugs)
5. [Testing](#5-testing)
   1. [Test Plan](#51-test-plan)
   2. [Obtaining Realistic Test Data](#52-obtaining-realistic-test-data)
   3. [Tests Conducted](#53-tests-conducted)
   4. [Test Results](#54-test-results)
   5. [Automated Test Outputs](#55-automated-test-outputs)
   6. [Tests Not Conducted](#56-tests-not-conducted)
6. [Summary](#6-summary)
   1. [Summary of Project Organization](#61-summary-of-project-organization)
   2. [Outcome of Risks](#62-outcome-of-risks)
   3. [Milestone Summary](#63-milestone-summary)
   4. [Lessons Learned](#64-lessons-learned)
   5. [Future Extensions](#65-future-extensions)
7. [Local and Global Impacts](#7-local-and-global-impacts)
8. [Appendix](#8-appendix)
   1. [Relevant URLs](#81-relevant-urls)
   2. [Setup/build/installation/deployment Instructions](#82-setupbuildinstallationdeployment-instructions)
   3. [Team Meeting Notes](#83-team-meeting-notes)
   4. [Individual Journals](#84-individual-journals)
   5. [Transcripts of Client Communication](#85-transcripts-of-client-communication)
9. [References](#references)

# 1. Introduction

## 1.1 Motivation

Privacy policies are the main channel through which companies explain what they do with personal data, yet they are long, legalistic, and rarely read. McDonald and Cranor (2008) estimated that reading every privacy policy a typical Internet user encounters in a year would take hundreds of hours. The practical result is that people consent to practices they do not understand: which data is collected, who receives it, how long it is kept, and what choices they have.

Several kinds of tools try to close that gap. Research systems such as Polisis classify policy text and present privacy icons or answer questions (Harkous et al., 2018); browser extensions such as PrivacyCheck summarize a policy into risk levels (Zaeem et al., 2018); and crowdsourced projects such as ToS;DR rate terms and policies by hand (ToS;DR, n.d.). Most of them depend on a server, a network connection, or human curation. General-purpose chat assistants can produce a fluent summary, but the user must upload the policy to a cloud service and has no reliable way to check the summary against the source.

This project starts from a different constraint: **the policy should never leave the user's computer**. Privacy policies can reveal what apps a person uses, what health or financial services they rely on, their location, and their household situation. Uploading that text to a third party creates exactly the kind of trust and confidentiality problem the document is supposed to address. A local tool also works on a plane, in a library, or on a locked-down machine, and it does not require an account, a subscription, or a network connection after setup.

The project is a capstone for Professor Alfredo Perez and rebuilds the classify-and-rewrite tool from the parent thesis so that it runs on an ordinary laptop. The app must do two things well:

1. **Classify** every sentence of a pasted policy into one of ten privacy-practice categories, then let the reader highlight and filter those categories.
2. **Rewrite** a selected passage, or the whole policy, in one of three styles—**Paraphrase**, **Simplify for Kids**, and **Simplify for Adults**—without dropping conditions, numbers, or hedges such as *may*, *only*, *except*, and *knowingly*.

The engineering motivation is therefore as important as the privacy motivation. A useful version must fit in 8–12 GB of total memory on a computer with no dedicated GPU, start quickly, stay responsive, and produce output faithful enough that a reader is not misled. Choosing and evaluating models under those constraints is the core of the work; packaging the app as an installer was explicitly deprioritized with the client so that the team could spend its time on model quality.

## 1.2 Similar Applications

The table compares the closest existing tools. The last column is the gap this project targets.

| Tool | What it does | How this project differs |
| --- | --- | --- |
| **Polisis / PriBot** (Harkous et al., 2018) | A deep-learning framework that annotates policy segments with high-level and fine-grained privacy classes, draws privacy icons, and answers free-form questions. Research prototype with web and browser-extension front ends. | Polisis runs models server-side and does not rewrite text into plain language. This project runs on the user's machine, classifies each sentence into the thesis's ten categories, and links every rewrite back to its source sentences. |
| **PrivacyCheck** (Zaeem et al., 2018) | A browser extension that uses data-mining models to answer ten privacy questions and show red/yellow/green risk icons; later versions add GDPR questions and competitor comparison. | PrivacyCheck sends processed policy text to a server, summarizes at the policy level, and does not offer sentence-level highlighting or rewriting. This project is offline, sentence-level, and rewrite-oriented. |
| **ToS;DR** (ToS;DR, n.d.) | A crowdsourced project that breaks terms of service and privacy policies into small points, attaches evidence, and assigns a class from A (best) to E (worst). | ToS;DR depends on human curators and grades policies rather than explaining their sentences. This project automates the reading aid and keeps the original text visible beside every result. |
| **The parent thesis tool** | The direct precursor: a classify-and-rewrite interface with the same ten categories and the four actions that inspired this app's three rewrite styles. | The thesis tool assumed larger models and did not target a low-memory, offline laptop. This project rebuilds the pipeline around small local models and evaluates the trade-offs explicitly. |
| **General LLM assistants** (ChatGPT, Copilot, Gemini, etc.) | Produce fluent summaries or explanations of pasted text. | They require uploading the policy, give no guaranteed source-sentence traceability, can change meaning without warning, and do not work offline. |
| **Commercial privacy-compliance platforms** (e.g., OneTrust, TrustArc, Transcend) | Organizational tools for policy management, consent, data mapping, and compliance reporting. | They are built for companies and compliance teams, are cloud-based, and do not give an individual reader a local, sentence-level explanation with plain-language rewrites. |

The closest competitor is the parent thesis itself. The contribution here is not a new taxonomy; it is a **local implementation and an evidence-based model choice** for hardware that ordinary users actually own, plus an interface that keeps the source text and the generated rewrite side by side so the reader can verify the result.

## 1.3 Theoretical Foundations of the Project

**Privacy-policy annotation and taxonomy.** The ten categories come from the OPP-115 corpus and its annotation scheme (Wilson et al., 2016). OPP-115 labels sentences from website privacy policies with practices such as first-party collection and use, third-party sharing, user choice, data security, and retention. The project maps OPP-115's twelve labels onto ten categories, including an **Other** category for introductions, scope statements, contact information, and practices outside the nine substantive categories. The APPSI-139 corpus provides a second, independent source of app-policy sentences annotated by legal experts (Zhu et al., 2026). Using two corpora matters because a model tuned on website policies can behave differently on app policies; the project treats APPSI-139 as the main test of transfer.

**Sentence classification with frozen embeddings.** The leading classifier is a linear head on top of sentence embeddings from EmbeddingGemma 2 (Google DeepMind, n.d.). Sentence embeddings turn a sentence into a fixed-length vector; a logistic-regression head learned on labeled sentences then predicts a category. This is a form of transfer learning: the large embedding model is frozen, and only a small, cheap classifier is trained. It follows the sentence-transformers approach (Reimers & Gurevych, 2019) and the broader Transformer stack (Wolf et al., 2020). Class weighting and **prior shift** adjust the head for the category mix of the target corpus, since a classifier trained on a balanced sample otherwise over-predicts rare categories on real policies. McNemar's test (McNemar, 1947) is used to decide whether small accuracy differences between two classifiers are beyond chance.

**Quantized local inference.** Generative rewriters are too large to run at full precision on an 8–12 GB laptop. The project uses 4-bit NF4 quantization (Dettmers et al., 2023) through bitsandbytes and Accelerate, and parameter-efficient adapters through PEFT where relevant (Mangrulkar et al., 2022). Quantization trades a small amount of accuracy and some memory overhead for a large reduction in model size, which is what makes a 4-billion-parameter rewriter plausible on the target hardware.

**Faithfulness and readability.** A rewrite is not a summary. The project treats it as a meaning-preserving transformation: facts, conditions, exceptions, numbers, named parties, negations, and hedges must survive. Readability is measured with Flesch–Kincaid grade level (Kincaid et al., 1975), and copying is measured with the copied-run length used by Grusky et al. (2018). Because automatic word checks cannot tell whether a promise survived, the evaluation also uses a blind AI judge and per-passage key-point checklists; the judge must quote the rewrite for every problem it reports. This combines automatic checks, which are cheap enough to run in the app, with a slower semantic review.

**Requirements and evaluation foundations.** The goal model follows i* strategic rationale modeling (Yu, 1995) and is drawn with piStar (Pimentel & Castro, n.d.). Nonfunctional requirements use Goal–Question–Metric analysis (Basili et al., 1994), and priorities use MoSCoW (Clegg & Barker, 1994). Privacy by design (Cavoukian, 2009) motivates local processing, data minimization, and the absence of telemetry. Accessibility targets WCAG 2.2 AA (W3C, 2023), including keyboard operation and never relying on color alone.

The project therefore sits at the intersection of privacy usability, applied natural language processing, and resource-constrained software engineering: a taxonomy and annotation literature supplies the labels, embedding and quantization techniques supply the models, and empirical evaluation supplies the evidence that the result is accurate, faithful, and fast enough to use.

## 1.4 Software Engineering Challenges

**Model quality under a hard memory ceiling.** The target is an 8–12 GB laptop with no dedicated GPU. A prompted 14-billion-parameter classifier exceeds that budget and is slower than a compact embedding model. The selected EmbeddingGemma 2 classifier is much smaller, but its results depend on the fit, category mix, and transfer from website-policy training data to application-policy text. Model choice therefore depends on measured evidence, not parameter count alone.

**Faithfulness is hard to measure and easy to get wrong.** A fluent rewrite can still change a policy promise by dropping a qualifier such as *may* or *knowingly*. The team compared automatic word-level checks with blind key-fact judgments; neither alone proves meaning was preserved. Checklist review, suitable acceptance thresholds, and user/client review remain important.

**Reproducibility.** Model behavior changes with library versions, quantization and inference backends. The research project uses pinned conditions, model revisions, prompts, datasets, fitted-head hashes and recorded runs. Comparisons must retain that provenance; results from different runtimes or samples are not directly interchangeable.

**Offline setup and distribution.** The app must not download or send policy text at runtime. Model artifacts are fetched once during setup and loaded locally. A missing artifact must be reported rather than silently triggering a network request. Model and dataset licensing also constrain redistribution, so setup downloads models from their original sources rather than bundling weights in this repository.

**Hardware heterogeneity.** The service selects a GPU or CPU condition according to the available llama.cpp backend; GPU vendors and memory sizes vary. CPU inference is supported, but performance and memory on the intended 8–12 GB no-dedicated-GPU target are not yet established. A development desktop result is not a substitute for testing the target tier.

**Integration and alignment.** The browser, API and model service are separate processes. The final application passes exact sentence offsets and taxonomy information through the API so highlighting and source links refer to the unchanged policy. CORS, error handling, expiry, generation jobs, progress and cancellation must remain consistent across the interfaces.

**Evaluation data and annotation cost.** Privacy categories can overlap, and the datasets differ in their definition and distribution of `Other`. The classifier evaluation uses accepted labels and multiple samples, but corpus limitations remain. Rewrite evaluation requires passages with numbers, conditions and exceptions; an AI judge and its checklists need human scrutiny.

**Scope and project constraints.** The project has four student developers and one semester. The sponsor prioritized model work over packaging. Consequently, the delivered product runs from the repository after setup; it does not include an installer, account system, cloud sync, PDF import or free-form policy chat. The main remaining risks are target-hardware qualification, human review of rewrite quality, offline/privacy acceptance, accessibility, and sponsor sign-off.

## 1.5 System Context

The system is designed as a **single-user, single-machine local web application**. A browser presents the interface; a local API coordinates policy and job state; a local model service runs inference. The three services communicate over loopback. Model files are stored locally after one-time setup. The policy and generated results are held in memory and are not intended to leave the machine.

```text
+------------------------------ User's computer -------------------------------+
| Browser / React + Vite     -> Frontend API / FastAPI -> Model service         |
| 127.0.0.1:5173                127.0.0.1:8001          127.0.0.1:8000          |
|                                                           |                   |
|                                                local model files + taxonomy   |
|                                                prompts + fitted head          |
|                                                                               |
| Policy, labels, jobs and rewrites are held in browser/API memory.              |
+-------------------------------------------------------------------------------+

No cloud inference or remote account is part of the application runtime.
```

### Subject Facet

The subject is a consumer privacy policy and the practices it describes. The application represents a policy as its original text plus sentence spans with stable IDs and exact offsets. A span may have a single category label. Rewrites and extractive summaries refer to the sentence IDs that supplied their text. The application helps readers locate and understand statements; it does not decide whether a policy is lawful, perform a complete compliance audit, or replace the original policy.

### Usage Facet

The primary user is a person trying to understand a policy without assumed legal or technical expertise. The sponsor reviews whether the output is accurate and useful; the development team maintains the application and its model evaluation.

A typical session is:

1. Paste a policy into the composer or select a UTF-8 `.txt` file, then send it.
2. The application classifies its sentences and displays the original text with category labels and counts.
3. Select sentences individually, select a range, or select sentences by category.
4. Request an extractive category summary or choose Paraphrase, Simplify for Kids, or Simplify for Adults.
5. Follow section progress, cancel if necessary, and inspect the source-linked result; copy a rewrite if desired.

The application is intended for one reader at a time in a desktop browser. Accessibility and readability are requirements, but a formal accessibility audit and user-comprehension study are not documented as completed.

### IT Facet

| Component | Technology / location | Responsibility |
| --- | --- | --- |
| Browser UI | React 19 + TypeScript + Vite, `127.0.0.1:5173` by default | Policy composition, category display and selection, summaries and rewrites. |
| Frontend API | FastAPI + Pydantic, `127.0.0.1:8001` | Policy and job lifecycle, validation, stable browser-facing contract. |
| Model service | FastAPI + llama.cpp, `127.0.0.1:8000` | Sentence splitting, taxonomy, classification and local rewriting. |
| Model/research assets | Local GGUF model files, fitted head, conditions and prompts | Pinned inference and reproducible model evaluation. |

The model service reuses the `privacy_bench` package from `privacy-research/`. The selected condition files and prompts identify the model behavior; the API does not expose a remote inference route. Setup requires an internet connection to install dependencies and fetch model files, while offline use after setup is the intended behavior. Network-blocked acceptance has not been recorded.

### Development Facet

The project is developed by Dade Larsen, Tim Pippin, Ethan McGee and Nathan Johnson with Professor Alfredo Perez as sponsor. The repository contains four main development areas:

- `privacy-research/`: benchmark code, frozen data, conditions, fits, prompts and evaluation reports.
- `modelService/`: local inference service and its tests; depends on `privacy-research/` by path.
- `api/`: frontend-facing API, policy/job store, generation orchestration and tests.
- `frontend/`: React/TypeScript browser application.

`run.py` sets up and launches the local processes. Dependencies and model conditions are pinned. The recorded software tests are run locally; a continuous-integration test workflow and individual task ownership are not established by the available repository evidence.

### Legal/Ethical Facet

**Privacy and data minimization.** The design binds services to loopback and keeps policy/result state in memory with expiry; it has no account, telemetry or cloud inference. This architecture reduces remote exposure but does not by itself prove that every host-level network interaction is absent. A blocked-network run and independent network/log review remain unverified.

**Accuracy and the risk of misleading a reader.** A wrong label or rewrite may cause a reader to misunderstand a retention period, exception, recipient or limitation. The application keeps source text visible and links results back to source sentences, but these safeguards cannot ensure correctness. The tool should be presented as a reading aid, not legal advice. Rewrite judgments include known contradictions and omissions, and some client-approved quality thresholds remain open.

**Intellectual property and licenses.** Model weights and research datasets have their own licensing and attribution terms. Models are obtained from their original sources during setup rather than redistributed in this repository. Before a public release or redistribution, the team should verify each model, dataset and dependency license against the intended use.

**Accessibility and equity.** Local inference can help readers who do not want to upload a policy, but large downloads, technical setup, hardware requirements and English-only support limit access. Keyboard support, contrast, screen-reader use and readability require validation; a formal accessibility audit is not recorded.

**Research ethics.** No controlled reader study is documented. Any study involving outside participants should be designed with the sponsor and reviewed for required institutional approval before recruitment. Rewrite evaluation relies on an AI judge, so its checklist and findings need human review before they are treated as final.

# 2. Requirements

## 2.1 Goals

### 2.1.1 Goal Model

Figure 1 is the strategic rationale (SR) model for four actors: the user, the client, the app, and the development team. Dependums D1–D8 carry the dependencies between actors. The model is drawn with piStar from `docs/requirements-figures/goal-model-pistar.txt`; the exported SVG is `goal-model.svg`, and the PNG used in this report is `goal-model.png`.

![Figure 1: SR goal model](requirements-figures/goal-model.svg)

*Figure 1. SR goal model for the Privacy Policy Reader.*

The main trade-offs sit inside the app. For classification, a small embedding model with a fitted head (T6a) is fast and small, while a prompted large language model (T6b) is at most a few points more accurate at many times the time and memory. For rewriting, AirLLM layer streaming (T7b) proved far too slow for interactive use; the delivered app uses Qwen3.5-4B GGUF with style-specific prompts (T7a). The client asked the team to prioritize choosing models that work (G9) over packaging, so the delivered app runs from the repository as a local web app after a one-time setup (G10, NFR-08).

### 2.1.2 Goal Descriptions

IDs: **A** actor, **G** goal, **Q** quality, **T** task, **R** resource, **D** dependum.

**Actors**

| ID | Actor | Description |
| --- | --- | --- |
| A1 | User | Someone trying to understand a privacy policy. No legal or technical background is assumed. |
| A2 | Client | Dr. Alfredo J. Perez. Directs the functional requirements and judges whether the output is accurate and useful. |
| A3 | Development team | Ethan McGee, Dade Larsen, Tim Pippin, and Nathan Johnson. |
| A4 | Privacy Policy Reader | The app: a local web app that runs entirely on the user's computer. |

**A1 User**

| ID | Element | Description |
| --- | --- | --- |
| G1 | Policy understood | The user knows what the policy says about their data: what is collected, who gets it, how long it is kept, and what choices they have. |
| G2 | Practices located | The user can find the sentences about a practice without reading the whole policy. |
| G3 | Wording made clearer | The user gets hard passages in plainer language. |
| Q1 | Policy stays private | Nothing the user pastes leaves their computer. |
| Q2 | Easy to read | Rewrites are easier to read than the source. |
| T1 | Paste policy text | Paste the policy into the app. |
| T2 | Highlight and filter categories | Turn on category highlighting and narrow it to the categories of interest. |
| T3 | Request a rewrite | Ask the app to rewrite a passage or the whole policy. |
| T4 | Pick a rewrite style | Choose Paraphrase, Simplify for Kids, or Simplify for Adults. |
| T4a | Paraphrase | Restate the passage in clearer, neutral wording with about the same detail. |
| T4b | Simplify for Kids | Restate the passage so a younger reader can follow it. |
| T4c | Simplify for Adults | Restate the passage in plain language for a reader without a legal background. |

**A4 Privacy Policy Reader**

| ID | Element | Description |
| --- | --- | --- |
| G4 | Categories shown | Every sentence has a category, and the app can highlight it. |
| G5 | Rewrite shown | A rewrite appears next to the passage it came from. |
| Q3 | Accurate categories | Labels match what a careful reviewer would accept. |
| Q4 | Faithful rewrites | Rewrites keep the source's facts, conditions, numbers, and hedges and add nothing. |
| Q5 | Responsive | Results arrive quickly and the interface never freezes. |
| Q6 | Fits 8–12 GB memory | Runs on an ordinary laptop or desktop alongside other apps. |
| Q7 | Works offline | After a one-time setup, no internet connection is needed to start the app or use any feature. |
| T5 | Split text into sentences | Keep the original text unchanged and give each sentence a stable ID and position. |
| T6 | Classify sentences | Give each sentence one of the ten categories (R1). |
| T6a | Embedding model + fitted head | A small sentence-embedding model with a linear head trained on labeled sentences. The delivered classifier uses EmbeddingGemma 2 GGUF through llama.cpp; reported benchmark timing is about 0.01 s per sentence on GPU and 0.02 s on CPU, with approximately 0.6 GiB model memory. |
| T6b | Prompt a large LLM | Ask a chat model such as Qwen3-14B for the category. Similar accuracy, but 10–30× slower and 10–16 GiB. |
| T7 | Generate rewrite | Produce the requested rewrite with a local generative model. |
| T7a | Small LLM kept in memory | A local generative model selected for the delivered prototype: Qwen3.5-4B GGUF at 4-bit through llama.cpp, with a prompt for each rewrite style. Target-tier qualification remains open (AR-02). |
| T7b | Large LLM streamed with AirLLM | Load a larger model layer by layer from disk. Fits in little memory but measured far too slow (Section 2.8). |
| T8 | Link rewrite to source sentences | Each rewritten block records the sentences it came from, so the reader can check it. |
| T9 | Pick models that fit the hardware | Detect memory and GPU, then choose model profiles tested for that hardware. |
| R1 | Category taxonomy | The ten thesis categories, each with a one-sentence definition (FR-04). |
| R2 | Local model files | Model weights and tokenizers, pinned by commit and downloaded once during setup. |
| R3 | Labeled datasets | OPP-115 and APPSI-139 sentences with category labels. |

**A2 Client**

| ID | Element | Description |
| --- | --- | --- |
| G6 | Policies easier to understand | The research goal behind the original thesis. |
| G7 | Thesis tool works locally | The thesis's classify-and-rewrite tool, rebuilt to run on the user's own computer. |
| Q8 | Accurate, useful output | Categories and rewrites are correct and actually help readers. |
| Q9 | User privacy protected | Running locally keeps policies, and what they reveal about the user, private. |
| T10 | Set project direction | Answer scope questions and review results in client meetings. |

**A3 Development Team**

| ID | Element | Description |
| --- | --- | --- |
| G8 | App delivered | The app is built, tested, and handed to the client. |
| G9 | Models chosen for target hardware | Classifier and rewriter chosen on evidence for each hardware tier. |
| G10 | Local setup works | The app runs from the repository on the user's computer after one setup. |
| T11 | Benchmark classifiers | Compare candidate classifiers on accuracy, speed, and memory (AR-01). |
| T12 | Evaluate rewriters | Review candidate rewriters for faithfulness and readability (AR-02). |
| T13 | Test on varied hardware | Measure speed and memory on each hardware tier (NFR-03, NFR-04). |
| T14 | Script setup and launch | One setup step installs dependencies and downloads pinned models; one command starts the app. |
| T15 | Agree requirements with client | Settle open scope questions with the client. |

**Dependencies**

| ID | Dependum | Depender → dependee | Description |
| --- | --- | --- | --- |
| D1 | Policy text | App → User | The app needs the text to analyze. |
| D2 | Categories shown | User → App | The user relies on the app to label and highlight sentences. |
| D3 | Rewrite | User → App | The user relies on the app for rewrites. |
| D4 | Text stays on the computer | User → App | The user relies on the app not to send the policy anywhere. |
| D5 | Tested model profiles | App → Team | The app needs models tested for its hardware tier. |
| D6 | Local app delivered | Client → Team | The client relies on the team to deliver the app. |
| D7 | Evaluation results | Client → Team | The client relies on the team for evidence that the output is accurate and useful. |
| D8 | Requirement decisions | Team → Client | The team needs the client's decisions on open scope questions (FR-07, FR-11, FR-26). |

## 2.2 Functional Requirements

Each requirement is written as **ID [MoSCoW] user story**, followed by the detail needed to test it. Priorities follow MoSCoW: Must, Should, Could, Won't.

### 2.2.1 Entering a Policy

| ID | Priority | Requirement |
| --- | --- | --- |
| FR-01 | Must | As a user, so that I can understand a privacy policy, I want to paste its text into the app. *(G1, T1, T5)* |
| FR-02 | Could | As a user, so that I don't have to copy and paste, I want to open a `.txt` file. *(G1, T1)* |
| FR-03 | Could | As a user, so that I can try the app before I have a policy at hand, I want to load an example policy that comes with the app. *(G1)* |

**FR-01 detail.** The app keeps the pasted text exactly as entered, paragraph breaks included, and splits it into sentences. Every label and rewrite points back to that text by character offset. Editing the text clears the results that depended on the changed sentences. The service rejects text over 200,000 characters and text with no sentences.

**FR-02 detail.** Upload accepts UTF-8 `.txt` only. A non-`.txt` file returns HTTP 415; invalid UTF-8 returns 400. PDF, DOCX, and OCR are explicitly out of scope because extraction can lose headings, columns, and footnotes, changing meaning.

### 2.2.2 Categories

| ID | Priority | Requirement |
| --- | --- | --- |
| FR-04 | Must | As a user, so that I can find what the policy says about each practice, I want each sentence labeled with one of ten categories. *(G2, G4, T6, R1)* |
| FR-05 | Must | As a user, so that I can see at a glance which parts of the policy cover which practice, I want a **Highlight Categories** toggle that shades each sentence in its category's color, with a legend. *(G2, T2)* |
| FR-06 | Should | As a user, so that I can focus on one practice, I want to filter highlights by category and see how many sentences each category has. *(G2, T2)* |
| FR-07 | Could | As a user, so that an ambiguous sentence isn't forced into one category, I want it to show every category that clearly applies. *(G2, Q3, D8)* |
| FR-08 | Could | As a user, so that I can fix a label I think is wrong, I want to change a sentence's category. *(G2, Q3)* |

**FR-04 categories.** First Party Collection/Use; Third Party Sharing/Collection; User Choice/Control; Do Not Track; International and Specific Audiences; Data Security; Policy Change; Data Retention; User Access, Edit and Deletion; Other. Each has a one-sentence definition in `modelService/src/model_service/taxonomy.json`. The taxonomy is versioned (`opp115-10-other`, version 1) so results can be cached and compared across versions.

**FR-05 scenario.**

```gherkin
Scenario: Highlighting after analysis
  Given the BrightCart policy has been analyzed
  When I turn on Highlight Categories
  Then each sentence is shaded in its category's color with the category name beside it
  And no model runs again

Scenario: Highlighting before analysis
  Given the policy has not been analyzed
  Then the Highlight Categories toggle is disabled
```

**FR-06 detail.** With several categories checked, a sentence stays highlighted if it matches any of them. A count of zero means no sentence got that label, not that the policy says nothing about it. The legend continues to show every category's count even when a filter hides some sentences.

**FR-07 detail.** The first version shows one category per sentence, but the classifier should be able to return several later. Waiting on the client's decision. **FR-08 detail.** The change is stored as the user's correction, separate from the model's label, and retrains nothing.

### 2.2.3 Rewrites

| ID | Priority | Requirement |
| --- | --- | --- |
| FR-09 | Must | As a user, so that a passage is easier to follow, I want to **Paraphrase** it in clearer wording with the same detail. *(G3, T4a)* |
| FR-10 | Must | As a user, so that a younger reader can understand a passage, I want to **Simplify for Kids**. *(G3, T4b, Q2)* |
| FR-11 | Must | As a user, so that I can understand a passage without a legal background, I want to **Simplify for Adults**. *(G3, T4c, Q2, D8)* |
| FR-12 | Must | As a user, so that I can check a rewrite against what the policy actually says, I want it shown beside the original, with each part linked to the sentences it came from. *(G3, T8, Q4)* |
| FR-13 | Should | As a user, so that I can rewrite just the part I'm stuck on, I want rewrites to apply to my selection, or to the whole policy when nothing is selected, with the scope shown next to the buttons. *(G3, T3)* |
| FR-14 | Should | As a user, so that I can reuse or retry a rewrite, I want to copy it and regenerate it. *(G3)* |
| FR-15 | Could | As a user, so that I notice when a rewrite may have changed the meaning, I want it flagged when numbers, dates, named parties, or negations differ from the source. *(Q4)* |
| FR-16 | Could | As a user, so that I get the gist quickly, I want a short summary under each category, linked to the source sentences. *(G2, G3, Q4)* |

The three styles differ in audience and in what they must preserve:

| Action | Writes | Must keep |
| --- | --- | --- |
| Paraphrase | Clearer, neutral wording with about the same detail. Not a summary. | Defined terms, who does what, permissions, exceptions, numbers. |
| Simplify for Kids | Short sentences and everyday words, with brief explanations of needed terms. | Who collects what, why, who receives it, and what the reader can do. Important conditions stay even if the rewrite gets longer. |
| Simplify for Adults | Plain language, short paragraphs, and direct explanations of choices. | Deadlines, settings, contact routes, limits, and conditional promises. |

No rewrite may drop a condition or hedge to read more simply. From wireframe W4, sentence 7, *“We may retain account records for up to 30 days after you delete your account, except where a longer period is required by law,”* becomes *“After you delete your account, BrightCart may keep records about it for up to 30 days. If a law says they have to, they may keep them longer.”* The rewrite *“Your data is deleted within 30 days”* fails: it drops *may*, widens *account records*, and loses the exception. The thesis does not define an age range or reading level for Kids or Adults, and it describes Adults as aimed at older readers; reading targets will be set with the client and checked in AR-02.

**FR-12 scenario.**

```gherkin
Scenario: Simplify a selection
  Given the BrightCart policy is open
  And I have selected sentences 5–7
  When I press Simplify for Kids
  Then the rewrite appears beside the original text
  And each rewritten block links to its sources, "sentences 5–6" and "sentence 7"
  And the original text is unchanged

Scenario: Follow a source link
  Given a rewrite is shown
  When I click "Source: sentence 7"
  Then the original pane scrolls to sentence 7 and outlines it
```

**FR-13 detail.** A whole-policy rewrite goes section by section against the source; it never summarizes earlier summaries. If a selection refers to something outside it (*“these partners”*), the needed context is sent along with it. Rewrites do not wait for classification. **FR-15 detail.** These checks find rewrites worth a second look; passing them does not prove a rewrite is faithful. The delivered response warns about truncation or reasoning-tag output, but does not implement the specified number/date/party/negation comparison.

### 2.2.4 Progress and Cancelling

| ID | Priority | Requirement |
| --- | --- | --- |
| FR-17 | Must | As a user, so that I know a rewrite is still working, I want to see its progress. *(Q5)* |
| FR-18 | Should | As a user, so that I'm not stuck waiting on a rewrite I no longer need, I want to cancel it. *(Q5)* |

| Condition | Response |
| --- | --- |
| Rewrite requested | Show the current stage, such as "Loading rewriter" or "Rewriting section 2 of 5", until it finishes. |
| Cancel pressed | Stop starting new sections, keep finished ones, and say what was cancelled. |
| Model runs out of memory or fails | Keep finished results, say what failed, and suggest a shorter selection or a smaller model. |
| Model files missing or damaged | Name the files and point to the setup step. Never fall back to a download (NFR-01). |

Labeling is fast enough not to need progress or cancel (NFR-04).

### 2.2.5 Models and Settings

| ID | Priority | Requirement |
| --- | --- | --- |
| FR-19 | Should | As a user, so that the app runs well on my computer without my knowing about models, I want it to pick models that fit my hardware. *(T9, Q6, D5)* |
| FR-20 | Could | As a user, so that I can trade speed for quality, I want to choose among the supported models. *(Q3, Q4, Q5)* |
| FR-21 | Could | As a user, so that the text is comfortable to read, I want to change the text size and turn on high contrast. *(Q2)* |
| FR-22 | Could | As a user, so that I can come back to a policy later, I want to save it with its results on my computer, and delete what I've saved. *(Q1)* |

At launch the app checks memory, GPU, and free disk without running a test generation, then picks from the model profiles tested for that tier (NFR-03). Settings shows what it found and why a model is unavailable (W5). The thesis interface had a **Choose an LLM** menu; only models with a tested profile are offered (NFR-09, FR-26). History is off by default (NFR-02).

### 2.2.6 Not in This Version

| ID | Priority | Requirement |
| --- | --- | --- |
| FR-23 | Won't | Chat or follow-up questions about a policy. The proposal described a chat window; a reading workspace replaced it. |
| FR-24 | Won't | PDF or DOCX import, or OCR. Extraction can lose headings, columns, and footnotes, which changes meaning. |
| FR-25 | Won't | Policies in languages other than English. |
| FR-26 | Won't | Models the user downloads and adds. Every model needs testing for input and output format, memory, and accuracy first. Waiting on the client's decision (D8). |
| FR-27 | Won't | Accounts, cloud features, update checks, or telemetry (NFR-01). |

## 2.3 Wireframes

Every screen uses the BrightCart policy from the thesis mockup, extended with a retention sentence and a security sentence. Sentences 1–8 are shown; the rest of the 42-sentence policy is greeked. Labels and counts match across screens, and colors follow the thesis legend.

**W1. Thesis interface (starting point).** The parent thesis's UI: a category legend, the sentence and category list, the four actions, a paraphrase result, an LLM menu, and the policy input. The screens below keep the categories and the four actions but show the policy in place instead of as a list of "Sentence: … Category: …" lines.

![W1: Thesis interface](requirements-figures/W1-thesis-interface.png)

*Figure 2. W1, the parent thesis interface.*

**W2. Policy entered** *(FR-01, FR-04, FR-13)*. The pasted policy before analysis. Highlighting and counts stay disabled until Analyze Categories runs. The rewrite buttons work right away and apply to the whole policy.

![W2: Policy entered](requirements-figures/W2-policy-entered.png)

*Figure 3. W2, policy entered.*

**W3. Categories highlighted** *(FR-05, FR-06, FR-08)*. After analysis. Each sentence is shaded and named, and the legend shows counts and filters. Clicking sentence 7 opens the sentence inspector.

![W3: Categories highlighted](requirements-figures/W3-categories-highlighted.png)

*Figure 4. W3, categories highlighted.*

**W4. Rewrite beside the original** *(FR-10, FR-12, FR-14, FR-15)*. Simplify for Kids on sentences 5–7, with the category rail collapsed. Each block links to its source, and the check line is FR-15.

![W4: Rewrite beside the original](requirements-figures/W4-rewrite-beside-original.png)

*Figure 5. W4, rewrite beside the original.*

**W5. Settings** *(FR-19 to FR-22)*. Detected hardware, automatic model choice, reading settings, and history, which is off by default. Model names other than the classifier are placeholders.

![W5: Settings](requirements-figures/W5-settings.png)

*Figure 6. W5, settings.*

The wireframes establish information architecture and state transitions. The implemented React interface now follows the W2–W5 flow; screenshots of the final application are requested in Section 3.9.

## 2.4 Object Model

![Figure 7: Object model](report-figures/figure-7-object-model.svg)

*Figure 7. Object model.*

**Required entities.**

- **PrivacyPolicy**: the pasted text, kept unchanged.
- **Sentence**: a span of the policy with a stable ID and position.
- **Category**: one of the ten categories.
- **CategoryLabel**: a category a model gave a sentence. One per sentence for now; several if FR-07 is adopted. Zero until the policy is analyzed.
- **Rewrite**: the output of one rewrite action, tied to its source sentences.
- **RewriteStyle**: Paraphrase, Simplify for Kids, or Simplify for Adults.
- **ModelProfile**: a supported model and the hardware it was tested on. Records which model produced each label and rewrite.

**Optional entities.**

- **Section**: headings and paragraphs, for section-by-section rewrites of long policies (FR-13).
- **LabelCorrection**: the user's own category for a sentence (FR-08).
- **Organization**: who publishes the policy. Only a name for now.

The practices themselves (data collected, recipients, retention periods, user choices) appear only as categories on sentences. The app does not extract them as separate records. This keeps the model and the storage requirements small and avoids pretending to a structured legal analysis the app does not perform.

## 2.5 Nonfunctional Requirements

Measurable product qualities use GQM; the rest are narrative. Each requirement names the goals it serves.

**NFR-01 [Must] Works with no internet connection after setup.** *(Q7, D4, G7)*

Setup (NFR-08) needs the internet once, to install dependencies and download the pinned model files. After that, starting the app and every feature are intended to work with no network. The app is designed without accounts, update checks, or telemetry. Model libraries run in offline mode and load only from local folders, so a missing file is an error, never a download. **Acceptance criterion:** block networking after setup, then start the app, run classification, run all three rewrites, and restart; this end-to-end verification is still open.

**NFR-02 [Must] Policy text stays on the computer.** *(Q1, Q9, D4)*

Policies and results are processed on the user's computer. The current prototype keeps policy and result state in memory and has no persistent-history feature; any future history should require explicit user opt-in. Logs record timings and error codes, never policy text or prompts. The web interface and the Python processes listen on localhost only.

**NFR-03 [Must] Fits in an ordinary computer's memory.** *(Q6, T9)*

- **Goal:** Analyze the app's memory use to decide which computers it supports, with respect to peak memory, from the user's point of view, on desktops and laptops with 8–12 GB of total memory.
- **Questions:** How much memory does labeling take? How much does rewriting take? How much is left for the OS and other apps? Does the app hold GPU memory while idle?
- **Metrics:** peak RAM, and VRAM where a GPU is used, while labeling the 42-sentence sample and a long policy; the same while rewriting the longest allowed selection; available system memory during each run; GPU memory held while idle.
- **Targets (provisional):** 8–12 GB with no dedicated GPU supports every Must and Should feature, with the app's peak under 6 GiB; 2–4 GB supports labeling and highlighting (Could); 16 GB or more supports a larger rewriter (Could). Between requests the app releases GPU memory it does not need. In testing, holding 16 GiB on the display GPU lagged the Windows desktop; 8 and 12 GiB did not.

**NFR-04 [Should] Responsive.** *(Q5)*

- **Goal:** Analyze the app's response times to judge whether it is usable, with respect to waiting time, from the user's point of view, on 8–12 GB computers.
- **Questions:** How long does labeling a whole policy take? How long does a rewrite take? Does the interface stay usable while a rewrite runs? How quickly does Cancel take effect?
- **Metrics:** time from Analyze Categories to labels shown, with the classifier cold and loaded, for the 42-sentence sample and a long policy; seconds per sentence; time to the first rewrite text and to the finished rewrite, by selection length; input delay during a rewrite; time from Cancel to idle.
- **Targets (provisional, no dedicated GPU):** highlighting and filters update in under 0.1 s with no model call; the 42-sentence sample is labeled within 5 s once the classifier is loaded; Cancel takes effect within 2 s. Rewrite targets are set after AR-02.

**NFR-05 [Must] Accurate categories.** *(Q3, Q8)*

- **Goal:** Analyze the classifier to accept or reject it, with respect to label accuracy, from the client's and user's point of view, on policies it was not tuned on.
- **Questions:** How often does its label match one a reviewer accepts? How does it do on each category, including rare ones? Is it at least as good as the best small baseline?
- **Metrics:** accuracy against accepted labels on the APPSI-139 test half (natural category mix) and the 460-sentence balanced sample; macro accuracy, weighting each category equally; per-category accuracy; share of valid outputs.
- **Target:** no significant accuracy difference from `skythrone/privacy-model` on either sample (exact McNemar test, p > 0.05), with every output valid. The prior-shifted EmbeddingGemma 2 head meets this: 0.857 against privacy-model's 0.858 on the test half (p = 0.75), and 0.815 against 0.824 on the balanced sample (p = 0.74) when run on the CPU in fp32 (AR-01).

**NFR-06 [Must] Faithful, readable rewrites.** *(Q4, Q2, Q8)*

- **Goal:** Analyze rewrites to accept a rewriter and its prompts, with respect to faithfulness and readability, from the reader's and client's point of view, on policy passages with numbers, exceptions, negations, and permissions.
- **Questions:** Does the rewrite keep every fact and condition? Does it add anything the source does not say? Is it easier to read than the source for its audience?
- **Metrics:** per-rewrite reviewer counts of omitted facts or conditions, changed numbers, dates, or parties, lost negations or hedges, and unsupported additions; readability scores (such as Flesch–Kincaid grade) of the rewrite against the source; reviewer clarity ratings per audience.
- **Target:** no changed numbers, parties, or negations on the review set. The provisional Kids readability target is about US school grade 7–8; Adults has no agreed numeric target yet. The acceptable omission and addition rate still requires client agreement.

**NFR-07 [Should] Usable and accessible.** *(Q2)*

Category colors always appear with the category name, so nothing depends on color alone. Text and highlights meet WCAG 2.2 AA contrast, and every action works from the keyboard. Reading settings (FR-21) apply to every rewrite style; the Kids and Adults labels do not change font size.

**NFR-08 [Must] Sets up and runs from the repository.** *(G10, T14, Q7)*

The app is a local web app: a JavaScript/TypeScript interface opened in the browser and a Python process that runs the models. A documented setup step installs the dependencies and downloads the pinned model files, and one command then starts the app. No installer or executable is built (Section 2.8). Windows 10/11 (x64) is required; macOS (Apple Silicon) and Linux are Could.

**NFR-09 [Should] Models can be swapped.** *(G9, T9)*

Each supported model has a profile file: model and tokenizer revision, runtime versions, memory needed, and tested tiers. The taxonomy and rewrite prompts are versioned files. Swapping a model changes these files, not the UI. Results are cached by text, model, prompt, and taxonomy version, so switching views never reruns a model.

## 2.6 Analysis Requirements

These analyses selected the model and prompts used in the delivered prototype. Results are model-benchmark results, not claims that the full application meets every target on every computer. Detailed methods and caveats are in [classification.md](../privacy-research/docs/classification.md) and [rewriting-findings.md](../privacy-research/docs/rewriting-findings.md).

**AR-01 [Must] Choose the classifier.** *(G9, T11, Q3, Q5, Q6)*

- **Goal:** Select a sentence classifier using accuracy, speed, and memory evidence on unseen privacy-policy text.
- **Data and metrics:** OPP-115 and APPSI-139; accepted-label accuracy, macro metrics, per-category results, exact McNemar comparisons, inference time, memory, and valid outputs.
- **Outcome:** The app uses a linear classification head over EmbeddingGemma 2 sentence embeddings, run from a pinned GGUF model through llama.cpp. On the APPSI-139 test half, the prior-shifted head scored about 0.857–0.858 accuracy versus 0.858 for `privacy-model`; on the balanced sample it scored about 0.815–0.822 versus 0.824. These comparisons were not statistically significant in the reported runs. Embedding inference took about 0.01 seconds per sentence on the GPU and 0.02 seconds on the CPU in the reported desktop/MacBook measurements.
- **Remaining limitation:** The target 8–12 GB computer has not been measured. APPSI-139's accepted labels and category mix have known limitations, especially for `Other`; see the analysis report.

**AR-02 [Must] Choose the rewriter.** *(G9, T12, Q4, Q2)*

- **Goal:** Select local generation prompts and a model that balance faithfulness, readability, speed, and memory.
- **Data and metrics:** 40 sections from real policies (20 prompt-development passages and 20 held-out passages); blind key-fact judgments, potentially misleading outputs, readability, word checks, and speed.
- **Outcome:** The application uses Qwen3.5-4B in a 4-bit GGUF through llama.cpp. The three dedicated styles outperform the former summary prompt on full key-fact retention in the reported judge runs: Paraphrase 95–96%, Simplify for Adults 86–89%, and Simplify for Kids 81–85%, versus 62–71% for the summary prompt. Kids simplification measured approximately grade 7.5–7.6; Adults approximately grade 9.0–9.1. A separate layout step inserts paragraph breaks into Adults output without changing its words.
- **Remaining limitation:** A team member has not yet reviewed the judge's key-fact checklists; no model has been timed on a target-tier 8–12 GB machine; the acceptable omission/addition threshold and adult reading-level target require client confirmation. The held-out Kids set contained one contradicted fact.

**AR-04 [Could] Check that readers understand more.** *(G1, G6)*

- **Status:** Not conducted. An outside-participant study should be designed with the client and reviewed for any required institutional approval before recruitment.

**AR-03** (runtime and memory-strategy comparison) was dropped as a separate analysis. AirLLM was measured and found far too slow for interactive use; the project concentrated on model and prompt selection instead.

## 2.7 External System Interfaces

The runtime makes no calls to cloud inference services, does not require API keys, and listens on loopback interfaces. Its interfaces are the local browser-facing API, the model service, local libraries, and model/data files.

### 2.7.1 Local HTTP Interfaces

| Service | Routes | Role |
| --- | --- | --- |
| Model service (`127.0.0.1:8000`) | `GET /health`, `GET /categories`, `POST /analyze`, `POST /analyze/upload`, `POST /rewrite` | Loads pinned classifier and rewriter; returns sentence offsets, labels, categories, and rewrites. |
| Frontend API (`127.0.0.1:8001`) | `/api/v1/health`, `/api/v1/categories`, policy create/upload/read, classification, summaries, rewrites, jobs, cancellation, and results | Validates requests, keeps policy/job state in memory, and provides a stable typed contract to the browser. |
| Vite frontend (`127.0.0.1:5173`) | Web application | User-facing policy entry, selection, highlighting, summaries, rewrite controls, progress and results. |

The API accepts pasted text and UTF-8 `.txt` uploads, enforces a 200,000-character limit, and rejects unsupported formats. The frontend receives category taxonomy data from the service rather than maintaining a second category order. Every sentence has an ID and exact character offsets into the submitted policy. Summary and rewrite blocks include source sentence IDs.

### 2.7.2 Model Libraries and Artifacts

The model service reuses the `privacy_bench` package and its pinned conditions. It runs EmbeddingGemma 2 embeddings plus a fitted linear head for classification and Qwen3.5-4B GGUF for generation using llama.cpp. Each rewrite style has a dedicated prompt; Simplify for Adults also uses a separate paragraph-layout prompt. Conditions, prompts, model revisions, and fitted-head hashes are held in the local research tree. Setup downloads pinned artifacts once; request-time model downloads are disabled.

### 2.7.3 Data Formats and Privacy

- **Policy input:** pasted Unicode text or a UTF-8 `.txt` file.
- **Classification:** sentence text, IDs, offsets, heading status, label and optional scores, plus taxonomy identity and category counts.
- **Summary:** extractive blocks quoting at most two classified sentences per category, with source IDs.
- **Rewrite:** generated text and style/model metadata, source sentence IDs, and warnings for truncated or reasoning-tag output.
- **Runtime storage:** policies, jobs, and results are held in API memory with a one-hour idle expiry; they are not persisted to disk. The browser keeps the conversation in memory. Model files and evaluation datasets are local setup/development artifacts, not policy text.

The API and model service bind only to loopback addresses. The project documentation states that text is not logged or sent remotely. Offline/network-blocked end-to-end verification remains open (Section 5.6).

## 2.8 Requirements Not Implemented

The final implementation delivers policy entry, `.txt` upload, sentence classification, category counts/highlighting/filtering and selection, source-linked extractive summaries, three source-linked rewrite styles, section progress, and cancellation between sections. The following requirements or targets remain incomplete, intentionally excluded, or unverified:

| Requirement / target | Final status | Reason or remaining work |
| --- | --- | --- |
| Built-in example policy (FR-03) | Not implemented | Users can paste text or upload `.txt`; no example-policy action is documented in the delivered interface. |
| Multiple acceptable labels per sentence and user corrections | Not implemented | Current contract returns one model label per sentence. Confirm with the client whether multi-label output or correction controls remain in scope. |
| Automatic model choice by RAM tier (FR-19) | Partial | The model service selects a GPU or CPU condition from backend support, but does not select profiles by available RAM or qualify the 2–4 GB / 8–12 GB tiers. |
| Side-by-side rewrite display (FR-12) | Partial | Rewrites are separate conversation replies with source links, rather than a dedicated simultaneous side-by-side source/result pane. |
| Context expansion for selected rewrites (FR-13) | Not implemented in the UI | The frontend sends the selected sentence IDs; it does not automatically add surrounding context. The API can accept explicit context sentence IDs. |
| Persistent history, user-selectable models, and reading settings | Not implemented | Runtime policy/results are intentionally memory-only; these were lower-priority optional features. |
| Regenerating a rewrite, free-form policy questions, non-English policies, PDF/DOCX import, and user-added models | Out of scope for this version | The reader supports fixed actions and UTF-8 text input; these features need separate requirements and evaluation. |
| Rewrite before classification and loading-stage progress | Not implemented as specified | The API requires classification before a rewrite; progress reports rewrite sections but does not expose a distinct model-loading stage. |
| Full acceptance on target hardware | Not verified | The 8–12 GB no-dedicated-GPU target and lower-memory tier have not been tested end to end. |
| FR-15 rewrite-difference flags | Not implemented | The UI/API surfaces generation warnings such as truncation, but does not compare numbers, dates, named parties or negations against the source. |
| NFR-06 acceptance thresholds | Partially evaluated | Benchmark judges and readability measures exist, but human review and client-approved omission/addition thresholds are missing. |
| Accessibility and cross-browser acceptance | Not verified | No recorded WCAG audit, screen-reader walkthrough, or supported-browser acceptance run is in the repository. |
| Reader-understanding study (AR-04) | Not conducted | Needs an agreed study protocol and any required approval before recruiting participants. |
| Offline/privacy acceptance | Not verified end to end | Architecture is local-only and model files are predownloaded, but a recorded blocked-network run and network observation are still needed. |
| Installer / packaged executable | Intentionally not built | The sponsor prioritized model work; setup and launch are provided from the repository instead. |

**[TEAM ACTION: Confirm with the sponsor which listed gaps are accepted as final scope and add any additional unmet requirement, decision, or reason.]**

# 3. Architecture and Design

## 3.1 Overview

The delivered system is a local web application composed of three processes: a React browser interface, a FastAPI API that manages policies and asynchronous jobs, and a FastAPI model service that runs local inference. The browser talks only to the API; the API calls the model service over loopback. `run.py` starts and supervises all three. No cloud backend or remote inference is part of the runtime.

```text
User
  |
  v
React 19 + TypeScript + Vite (127.0.0.1:5173)
  | HTTP / JSON
  v
Frontend API — FastAPI (127.0.0.1:8001)
  | HTTP / JSON
  v
Model service — FastAPI + llama.cpp (127.0.0.1:8000)
  | local files and in-process benchmark adapters
  +--> EmbeddingGemma 2 GGUF + fitted linear head (classification)
  +--> Qwen3.5-4B GGUF + style prompts (rewriting)
```

*Figure 8. High-level architecture and local trust boundary.*

The user pastes or uploads a policy. The model service splits it into sentence spans while retaining exact offsets, classifies sentences, and exposes the taxonomy. The API stores only the state needed for the current conversation in memory. It creates extractive summaries from already-classified sentences and rewrites policy sections by invoking the local model service. The browser renders the source text, categories, selections, progress, and source-linked results.

The main design principles are locality and data minimization, traceability to exact source spans, reproducible model configuration, bounded section-by-section generation, and visible errors. The model service is configured to bind to loopback and to load cached artifacts rather than downloading them during requests. A missing model is reported as an error with setup guidance.

## 3.2 Logical Decomposition View

| Layer | Main components | Responsibility |
| --- | --- | --- |
| Presentation | `frontend/src/App.tsx`, `Composer`, `ClassifiedReply`, `CategoryRail`, `Thread`, `RewriteReply`, `SourceLinks` | Policy entry, conversation UI, category filtering/selection, source navigation, rewrite progress and display. |
| Frontend API client | `frontend/src/api.ts` | Typed HTTP requests and API error handling. |
| Application/API | `api/src/api_service/app.py`, `schemas.py`, `client.py`, `store.py`, `generation.py` | Validation, API contract, in-memory policy/job state, summary and rewrite job orchestration. |
| Model service | `modelService/src/model_service/app.py`, `sentences.py`, `classifier.py`, `rewriter.py`, `taxonomy.py`, `settings.py` | Sentence splitting, taxonomy, classifier and rewriter lifecycle, inference endpoints and local device selection. |
| Benchmark/domain | `privacy-research/src/privacy_bench/` | Reproducible conditions, model adapters, datasets, scoring, comparisons and prompt evaluation. |
| Local artifacts | `privacy-research/conditions/`, model cache, fit files and prompts | Pinned model conditions and weights, prompt versions, and benchmark evidence. |

The API uses Pydantic schemas to keep browser requests and responses explicit. Model selection and prompt identity are returned as metadata. The front end consumes source offsets and category data from the services so it does not independently re-split policy text or assign a second category ordering.

## 3.3 Technology Stack

| Area | Technology | Use |
| --- | --- | --- |
| Frontend | React 19, TypeScript, Vite 8 | Local browser application and production asset build. |
| API services | Python 3.12, FastAPI, Pydantic, Uvicorn, httpx | Local JSON APIs and typed validation; API-to-model-service client. |
| Inference | llama.cpp / `llama-cpp-python`, NumPy and fitted head artifacts | Local GGUF embedding, classification and generation. |
| Research/evaluation | `privacy_bench`, pytest, frozen OPP-115/APPSI-139 data and policy passages | Model comparison, prompt testing and automated regression tests. |
| Environment/setup | `uv`, npm, `run.py` | Reproducible dependency setup, model downloads, and three-process launch. |
| Version control and docs | Git, Markdown, Doxygen | Source history, project documentation, generated code/API documentation. |

Pinned dependency lock files and model-condition files support repeatability. GPU execution depends on the available llama.cpp backend; the service also has a CPU condition. The benchmark results must be interpreted with their model, runtime, device, and sample provenance, not as universal performance guarantees.

## 3.4 Deployment View

The deployed prototype runs entirely on one user-controlled computer. `python run.py setup` installs the model service and API dependencies, installs the frontend packages, and downloads the pinned model files while online. The launcher then binds the model service, API, and Vite development server to loopback ports 8000, 8001, and 5173 by default. Port environment variables can override those defaults.

The launcher checks ports, waits for service URLs to respond, prefixes subprocess logs, and terminates its child processes on Ctrl+C. GPU-capable setup uses the CUDA-enabled llama.cpp dependency where `nvidia-smi` is available; CPU setup compiles the CPU backend and requires CMake and a C++ compiler. Setup needs internet access; normal inference is intended to use local model files only.

No installer or hosted service is delivered. The supported target (Windows 10/11 x64) and optional Linux/macOS paths are documented, but only the development and benchmark environments described in Section 5 have been exercised. The target tier remains unverified.

```text
One computer
+-- Browser: Vite / React (127.0.0.1:5173)
+-- Frontend API: FastAPI (127.0.0.1:8001)
+-- Model service: FastAPI + llama.cpp (127.0.0.1:8000)
+-- Local cache: classifier and rewriter GGUF files
+-- Repository: taxonomy, prompts, model conditions and fitted head
```

*Figure 9. Single-machine deployment view.*

## 3.5 Development View

The repository separates user interface, API orchestration, inference, and model research:

```text
api/                 Browser-facing API and policy/job state
  src/api_service/   Routes, schemas, API client, store, generation jobs
  tests/             API contract tests
frontend/            React + TypeScript + Vite interface
  src/               Conversation, composer, category, source and rewrite views
modelService/        Local inference service
  src/model_service/ Classifier, rewriter, sentence splitter, taxonomy, settings
  tests/             Service, offsets, inference adapters and configuration tests
privacy-research/    Reproducible model benchmark and evaluation assets
  conditions/        Pinned model/runtime/prompt conditions
  data/              Frozen corpora, gold labels and samples
  docs/              Classification and rewriting reports
  src/privacy_bench/ Benchmark core, adapters, tasks, scoring and reporting
run.py               Repository-level setup and three-process launcher
```

The frontend communicates through its typed client. The API depends on the model service through a dedicated HTTP client, not direct model imports. The model service and benchmark reuse shared conditions and model adapters to reduce drift between benchmarked and deployed inference. Each subproject has its own dependency manifest and lock file.

## 3.6 Data View

| Data | Location and lifetime | Privacy / integrity treatment |
| --- | --- | --- |
| Pasted/uploaded policy | Browser memory and API in-memory store; one-hour idle expiry, also lost on service restart | Not written to disk by the API; service binds to loopback; policy text is not included in logs. |
| Sentence spans and classification | In-memory API result and browser view | IDs, offsets and category labels refer to the unchanged submitted policy. |
| Summary and rewrite results | In-memory job/result state and browser conversation | Each block stores source sentence IDs; model and prompt metadata are returned. |
| Models, taxonomy, prompts and fitted weights | Local model cache and tracked research/configuration files | Conditions pin revisions and fit hashes; setup downloads models before offline use. |
| Evaluation datasets and outputs | `privacy-research/data/` and `privacy-research/results/` | Development/evaluation assets; not used as user-policy storage. |

The API keeps policy/job state in memory with a configurable one-hour default time-to-live and does not persist policy contents. The front end clears its conversation on reset and tracks expiry. The research project stores public/frozen benchmark material and generated evaluation records separately from runtime policy state.

## 3.7 Concurrency View

The model services perform CPU/GPU inference while the frontend API keeps long-running summary and rewrite work out of the request/response path. A generation request returns a job identifier; the browser polls job status and progress. Rewrite jobs are divided into bounded sections, return completed sections as they become available, and preserve completed work if a later section fails or is cancelled.

Cancellation is cooperative between sections. A model generation already in progress is not interrupted mid-kernel; after cancellation, that section's output is discarded and no subsequent section is started. The frontend queues rewrite actions so it presents one active model job at a time. This favors a single-user local experience and bounded memory over multi-user throughput.

The model service preloads the classifier, loads the rewriter when a rewrite is requested, and manages the classifier/rewriter lifecycle so only one large model is resident at a time. Its idle-release timeout defaults to 300 seconds; this reduces persistent memory use but may add model-load latency to a later request.

## 3.8 Execution Flow View

### 3.8.1 Startup

1. The user completes one-time dependency and model setup with `python run.py setup`.
2. `python run.py` validates default ports and starts the model service, API, and Vite frontend.
3. The model service selects a device condition, loads the local classifier, and reports health and model identity. The rewriter loads on demand using the condition and prompt for the selected style.
4. The browser requests categories and waits for API/model-service readiness before classification is available.

### 3.8.2 Policy Entry and Classification

1. The user pastes text or opens a UTF-8 `.txt` file; the text is sent to the API.
2. The API stores a policy handle and enforces the character limit.
3. The model service splits the policy into sentences/headings while preserving offsets and classifies each eligible sentence.
4. The API adds taxonomy identity and per-category counts, then returns typed classification data.
5. The browser renders the original policy with category highlighting, category counts, and sentence selection. Selecting categories or sentence ranges does not change the stored source text.

### 3.8.3 Summary and Rewrite

A summary job quotes up to two already-classified sentences per selected category; it does not call a generative model. A rewrite job selects the requested sentences or full policy, divides content into sections around 2,000 characters, and sends each section and selected style to the local model service. Headings are retained for display but excluded from generation. Each rewrite is returned with its source sentence IDs, model/prompt identity and applicable warnings. Simplify for Adults receives a separate paragraph-layout pass that changes breaks, not wording.

### 3.8.4 Progress, Cancellation, and Errors

The API returns job status, section-level progress and completed results. The browser polls for updates. Cancellation stops work between sections and keeps completed sections. Invalid uploads, empty or overlong policies, service outages, unsupported generation input, model output warnings and failures are surfaced through explicit API errors or result warnings; an incomplete generation is not treated as a successful complete rewrite.

![Figure 10: Analyze sequence](report-figures/figure-10-analyze-sequence.png)

*Figure 10. Analysis sequence design view.*

![Figure 11: Rewrite sequence](report-figures/figure-11-rewrite-sequence.png)

*Figure 11. Sectioned rewrite sequence design view.*

**[TEAM ACTION: Review these existing design sequence figures against the final implementation and replace them if they no longer describe the delivered flow.]**

## 3.9 Screenshots

The mid-semester report did not include final application screenshots. Insert current captures that show the actual implementation rather than wireframes:

- **[TEAM ACTION: Add Screenshot 1 — policy entered and classified, with category list/counts visible.]**
- **[TEAM ACTION: Add Screenshot 2 — selected category/sentences and source-linked summary or rewrite.]**
- **[TEAM ACTION: Add Screenshot 3 — rewrite progress/cancellation or completed rewrite with source links.]**

Use non-sensitive sample policy text. Add captions and identify the browser/device used; do not capture real user policies or personal data.

## 3.10 Summary of Design Changes

| Earlier plan | Delivered design | Why it changed |
| --- | --- | --- |
| One installer and bundled runtime per platform | Repository setup plus a root launcher | Sponsor prioritized model evaluation and did not require a packaged installer. |
| AirLLM layer streaming for all models | llama.cpp with pinned GGUF classifier and rewriter | AirLLM was far too slow for interactive use. |
| Large prompted classifier | EmbeddingGemma 2 embeddings plus fitted linear head | Similar benchmark accuracy at much lower measured time and memory. |
| One UI-to-model-service connection | Browser → frontend API → model service | A stable typed contract separates policy/job state from model inference. |
| Summary-only generation path | Extractive category summaries plus three dedicated rewrite styles | Extractive summaries preserve exact source sentences; separate prompts address different reading goals. |
| One whole-policy generation request | Sectioned jobs with source IDs, progress and cooperative cancellation | Keeps generation bounded and makes completed sections traceable. |
| Hard-coded labels and sample interface | Runtime taxonomy and wired API-backed workflow | Avoids category-order drift and supports actual policy analysis. |
| Model output without source mapping | Source sentence IDs on summary and rewrite blocks | Enables readers to check generated wording against the policy. |

## 3.11 Design Modularity and Extensibility

Model identities, device conditions, prompts, taxonomy, API schemas and UI components are separated. A new model or prompt can be benchmarked and pinned in conditions before changing the service defaults. The browser API remains independent of model-specific loading. The same source-ID contract can support additional output views, while a taxonomy change must version the taxonomy and reevaluate the fitted classifier.

Possible extensions include reader corrections, persistent history with explicit consent, PDF/DOCX extraction, configurable reading settings, additional languages and model profiles for lower-memory devices. Each would need privacy review, model licensing checks where applicable, and tests for traceability and meaning preservation. The current application does not claim legal advice or a compliance determination.

# 4. Implementation

## 4.1 Directory Structure

The repository layout is summarized in Section 3.5. The principal executable entry points are:

- `run.py`: setup and launch orchestration for all local processes.
- `frontend/src/main.tsx`: React application entry point.
- `api/src/api_service/__main__.py`: frontend-facing API process.
- `modelService/src/model_service/__main__.py`: model service process.
- `privacy-research/src/privacy_bench/cli.py`: research and benchmark command-line interface.

## 4.2 Technical Issues Encountered

| Issue | Resolution / current status | Remaining implication |
| --- | --- | --- |
| AirLLM layer streaming took about 394 seconds for 32 tokens on an RTX 4090 | Replaced the primary inference runtime with llama.cpp and pinned GGUF artifacts. | AirLLM is not part of the delivered runtime. |
| Classifier model memory and speed on ordinary machines | Selected EmbeddingGemma 2 GGUF plus a fitted linear head; CPU and GPU conditions share the classifier identity. | Target-tier memory/performance has not been measured. |
| Model labels and taxonomy order can diverge | Benchmark adapter maps fitted-head labels into the service taxonomy; taxonomy is served by the API. | Taxonomy changes still require versioning and model reevaluation. |
| Browser and API sentence boundaries could disagree | Service returns exact sentence offsets and the UI renders those spans rather than independently classifying a re-split copy. | Keep offsets as the source of truth in future UI changes. |
| Rewrites can omit qualifiers or strengthen a privacy promise | Added dedicated prompts for Paraphrase, Kids and Adults, blind key-fact judging and warnings for incomplete output. | Known mistakes remain; human review and client thresholds are required. |
| Prompting the model to format paragraphs reduced retained facts | Simplify for Adults uses a second layout-only pass that inserts paragraph breaks without changing words. | Paragraph quality and edge cases should remain part of regression review. |
| Long policies exceed comfortable model context and latency | API rewrites bounded sections, reports progress and preserves completed results on failure/cancel. | A single oversized sentence may still fail; target performance is not established. |
| Cancellation cannot interrupt generation already underway | Cancellation is cooperative between rewrite sections; the in-flight answer is discarded. | Explain this behavior in user-facing guidance and test it on supported hardware. |
| Setup differs across GPU and CPU systems | Root setup selects CUDA or CPU backend based on available NVIDIA tooling, installs dependencies and downloads pinned models. | CPU compilation prerequisites and clean-machine setup still need user acceptance testing. |
| Model outputs can contain control tokens or truncation/reasoning artifacts | Model service rejects control-token input and reports output status; API surfaces warnings/errors. | Team should confirm the UI presents every warning clearly. |

## 4.3 User-Reported Bugs

No user-reported bug log or client acceptance record is present in the repository at report preparation. This is not evidence that no bugs were reported.

**[TEAM ACTION: Confirm whether the sponsor or any test user reported defects. If yes, add date, reporter/role, steps, expected and actual behavior, severity, and resolution. If none were reported, state the period and who confirmed it.]**

# 5. Testing

## 5.1 Test Plan

Testing covers sentence parsing and offsets, API validation/contracts, UI build and lint, model-evaluation code, privacy behavior, performance, accessibility and acceptance. Automated component and browser-level checks would supplement the Python tests; manual review is necessary for model faithfulness and usability. A successful build or model benchmark alone does not demonstrate acceptance on target hardware.

| Objective | Evidence / method | Current coverage |
| --- | --- | --- |
| Preserve policy text and sentence offsets | Splitter and API tests; compare spans with submitted text | Automated service/API tests. |
| Enforce API and upload contract | Fake model-service integration, validation/status-code checks | Automated API tests. |
| Correct labels and taxonomy | Frozen dataset evaluation, category metrics and fitted-head mapping tests | Benchmark evidence and service tests. |
| Faithful/readable rewrites | Blind key-fact judge, numeric/limiting-word checks and readability measures | Model-research evaluation; no human checklist review yet. |
| Keep app local and private | Loopback configuration/code inspection; blocked-network and log review | End-to-end blocked-network verification not recorded. |
| Responsiveness and memory | Timings and peak memory on GPU/CPU and target-tier hardware | Existing desktop/MacBook model timings; target-tier measurements missing. |
| UI interaction and accessibility | Browser flow, keyboard, screen reader, contrast and zoom checks | Production build/lint only; formal UI/accessibility checks not recorded. |
| Setup and acceptance | Clean machine setup, sponsor walkthrough, supported-browser checks | Not recorded as completed. |

## 5.2 Obtaining Realistic Test Data

The classifier evaluation uses OPP-115 (10,717 website-policy sentences) and APPSI-139 (13,291 application-policy sentences). Frozen samples include a balanced pilot, an APPSI-139 balanced sample, random/natural-mix data, and a held-out test half. The data and mapping limitations, accepted labels, hashes, sampling process and scoring rules are documented in [classification.md](../privacy-research/docs/classification.md).

The rewrite evaluation uses 40 passages from distinct real application privacy policies: 20 used while developing prompts and 20 held out. The same passage sets and a blind judge support comparisons among candidate models and the three rewrite styles. The checklist-based evaluation does not replace human review, and its limitations are documented in [rewriting-findings.md](../privacy-research/docs/rewriting-findings.md).

No real policy submitted by an app user is included in the repository's runtime test data. API tests use fake model-service responses; unit tests do not require downloaded models or a GPU. **[TEAM ACTION: Confirm whether the final demonstration used any additional policy text and, if so, identify its public source or document consent and handling without including private text.]**

## 5.3 Tests Conducted

The following checks were run against the current repository on December 3, 2026. Python suites ran in each project's existing Python 3.12 virtual environment. No model was loaded for these unit/API suites.

| Check | Command | Result |
| --- | --- | --- |
| Model service tests | `cd modelService && .venv/bin/pytest -q` | **87 passed**, 1 Starlette/httpx deprecation warning, 3.25 s. |
| Frontend API tests | `cd api && .venv/bin/pytest -q` | **27 passed**, 1 Starlette/httpx deprecation warning, 1.03 s. |
| Model research tests | `cd privacy-research && .venv/bin/pytest -q` | **360 passed**, 18.34 s. |
| Frontend lint | `cd frontend && npm run lint` | **No findings.** |
| Frontend type-check and production build | `cd frontend && npm run build` | **Passed** (`tsc -b`; Vite transformed 36 modules and built assets in 255 ms). |

These are repository-level software checks. They do not prove model quality, target-tier performance, a successful clean-machine setup, offline operation, accessibility, or sponsor acceptance.

## 5.4 Test Results

### 5.4.1 Automated Software Tests

The passing model-service suite exercises API response shapes, sentence boundaries/offsets, settings/device choice, taxonomy and classifier/rewriter adapters. The API suite exercises upload validation, text limits, expiry, classification-first ordering, summaries, rewrite section assignment, progress, cancellation, partial failure and model-service errors. The research suite covers benchmark core, classification and rewrite scoring, model conditions, report generation and judgment validation. Frontend type checking, linting and production bundling passed.

The model-service and API suites each emitted one deprecation warning concerning Starlette's `TestClient` integration with httpx; the research suite emitted none. The warnings did not fail the tests. **[TEAM ACTION: If the dependency warning is resolved before submission, rerun these commands and update the recorded counts/date.]**

### 5.4.2 Classifier Evaluation (Research Benchmark, Not End-to-End App Test)

The selected EmbeddingGemma 2 + linear-head classifier is near the `privacy-model` baseline on the APPSI-139 natural-mix test half (about 0.857–0.858 accuracy versus 0.858) and slightly lower on the balanced sample (about 0.815–0.822 versus 0.824). Reported paired tests were not statistically significant. The app runs a compact GGUF embedding model with llama.cpp; reported model timings are about 0.01 seconds per sentence on GPU and 0.02 seconds on CPU in desktop/MacBook measurements.

These figures are derived from frozen benchmark runs, not measured through the final application on an 8–12 GB target laptop. APPSI-139 has sparse or absent coverage for some categories and its `Other` definition differs from OPP-115; aggregate accuracy therefore does not guarantee balanced performance or reader understanding.

### 5.4.3 Rewriter Evaluation (Research Benchmark, Not End-to-End App Test)

In blind judging on 40 passages, the selected Qwen3.5-4B 4-bit model with style-specific prompts kept more key facts fully than the former summary prompt: Paraphrase 95–96%, Simplify for Adults 86–89%, Simplify for Kids 81–85%, versus 62–71%. Readability scores for Kids were approximately grades 7.5 and 7.6 across the two passage groups; Adults approximately grades 9.1 and 9.0. The held-out Kids set contained one contradicted key fact. The study also found that some limiting words and conditions can still be lost, and simple word checks do not reliably capture meaning.

The style evaluation used a single AI judge; the key-fact checklists have not received team-member review. The reported generation timing was collected on desktop hardware, not the target 8–12 GB machine. These results support the model choice but do not establish the NFR-06 release threshold.

### 5.4.4 Application Performance Evidence

The API documentation reports a page-level run of a 40,628-character public privacy statement on a desktop with an RTX 4090 and Ryzen 9 7950X3D: 309 sentences classified in about 4.1–4.3 seconds on GPU and 7.0 seconds on CPU. One GPU rewrite run used 24 sections and took about 21 seconds; a CPU run took about 4 minutes 48 seconds. A page-level cancellation returned the interface to idle in about 0.2–0.3 seconds, while generation itself completes or is discarded at section boundaries. These are one/few-run development measurements, not controlled target-hardware qualification.

## 5.5 Automated Test Outputs

Reproduce the recorded checks from the repository root with:

```bash
(cd modelService && .venv/bin/pytest -q)
(cd api && .venv/bin/pytest -q)
(cd privacy-research && .venv/bin/pytest -q)
(cd frontend && npm run lint && npm run build)
```

Recorded results: model service **87 passed**; API **27 passed**; research **360 passed**; frontend lint had no findings; TypeScript check and Vite production build succeeded. The model-service and API suites each reported one Starlette/httpx deprecation warning. The generated frontend bundle contained 36 transformed modules; JavaScript output was about 253.66 kB (79.12 kB gzip) and CSS about 17.28 kB (4.52 kB gzip).

The commands above use the repository's existing virtual environments. For a clean installation, follow the setup instructions in Section 8.2 and rerun the documented project test commands.

## 5.6 Tests Not Conducted

The following verification is not evidenced by the repository or the test run recorded for this report:

- End-to-end browser tests against the real model service, including paste/upload, selection, filters, source navigation, all rewrite styles and failure states.
- A blocked-network run demonstrating startup and all features after model setup, plus independent observation of outbound connections and logs.
- Peak RAM/VRAM, idle memory release, latency and responsiveness on the 8–12 GB no-dedicated-GPU target and 2–4 GB tier.
- Clean-machine installation on supported Windows versions and acceptance on Chrome, Edge and Firefox.
- Human review of rewrite judging checklists, client-approved faithfulness/readability thresholds, and a sponsor acceptance walkthrough.
- WCAG contrast, keyboard-only, screen-reader, zoom and other accessibility checks.
- A controlled reader study (AR-04); any required institutional approval has not been documented.
- A team-confirmed user-reported bug log and issue disposition.

**[TEAM ACTION: Update this list if any of these activities were completed after the available evidence. Attach dates, environment, test steps, outcome, and any exceptions.]**

# 6. Summary

The team delivered a local-first privacy-policy reader that combines sentence-level categorization, source-linked category summaries, and three plain-language rewrite styles. The implementation uses a React/TypeScript frontend, a typed FastAPI orchestration API, and a separate local model service. Model research selected EmbeddingGemma 2 with a fitted linear head for classification and Qwen3.5-4B GGUF with style-specific prompts for rewriting. The test suites, frontend lint, type-check and production build passed in the recorded run.

The project met its central implementation objective: the user can inspect categorized policy text and request source-linked rewrites without sending the policy to a cloud inference service. The result remains a prototype rather than a fully qualified release: the target hardware has not been evaluated end to end, offline/privacy behavior lacks a recorded network-blocked acceptance run, rewrite quality still has known failure modes, and formal user/accessibility/client acceptance remains to be documented.

## 6.1 Summary of Project Organization

The repository divides work into the browser frontend, API, model service and model-research project. The team comprises Dade Larsen, Tim Pippin, Ethan McGee and Nathan Johnson, with Professor Alfredo Perez as sponsor. The source history and repository structure demonstrate coordinated implementation, but they do not establish individual responsibilities or meeting cadence.

**[TEAM ACTION: Add each member's primary contributions, collaboration workflow, meeting cadence, and sponsor-review process. Confirm the sponsor/course wording on the cover.]**

## 6.2 Outcome of Risks

| Risk | Outcome |
| --- | --- |
| Policy disclosure to a remote service | Runtime architecture is loopback-only and uses local inference; blocked-network verification is still needed before claiming end-to-end offline acceptance. |
| Classification quality too low for small hardware | A compact classifier was selected with benchmark accuracy close to the baseline; target-tier performance and some category weaknesses remain open. |
| Rewrites change legal meaning | Style prompts and blind evaluation improved measured key-fact retention, but omitted/contradicted details remain possible and human/client validation is incomplete. |
| Model exceeds available memory or responds too slowly | llama.cpp and 4-bit generation reduce resource needs; no final measurements exist on the 8–12 GB target. CPU rewrite is substantially slower than GPU rewrite in the recorded desktop measurements. |
| Long policy exceeds model context or request timeout | Rewrite sections are bounded, progress is reported, and completed sections survive cancellation/failure; an overlong individual sentence or prolonged CPU work can still fail or be slow. |
| Model/runtime changes invalidate evaluation | Lock files, pinned conditions, prompt versions and benchmark provenance support reproducibility; changes still require reevaluation. |
| App fails during setup or service startup | Root launcher checks dependencies/ports and waits for process endpoints; clean-machine setup testing remains outstanding. |

## 6.3 Milestone Summary

| Milestone | Outcome | Evidence / remaining detail |
| --- | --- | --- |
| Requirements and system context | Documented | Requirements, goal model, wireframes, taxonomy and evaluation questions are in `docs/`. |
| Model and prompt research | Completed to prototype-selection level | Frozen benchmark data and reports in `privacy-research/`; target hardware and human review remain. |
| Local inference service | Implemented | API, classifier, sentence splitter, taxonomy, rewrite endpoint and tests in `modelService/`. |
| Frontend/API integration | Implemented | Browser-facing API, policy/job store, summaries, rewrite jobs and UI integration. |
| Local setup and launch | Implemented | `run.py setup` and `run.py`; clean supported-machine validation remains. |
| Final acceptance and handoff | Not evidenced | Sponsor sign-off, demonstration date, and any accepted limitations must be supplied by the team. |

**[TEAM ACTION: Add actual milestone dates and confirm statuses/acceptance events using the team's project schedule.]**

## 6.4 Lessons Learned

- A benchmarked model is not a finished product: UI, API contracts, source offsets, errors, jobs and privacy defaults require separate engineering and tests.
- Evaluation must focus on meaning, not only lexical overlap. Retaining numbers or limiting words does not guarantee that conditions and parties are represented correctly.
- Traceability is central to a trustworthy reading aid. Stable offsets and source sentence IDs let users compare generated text with the original.
- Runtime and model choice are coupled. Quantization, prompt design and inference backend affect memory, latency and output quality, so results must pin all of them.
- A local-only design reduces disclosure to a remote inference provider, but claims about privacy and offline use still need operational verification after setup.
- Accessibility, target-hardware testing and reader comprehension are distinct quality goals; passing software tests does not measure them.

## 6.5 Future Extensions

Prioritized next work is to test on the target 8–12 GB machine, complete blocked-network and clean-machine checks, obtain human review of rewrite checklists, agree acceptance thresholds with the sponsor, and complete a browser/accessibility walkthrough. After those release risks, possible extensions include multi-label classification, user corrections, configurable reading settings, optional encrypted/local history, richer policy import, a model-profile selector, more languages, and a controlled study of reader comprehension. Each extension should preserve source traceability and local privacy by default.

# 7. Local and Global Impacts

The intended local impact is to help an individual reader find and interpret privacy practices without first uploading the policy to a third party. Sentence highlighting can reduce the effort required to locate a practice, while source-linked rewrites give the reader a way to compare plain-language wording with the policy. The local-first architecture is also a privacy-by-design choice: policy text is processed on the user's computer, and the runtime does not rely on an account, advertising, or cloud inference.

The tool is an assistive reading aid, not legal advice and not a substitute for reading the original policy. A category may be wrong, and a rewrite may omit a condition or strengthen a promise. Users should be able to inspect the source and treat generated wording as fallible. This risk is particularly important for policies involving health, finances, children or other sensitive contexts.

At a broader level, the project demonstrates that useful NLP assistance can be developed with local models and reproducible evaluation rather than mandatory centralized processing. Its benefits are not yet measured with users, and access is constrained by model download size, compatible hardware, English-only input and the need for technical setup. Inference also uses local compute and energy; no environmental measurements were collected.

**[TEAM ACTION: Add any observed local/community impact, sponsor feedback, demo/user evidence, or course-required ethical/global-impact analysis. Do not claim user benefit as measured unless supported by study results.]**

# 8. Appendix

## 8.1 Relevant URLs

- Repository: https://github.com/dadeLarsen/UNO-Privacy-Capstone
- Generated project documentation: https://dadelarsen.github.io/UNO-Privacy-Capstone/ (availability depends on repository Pages configuration)
- Model research overview: `../privacy-research/README.md`
- Classification evaluation: `../privacy-research/docs/classification.md`
- Rewriting evaluation: `../privacy-research/docs/rewriting-findings.md`
- Sponsor/course material: **[TEAM ACTION: Add course site or other relevant project URLs, if permitted.]**

## 8.2 Setup/build/installation/deployment Instructions

The application is run from the repository; no installer is provided. One-time setup needs Python 3.12, `uv`, Node.js with npm, and internet access to install dependencies and download pinned models. CPU setup may also require CMake and a C++ compiler. From the repository root:

```bash
python3 run.py setup
python3 run.py
```

On Windows, use `python` if `python3` is not available. The launcher starts the model service at `127.0.0.1:8000`, the API at `127.0.0.1:8001`, and the frontend at `127.0.0.1:5173` by default; `MODEL_SERVICE_PORT`, `API_PORT`, and `FRONTEND_PORT` can override them. Press Ctrl+C to stop the processes. Setup and per-service details are in the root [README](../README.md), [modelService README](../modelService/README.md), and [API README](../api/README.md).

The recorded verification commands are listed in Section 5.5. **[TEAM ACTION: Confirm exact platform-specific setup instructions on a clean machine and add any course-required deployment/hand-off steps.]**

## 8.3 Team Meeting Notes

**[TEAM ACTION: Paste or link approved meeting notes with dates, attendees, decisions, action items and sponsor meetings. If notes are not available, state that explicitly rather than reconstructing them.]**

## 8.4 Individual Journals

### 8.4.1 Dade Larsen

**[TEAM ACTION: Paste the member's approved individual journal or link to its submitted location.]**

### 8.4.2 Tim Pippin

**[TEAM ACTION: Paste the member's approved individual journal or link to its submitted location.]**

### 8.4.3 Ethan McGee

**[TEAM ACTION: Paste the member's approved individual journal or link to its submitted location.]**

### 8.4.4 Nathan Johnson

**[TEAM ACTION: Paste the member's approved individual journal or link to its submitted location.]**

## 8.5 Transcripts of Client Communication

**[TEAM ACTION: Add approved, relevant sponsor/client communication transcripts or summaries with dates and context. Obtain permission where needed and remove personal or confidential material that should not appear in the report.]**

# References

Astral Software Inc. (n.d.). *uv documentation*. https://docs.astral.sh/uv/

Basili, V. R., Caldiera, G., & Rombach, H. D. (1994). The goal question metric approach. In *Encyclopedia of software engineering* (Vol. 2, pp. 528–532). John Wiley & Sons.

Cavoukian, A. (2009). *Privacy by design: The 7 foundational principles*. Information and Privacy Commissioner of Ontario. https://www.ipc.on.ca/wp-content/uploads/Resources/7foundationalprinciples.pdf

Clegg, D., & Barker, R. (1994). *Case method fast-track: A RAD approach*. Addison-Wesley.

Deque Systems. (n.d.). *axe-core* [Computer software]. https://github.com/dequelabs/axe-core

Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. *arXiv*. https://arxiv.org/abs/2305.14314

ggml-org. (n.d.). *llama.cpp* [Computer software]. GitHub. https://github.com/ggml-org/llama.cpp

Google. (n.d.). *Gemma terms of use*. https://ai.google.dev/gemma/terms

Google DeepMind. (n.d.). *EmbeddingGemma 2* [Model card]. Hugging Face. https://huggingface.co/google/embeddinggemma-2

Grusky, M., Naaman, M., & Artzi, Y. (2018). Newsroom: A dataset of 1.3 million summaries with diverse extractive strategies. In *Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies* (pp. 708–719). Association for Computational Linguistics. https://doi.org/10.18653/v1/N18-1065

Harkous, H., Fawaz, K., Lebret, R., Schaub, F., Shin, K. G., & Aberer, K. (2018). Polisis: Automated analysis and presentation of privacy policies using deep learning. In *Proceedings of the 27th USENIX Security Symposium* (pp. 531–548). USENIX Association.

Kincaid, J. P., Fishburne, R. P., Rogers, R. L., & Chissom, B. S. (1975). *Derivation of new readability formulas (Automated Readability Index, Fog Count and Flesch Reading Ease Formula) for Navy enlisted personnel* (Research Branch Report 8-75). Naval Technical Training Command.

Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., & Bossan, B. (2022). *PEFT: State-of-the-art parameter-efficient fine-tuning methods* [Computer software]. Hugging Face. https://github.com/huggingface/peft

McDonald, A. M., & Cranor, L. F. (2008). The cost of reading privacy policies. *I/S: A Journal of Law and Policy for the Information Society, 4*(3), 543–568.

McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153–157. https://doi.org/10.1007/BF02295996

Meta Open Source. (n.d.). *React documentation*. https://react.dev/

Microsoft. (n.d.). *Playwright documentation*. https://playwright.dev/

Microsoft. (n.d.). *TypeScript documentation*. https://www.typescriptlang.org/docs/

Oxc project. (n.d.). *Oxlint documentation*. https://oxc.rs/docs/guide/usage/linter

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., ... Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32* (pp. 8024–8035). Curran Associates.

Pimentel, J., & Castro, J. (n.d.). *piStar* [Computer software]. http://www.cin.ufpe.br/~jhcp/pistar/

pytest development team. (n.d.). *pytest documentation*. https://docs.pytest.org/

Qwen Team. (n.d.). *Qwen3-14B* [Model card]. Hugging Face. https://huggingface.co/Qwen/Qwen3-14B

Qwen Team. (n.d.). *Qwen3.5-4B* [Model card]. Hugging Face. https://huggingface.co/Qwen/Qwen3.5-4B

Ramírez, S. (n.d.). *FastAPI documentation*. https://fastapi.tiangolo.com/

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing* (pp. 3982–3992). Association for Computational Linguistics. https://doi.org/10.18653/v1/D19-1410

Skythrone. (n.d.). *privacy-model* [Model card]. Hugging Face. https://huggingface.co/skythrone/privacy-model

Testing Library contributors. (n.d.). *React Testing Library documentation*. https://testing-library.com/docs/react-testing-library/intro/

ToS;DR. (n.d.). *Terms of Service; Didn't Read: About*. https://tosdr.org/en/about

UNO Privacy Capstone team. (2026). [*Classification benchmark*](../privacy-research/docs/classification.md) [Project report].

UNO Privacy Capstone team. (2026). [*Choosing a rewriting model: what we found*](../privacy-research/docs/rewriting-findings.md) [Project report].

Unsloth AI. (n.d.). *Qwen3.5-4B-GGUF* [Model]. Hugging Face. https://huggingface.co/unsloth/Qwen3.5-4B-GGUF

Vite contributors. (n.d.). *Vite documentation*. https://vite.dev/

Vitest team. (n.d.). *Vitest documentation*. https://vitest.dev/

W3C. (2023). *Web Content Accessibility Guidelines (WCAG) 2.2*. https://www.w3.org/TR/WCAG22/

Wilson, S., Schaub, F., Dara, A. A., Liu, F., Cherivirala, S., Leon, P. G., Andersen, M. S., Zimmeck, S., Le, Q. V., Zimmerman, B., Hyman, J., Friedler, S., Sadeh, N., & Acquisti, A. (2016). The creation and analysis of a website privacy policy corpus. In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics* (Vol. 1, pp. 1330–1340). Association for Computational Linguistics. https://doi.org/10.18653/v1/P16-1126

Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., ... Rush, A. M. (2020). Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations* (pp. 38–45). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.emnlp-demos.6

Yu, E. S. K. (1995). *Modelling strategic relationships for process reengineering* [Doctoral dissertation, University of Toronto].

Zaeem, R. N., German, R. L., & Barber, K. S. (2018). PrivacyCheck: Automatic summarization of privacy policies using data mining. *ACM Transactions on Internet Technology, 18*(4), 1–18. https://doi.org/10.1145/3127519

Zhu, P., Sun, Q., Wen, L., Wang, Y., Cao, Y., Liu, J., Xiong, D., Liu, J., Wang, Z., & Ren, K. (2026). APPSI-139: A parallel corpus of English application privacy policy summarization and interpretation. In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics* (Vol. 1: Long Papers, pp. 3681–3706). Association for Computational Linguistics. https://doi.org/10.18653/v1/2026.acl-long.168
