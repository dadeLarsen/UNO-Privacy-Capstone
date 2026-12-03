# Privacy Policy Reader — Code Documentation

This site is the generated API and source reference for the Privacy Policy
Reader. It covers the browser interface, the frontend-facing API, the local
model service, and the privacy-research benchmark, including their tests and
maintenance tools.

## Project components

- **Frontend** — React and TypeScript interface in `frontend/src/`.
- **API** — FastAPI service in `api/src/api_service/`.
- **Model service** — local classification and rewrite service in
  `modelService/src/model_service/`.
- **Privacy research** — benchmark library in
  `privacy-research/src/privacy_bench/`, with tools under
  `privacy-research/tools/`.
- **Launcher** — repository entry point in `run.py`.

Use the file and symbol indexes to browse the source reference. Python
docstrings and Doxygen/Javadoc-style comments are included where present;
undocumented declarations are also extracted so the reference covers the full
codebase.

## Call graphs

Call and caller graphs are shown on individual function and method
documentation pages when Doxygen can resolve their relationships. They do not
appear on this landing page. Open a function or method from the file or symbol
index and scroll to its **Call graph** or **Caller graph** section. For
example, see [ModelServiceClient](classapi__service_1_1client_1_1ModelServiceClient.html).

## Build locally

Install Doxygen and Graphviz, then run from the repository root:

```sh
cd doxygen
doxygen Doxyfile
```

The generated site is written to `doxygen/html/`; open `doxygen/html/index.html`
to browse it.

## Publish with GitHub Pages

The repository workflow builds this site on pushes to `main` and on manual
workflow runs, then deploys it to GitHub Pages. In the repository settings,
select **Settings → Pages → Build and deployment → Source: GitHub Actions**.
