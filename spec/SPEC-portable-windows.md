# Spec: Windows Portable Application — V1

## Assumptions

1. V1 targets Windows 10/11 x64 only. Windows 32-bit and ARM64 are out of scope.
2. The distribution is a ZIP containing a self-contained one-folder application and a launcher. Users extract it and double-click the launcher; no Git, Python, Docker, or terminal is required.
3. Keep the existing Streamlit interface and run it as a local application, opening the user's browser to a loopback address.
4. Bundle Tesseract OCR and Vietnamese/English language data with the app.
5. Download the existing embedding model on first use when Internet is available; store it locally for subsequent use. README currently estimates the model at approximately 470 MB.
6. Users enter their own AI provider API key in the app after launching it. Do not include an API key in the package or persist a key entered in the UI.
7. Preserve user documents and generated state on the user's computer. Calls to a remote AI provider send the relevant prompt/context to that provider.
8. Do not include the current `data/` contents, `.env`, or credentials in the package.

## Objective

Deliver a Windows portable version of the AI Research Knowledge Assistant for non-technical users. A user can download one ZIP, extract it, start the app with a double-click, add documents, and use the existing features without setting up a programming environment.

User story: As a Windows desktop user, I can run the app locally, enter my own AI API key, add my documents, and use its existing research features without installing Python or developer tools.

## Tech Stack

- Existing Python 3.11 and Streamlit application
- PyInstaller one-folder build, distributed as a ZIP
- Existing `sentence-transformers` embedding model, downloaded on first use
- Bundled Tesseract OCR executable and Vietnamese/English language data
- Per-user writable data and model-cache directories

The official PyInstaller documentation says one-folder builds include the interpreter and dependencies, can be distributed as a ZIP, and require building on the target OS and word size. This supports the proposed Windows x64 one-folder package rather than a single-file bundle: https://pyinstaller.org/en/stable/operating-mode.html

The current application uses `sentence-transformers` and PyTorch for local embeddings. The PyTorch 2.7.0 Python 3.11 Windows wheel listed on PyPI is `win_amd64`; V1 therefore targets x64 rather than promising a 32-bit build: https://pypi.org/project/torch/2.7.0/#files

## Commands

Run from the project directory in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-build.txt
.\.venv\Scripts\python.exe scripts\build_portable.py --version 1.0.0 --tesseract-home "C:\Program Files\Tesseract-OCR"
.\.venv\Scripts\python.exe -m scripts.smoke_test_portable dist\AIResearchKnowledgeAssistant-1.0.0-win-x64.zip
.\.venv\Scripts\python.exe -m pytest tests -q
```

Tesseract must be installed locally with `eng` and `vie` language data before building. The release workflow stages pinned versions automatically.

End-user run steps:

1. Download and extract the ZIP to a writable folder.
2. Double-click `AIResearchKnowledgeAssistant.exe`.
3. Enter an API key in the app if using a provider that requires one.

## Project Structure

```text
app.py                       Existing Streamlit entry point
src/                         Existing app logic; portable data-path and launcher integration
packaging/portable.spec      PyInstaller build configuration
requirements-build.txt       Build-only packaging dependencies
scripts/                     Build and package validation helpers
tests/                       Existing tests plus focused launcher/data-path checks
data/                        Local developer/runtime data; never packaged
dist/                         Generated portable app folder and ZIP; not committed
```

The running app stores documents, chunks, embeddings, notes, graphs, and cache in a writable per-user application data directory, not beside the executable or inside PyInstaller's temporary extraction directory. The downloaded embedding model is also stored in a per-user cache.

## Code Style

Follow the existing Python conventions: type hints, `pathlib.Path`, small functions, and explicit error reporting. Keep launcher and path behavior in focused modules rather than embedding build logic in `app.py`.

```python
def data_dir() -> Path:
    return Path(os.getenv("RESEARCH_DEMO_DATA") or ROOT / "data")
```

In the packaged app, resolve the default data directory to a writable per-user path while preserving `RESEARCH_DEMO_DATA` as an explicit override.

## Testing Strategy

- Run the existing suite using `.\.venv\Scripts\python.exe -m pytest tests -q`.
- Test the launcher and packaged app on a clean Windows 10/11 x64 environment without Python, Git, Docker, or a terminal.
- Verify the first-run embedding download, local cache reuse, and actionable error behavior when the download fails.
- Verify OCR with bundled Vietnamese and English language data without an external Tesseract installation.
- Verify user documents and generated state are written outside the extracted package and persist after restart.
- Verify the server binds only to loopback, opens the local app in the browser, and reports startup failures instead of silently appearing to succeed.
- Verify keys entered in the UI are not written to logs, cache, or package files; verify that remote-provider use is clearly disclosed.
- Inspect the ZIP contents to confirm no `.env`, API key, current `data/` contents, or unrelated developer artifacts are included.

## Boundaries

- **Always:** Keep document processing and persistence on the user's computer; bind the local service only to loopback; make remote AI-provider data flow explicit; keep credentials and current data out of the package; bundle notices/licenses for redistributed dependencies and OCR data.
- **Ask first:** Changing the target OS/architecture; replacing the Streamlit UI; changing the embedding model; adding a cloud service; adding packaging dependencies beyond the approved build tool; changing how API keys are stored.
- **Never:** Include the developer's API key or user documents; expose the local Streamlit service to the network; imply that remote AI calls keep prompts/documents on-device; claim Win32 or ARM64 support without an independently tested build.

## Success Criteria

1. On a clean Windows 10/11 x64 machine with no Python, Git, or Docker installed, a user can extract the ZIP and start the application by double-clicking its launcher.
2. The launcher starts the Streamlit service on loopback and opens the app in the user's browser; it does not expose a network-accessible service.
3. PDF uploads and all generated application data persist under a writable per-user directory and remain after closing and reopening the app.
4. On first use, the app downloads the embedding model with visible progress and actionable failure messages; later use reuses the local model cache.
5. OCR works using bundled Tesseract and Vietnamese/English language data without requiring a separate OCR installation.
6. Users can enter provider credentials in the app; no credential is shipped or persisted from UI input. The UI explains that relevant content is sent to the chosen remote provider when that provider is used.
7. The ZIP contains no current project `data/` files, `.env`, API keys, or build-machine artifacts.
8. The existing automated suite passes, and the packaged smoke test passes on the target Windows environment.

## Out of Scope (Deferred)

- Windows 32-bit and ARM64 builds.
- macOS, Linux, browser-hosted, or mobile versions.
- Publishing a public repository or release; covered by `downloadable-release` and requires explicit authorization.
- Bundling an LLM; users configure their own remote provider or an optional compatible local endpoint.
- Shipping the embedding model inside the ZIP; first-run download is accepted for V1.

## Open Questions

- Exact GitHub repository owner/name and release URL are needed only for the `downloadable-release` capability.
- The final ZIP size and first-run model download time must be measured from a real Windows build; no size or duration threshold has been set.
