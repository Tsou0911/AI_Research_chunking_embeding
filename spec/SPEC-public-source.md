# Spec: Public Source Readiness — V1

## Assumptions

1. V1 prepares the project for public source viewing and reuse; it does not create a GitHub repository or publish/push files.
2. Keep the existing MIT license.
3. Do not include the current `data/` contents in public source or release artifacts. Preserve local files in the developer workspace; the app may create fresh local data at runtime.
4. Do not include real `.env` files, API keys, user documents, generated notes, embeddings, graphs, or cache in public artifacts.
5. The project remains a Python 3.11/Streamlit application for source users. The no-Python portable package is specified separately in `SPEC-portable-windows.md`.

## Objective

Prepare the AI Research Knowledge Assistant source tree so anyone can inspect and reuse it under the existing MIT license without accidentally receiving user data or credentials. Public-facing documentation must distinguish local document processing from calls to the AI provider selected by the user.

User story: As a source-code visitor, I can understand what the project does, its prerequisites, how to run tests and the app from source, where local data is stored, and what information may be sent to an AI provider.

## Tech Stack

- Python 3.11
- Streamlit
- Dependencies declared in `requirements.txt`
- JSON/JSONL, NumPy, and local filesystem storage under `data/`
- Existing MIT license

## Commands

Run from the project directory in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The test command is the project's existing documented test command. These commands are for contributors running from source, not for portable-app users.

## Project Structure

```text
app.py                 Streamlit entry point
src/                   Application logic and UI modules
prompts/               LLM prompt templates
scripts/               Setup checks and demo preparation
tests/                 Automated tests
data/                  Local documents and generated application state; excluded from public artifacts
spec/                  Capability map and approved feature specifications
README.md              User and contributor setup, privacy, and project overview
LICENSE                MIT license
```

## Code Style

Follow the existing Python style: type hints for public functions, `pathlib.Path` for paths, small focused functions, and explicit error behavior.

```python
def data_dir() -> Path:
    return Path(os.getenv("RESEARCH_DEMO_DATA") or ROOT / "data")
```

Keep user-facing documentation in Vietnamese, matching the current README. Keep provider and configuration names consistent with the code.

## Testing Strategy

- Run the existing automated suite with `.\.venv\Scripts\python.exe -m pytest tests -q`.
- Review public-artifact exclusions to verify `.env`, current `data/` content, and generated state are not included.
- Review README and `.env.example` for accurate setup instructions, empty credential fields, and a clear notice that AI prompts/context are sent to the configured provider.
- Do not claim a public repository or release exists until an authorized publish action has completed.

No new test framework or dependency is required for this documentation and repository-readiness capability.

## Boundaries

- **Always:** Preserve the MIT license; keep real credentials and current data out of public artifacts; explain local storage and AI-provider data flow; preserve current local files while preparing public exclusions.
- **Ask first:** Changing the license; including any real or third-party PDF/sample data; creating a public remote, publishing, or pushing project contents; adding dependencies or CI configuration.
- **Never:** Commit API keys or personal documents; claim that local-only storage means no data leaves the device when a user invokes a remote AI provider; delete local user data as part of source cleanup.

## Success Criteria

1. The source tree clearly identifies the project license and how to set up, run, and test the source version.
2. Public-source instructions state that documents and generated state are stored locally, while prompts/context sent to remote AI providers leave the device.
3. `.env.example` contains placeholders only; real `.env` files and API keys are excluded from public artifacts.
4. No files currently under `data/` are included in a public-source archive or release artifact, and preparing the source does not delete the developer's local data.
5. The documented pytest command and source-run command match the project configuration.
6. No repository is created and no content is published or pushed without explicit user authorization.

## Out of Scope (Deferred)

- Building the Windows portable package — covered by `portable-windows`.
- Creating or publishing a GitHub repository or release — covered by `downloadable-release` and requires explicit authorization.
- Adding a new demo corpus; distribution rights have not been established.
- Hosted web or mobile application.

## Open Questions

- GitHub account/organization and repository name are not needed to prepare the source tree; they must be provided before creating or publishing a release.
