# Spec: Downloadable GitHub Release — V1

## Objective

Provide a repeatable way to publish the Windows portable ZIP alongside the MIT-licensed source so non-technical users can download the application without cloning the repository.

## Release Contract

- GitHub Releases is the distribution page.
- A version tag triggers a Windows x64 build and attaches the portable ZIP to that release.
- The package must pass the portable app and bundled OCR smoke checks before it is uploaded.
- The release includes the source archive GitHub provides for the same tag.
- Release notes state Windows 10/11 x64 support, first-run model download, local document storage, and remote AI-provider data flow.
- No release is published until the repository owner intentionally creates/pushes a version tag.

## Tech Stack

- GitHub Actions on a Windows runner
- Python 3.11 x64 and the approved `portable-windows` build process
- Tesseract OCR 5.4.0.20240606 and pinned English/Vietnamese tessdata
- GitHub's built-in `GITHUB_TOKEN` with minimum `contents: write` permission for release assets

## Commands

Local validation:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts\build_portable.py --version 1.0.0 --tesseract-home "C:\Program Files\Tesseract-OCR"
.\.venv\Scripts\python.exe -m scripts.smoke_test_portable dist\AIResearchKnowledgeAssistant-1.0.0-win-x64.zip
```

Release trigger (only after the repository is configured and the build is validated):

```powershell
git tag v1.0.0
git push origin v1.0.0
```

Pushing a version tag is a public release action and must be done deliberately by the repository owner.

## Project Structure

```text
.github/workflows/         Release build and upload workflow
packaging/                 Portable build configuration
requirements-build.txt     Build-only dependencies
spec/                      Approved capability and module specs
README.md                  Download and release guidance
LICENSE                    MIT license
```

## Code Style

Keep workflow permissions least-privilege, use explicit Windows build/test steps, and fail the release job if packaging or smoke validation fails. Keep release instructions and artifact naming consistent with the portable package.

## Testing Strategy

- Validate workflow syntax and inspect the permission scope.
- Run the existing tests and Windows packaged smoke checks before uploading.
- Inspect the generated archive for user data, `.env`, credentials, and build-machine artifacts.
- Verify the workflow creates/uploads an asset only for a deliberate version-tag release.
- A GitHub release cannot be verified until a repository owner configures the remote and runs the workflow.

## Boundaries

- **Always:** Keep repository source and portable artifact aligned to the same tag; exclude user data and secrets; use a Windows x64 build; make release publication an explicit owner action.
- **Ask first:** Creating a public repository; pushing tags; publishing or editing a release; changing the license; adding third-party release actions or services.
- **Never:** Publish the current workspace `data/` contents or `.env`; claim that a public download link exists before a release is published; grant workflow permissions beyond what uploading the release requires.

## Success Criteria

1. A deliberate version tag triggers tests, a Windows build, bundled OCR validation, and packaged startup smoke checks.
2. A successful run attaches exactly the portable ZIP to the matching GitHub Release; a failed test/build uploads nothing.
3. GitHub's source archive and the ZIP correspond to the same tag.
4. The ZIP contains no current data, `.env`, API keys, or developer-only files.
5. README clearly distinguishes the source repository from the downloadable portable ZIP and documents the required user setup.
6. No repository is created and no release is published by this task.

## Out of Scope (Deferred)

- Creating/hosting the actual public repository or publishing an initial release.
- Signing the Windows executable or obtaining a code-signing certificate.
- Automatic update checks inside the application.
- macOS, Linux, ARM64, and Windows 32-bit assets.

## Open Questions

- GitHub owner/organization and repository name must be supplied by the owner before setting the final download URL or publishing.
