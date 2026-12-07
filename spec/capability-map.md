# Capability Map: Open-source and Windows Portable Release

| Module id | Responsibility | Depends on |
|---|---|---|
| `public-source` | Prepare the source repository for public viewing, including license and documentation checks and excluding user data, secrets, and unlicensed assets. | — |
| `portable-windows` | Package the Streamlit application for Windows so non-technical users can run it without Git, Python, Docker, or a terminal, with documents and user-provided credentials kept under the user's control. | — |
| `downloadable-release` | Provide a downloadable Windows portable package alongside the public source from a release page. | `public-source`, `portable-windows` |

Build order: `public-source` and `portable-windows` can proceed independently; `downloadable-release` follows both.

Assumption for V1: GitHub Releases is the download destination. Preparing release configuration and instructions does not authorize creating a public repository or publishing/pushing content.
