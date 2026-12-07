"""Storage and settings for the public web app."""
from dataclasses import replace
from tempfile import TemporaryDirectory

from .config import Settings
from .storage import Paths

HOSTED_PROVIDERS = ("groq", "gemini")
DOWNLOAD_URL = "https://github.com/Tsou0911/AI_Research_chunking_embeding/releases/latest"


class HostedSession:
    def __init__(self) -> None:
        self._directory = TemporaryDirectory(prefix="research-web-")
        self.paths = Paths(self._directory.name)

    def close(self) -> None:
        self._directory.cleanup()


def hosted_settings(settings: Settings) -> Settings:
    provider = settings.provider if settings.provider in HOSTED_PROVIDERS else "groq"
    return replace(settings, provider=provider, groq_api_key="", gemini_api_key="",
                   openai_api_key="", openai_base_url="")
