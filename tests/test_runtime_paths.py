import sys

import pytest

from src import config


def test_packaged_data_dir_uses_per_user_location(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("RESEARCH_DEMO_DATA", raising=False)

    assert config.data_dir() == tmp_path / "AIResearchKnowledgeAssistant" / "data"


def test_explicit_data_dir_override_is_respected_in_packaged_app(monkeypatch, tmp_path):
    override = tmp_path / "custom-data"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("RESEARCH_DEMO_DATA", str(override))

    assert config.data_dir() == override


def test_packaged_paths_keep_model_cache_with_user_data(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("RESEARCH_DEMO_DATA", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)

    config.configure_runtime_paths()

    assert config.data_dir() == tmp_path / "AIResearchKnowledgeAssistant" / "data"
    assert config.os.environ["HF_HOME"] == str(tmp_path / "AIResearchKnowledgeAssistant" / "models")


def test_packaged_data_dir_requires_a_writable_windows_profile(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.delenv("RESEARCH_DEMO_DATA", raising=False)

    with pytest.raises(RuntimeError, match="LOCALAPPDATA"):
        config.data_dir()
