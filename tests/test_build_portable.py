import pytest

from scripts.build_portable import stage_tesseract, validate_app_folder


def test_stage_tesseract_copies_only_required_runtime_files(tmp_path):
    source = tmp_path / "source"
    tessdata = source / "tessdata"
    tessdata.mkdir(parents=True)
    (source / "tesseract.exe").write_bytes(b"exe")
    (source / "leptonica.dll").write_bytes(b"dll")
    (tessdata / "eng.traineddata").write_bytes(b"english")
    (tessdata / "vie.traineddata").write_bytes(b"vietnamese")
    (tessdata / "deu.traineddata").write_bytes(b"unrequested")
    (tessdata / "configs").mkdir()
    (tessdata / "configs" / "pdf").write_text("config", encoding="utf-8")
    destination = tmp_path / "bundle" / "tesseract"

    stage_tesseract(source, destination)

    assert (destination / "tesseract.exe").read_bytes() == b"exe"
    assert (destination / "leptonica.dll").read_bytes() == b"dll"
    assert (destination / "tessdata" / "eng.traineddata").read_bytes() == b"english"
    assert (destination / "tessdata" / "vie.traineddata").read_bytes() == b"vietnamese"
    assert (destination / "tessdata" / "configs" / "pdf").is_file()
    assert not (destination / "tessdata" / "deu.traineddata").exists()


def test_stage_tesseract_rejects_missing_language_data(tmp_path):
    source = tmp_path / "source"
    (source / "tessdata").mkdir(parents=True)
    (source / "tesseract.exe").touch()
    (source / "tessdata" / "eng.traineddata").touch()

    with pytest.raises(FileNotFoundError, match="vie.traineddata"):
        stage_tesseract(source, tmp_path / "bundle")


def test_validate_app_folder_rejects_user_data_and_secrets(tmp_path):
    app_folder = tmp_path / "AIResearchKnowledgeAssistant"
    (app_folder / "data").mkdir(parents=True)
    (app_folder / "data" / "document.pdf").touch()
    (app_folder / "_internal").mkdir()
    (app_folder / "_internal" / ".env").write_text("API_KEY=secret", encoding="utf-8")

    with pytest.raises(ValueError, match="data|.env"):
        validate_app_folder(app_folder)
