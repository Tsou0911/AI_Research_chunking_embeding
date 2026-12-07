import pytest

from portable_launcher import app_url, streamlit_arguments


def test_streamlit_arguments_bind_only_to_loopback(tmp_path):
    arguments = streamlit_arguments(tmp_path / "app.py", 8742)

    assert arguments == [
        "streamlit",
        "run",
        str(tmp_path / "app.py"),
        "--global.developmentMode=false",
        "--server.address=127.0.0.1",
        "--server.port=8742",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]


def test_app_url_uses_loopback_and_selected_port():
    assert app_url(8742) == "http://127.0.0.1:8742"


@pytest.mark.parametrize("port", [0, -1, 65536])
def test_streamlit_arguments_reject_invalid_ports(tmp_path, port):
    with pytest.raises(ValueError, match="port"):
        streamlit_arguments(tmp_path / "app.py", port)
