"""Nạp prompt từ prompts/*.txt. Phần trước dòng ---USER--- là system, phần sau là user. Placeholder dạng {{TÊN}}."""
from __future__ import annotations

from .config import ROOT


def render(name: str, **vars: object) -> tuple[str, str]:
    raw = (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8")
    system, _, user = raw.partition("---USER---")
    for k, v in vars.items():
        system = system.replace("{{" + k.upper() + "}}", str(v))
        user = user.replace("{{" + k.upper() + "}}", str(v))
    return system.strip(), user.strip()
