"""Check the maintained documentation and local Markdown links."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _anchors(path: Path) -> set[str]:
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
    result = set()
    for title in re.findall(r"(?m)^#{1,6}\s+(.+?)\s*$", text):
        slug = re.sub(r"[^\w\s-]", "", title.lower().replace("`", ""))
        result.add(re.sub(r"\s", "-", slug))
    return result


@pytest.mark.parametrize("name", ["README.md", "GUIDE.md"])
def test_documentation_links(name: str) -> None:
    source = ROOT / name
    assert source.is_file()
    text = source.read_text()
    for raw in re.findall(r"\[[^]]+\]\(([^)]+)\)", text):
        if raw.startswith(("https://", "http://", "mailto:")):
            continue
        path_text, _, anchor = unquote(raw).partition("#")
        target = (source.parent / path_text) if path_text else source
        assert target.exists(), f"{name}: missing local link {raw}"
        if anchor and target.suffix == ".md":
            assert anchor in _anchors(target), f"{name}: missing anchor {raw}"


def test_only_two_maintained_markdown_documents() -> None:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "*.md"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        pytest.skip("Tracked-document policy needs Git metadata; links still checked")
    existing = {
        name for name in result.stdout.split("\0") if name and (ROOT / name).is_file()
    }
    # The guide may be newly created and not yet staged during local review.
    existing.update({"README.md", "GUIDE.md"})
    assert existing == {"README.md", "GUIDE.md"}
