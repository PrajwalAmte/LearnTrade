"""The single-file web page: every element the script looks up exists, and the script parses."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).parents[2] / "src" / "learntrade" / "api" / "static" / "index.html"


def _parts():
    html = PAGE.read_text()
    js = re.findall(r"<script>(.*?)</script>", html, re.S)[-1]
    return html, js


def test_every_element_the_script_uses_exists_in_the_page():
    html, js = _parts()
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    used = set(re.findall(r"\$\('([^']+)'\)", js)) | set(re.findall(r"getElementById\('([^']+)'\)", js))
    # ids the script creates itself while drawing
    created = {"chartbox", "chartLegend"}
    missing = sorted(used - ids - created)
    assert not missing, f"script refers to elements that are not in the page: {missing}"


def test_every_view_the_router_switches_between_exists():
    html, js = _parts()
    views = re.findall(r"const VIEWS = \[(.*?)\];", js)[0]
    for v in re.findall(r"'(\w+)'", views):
        assert f'id="{v}"' in html


def test_the_page_script_parses():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    import tempfile
    _, js = _parts()
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
        f.write(js)
    r = subprocess.run([node, "--check", f.name], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_untrusted_text_is_never_put_into_the_page_as_html():
    """Headlines, company and broker names come from the internet. The page must only ever set
    them as text; any innerHTML use would let a crafted headline run script."""
    _, js = _parts()
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js and "outerHTML" not in js


def test_page_is_served_and_rank_rows_carry_company_names(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from learntrade.api.app import create_app
    from learntrade.core import config as cfgmod
    from learntrade.data.store.pit import PITStore
    from learntrade.setup.demo import generate_demo_data

    monkeypatch.setenv("LEARNTRADE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cfgmod, "_config", None)
    with PITStore(tmp_path) as store:
        generate_demo_data(store, mic="XNYS", n_days=400, seed=3)
    c = TestClient(create_app())
    page = c.get("/")
    assert page.status_code == 200 and "<title>LearnTrade</title>" in page.text
    rows = c.get("/api/app/rank?market=XNYS").json()["rows"]
    assert rows and all("name" in r for r in rows)
    monkeypatch.setattr(cfgmod, "_config", None)
