"""Tests and strict coverage gates for the Waerhouse Handbook engine and tools."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from waerhouse import extensions
from waerhouse.handbook import Handbook, Section, default_handbook
from waerhouse.handbook.tools import HANDBOOK_TOOLS
from waerhouse.rooms import allowed_tool_names
from waerhouse.tools import builtin, registry as tool_registry

ROOT = Path(__file__).resolve().parents[1]
WH_DIR = ROOT / "waerhouse"


def _ensure_installed() -> None:
    builtin.install()


def test_generic_engine_is_self_contained_for_reuse(tmp_path):
    """Prove waerhouse.handbook.engine works standalone on any markdown directory (e.g. for Eche)."""
    (tmp_path / "01-intro.md").write_text(
        "---\n"
        "id: eche-intro\n"
        "title: Eche Harness Overview\n"
        "summary: How Eche runs small models with a compact prompt.\n"
        "category: Eche\n"
        "order: 1\n"
        "tags: eche, harness, prompt\n"
        "---\n"
        "Eche loads tools on demand using the shared Handbook engine.\n\n"
        + ("Paragraph about Discord bridge and model routing. " * 40),
        encoding="utf-8",
    )
    (tmp_path / "02-cogs.md").write_text(
        "---\n"
        "id: eche-cogs\n"
        "title: Discord Cogs\n"
        "summary: Modular Discord commands and event handlers.\n"
        "category: Eche\n"
        "order: 2\n"
        "tags: discord, cogs\n"
        "---\n"
        "Cogs handle reactions, hourglass status, and bridge messages.\n",
        encoding="utf-8",
    )

    book = Handbook.from_markdown_dir(tmp_path, name="Eche Handbook", category_order=("Eche",))
    toc = book.toc()
    assert "Eche Handbook" in toc
    assert "eche-intro" in toc and "eche-cogs" in toc

    p1 = book.read("eche-intro", page=1, page_size=500)
    assert "Page 1/" in p1 and "next: handbook(section=\"eche-intro\", page=2)" in p1
    p2 = book.read("eche-intro", page=2, page_size=500)
    assert "Page 2/" in p2

    hits = book.search("hourglass reactions")
    assert hits and hits[0].section_id == "eche-cogs"

    missing = book.read("eche-cog")
    assert "Did you mean" in missing and "eche-cogs" in missing


def test_handbook_tools_registered_read_only_and_always_offered():
    _ensure_installed()
    for name in HANDBOOK_TOOLS:
        assert tool_registry.get(name) is not None

    plain_agent = SimpleNamespace(
        tool_search=False, tool_fetch=False, tool_files=False, tool_shell=False,
        tool_media=False, tool_audio=False, tool_swarm=False, swarm_worker=False,
    )
    names = allowed_tool_names(plain_agent, handbook=True)
    assert "handbook" in names and "handbook_search" in names

    # No-arg handbook() returns TOC without any confirm callback
    toc_res = tool_registry.execute("handbook", {}, context={})
    assert toc_res.ran and toc_res.status == "ok" and not toc_res.declined
    assert "Table of Contents" in toc_res.text
    assert "startup-host" in toc_res.text
    assert "tools-overview" in toc_res.text

    # Section read
    sec_res = tool_registry.execute("handbook", {"section": "startup-host"}, context={})
    assert sec_res.ran and "waerhouse.host" in sec_res.text

    # Single-tool lookup
    tool_res = tool_registry.execute("handbook", {"section": "tool:download_gguf"}, context={})
    assert tool_res.ran and "download_gguf" in tool_res.text and "Example:" in tool_res.text

    # BM25 search
    search_res = tool_registry.execute("handbook_search", {"query": "MMAudio video-to-audio"}, context={})
    assert search_res.ran and "media-audio-pipelines" in search_res.text


def test_extension_tools_dynamically_appear_in_handbook():
    _ensure_installed()
    ext_tool_name = "_test_handbook_ext_trade_quote"
    ext_id = "test-trade-ext"
    reg = extensions.registry()
    ext = extensions.Extension(
        id=ext_id,
        label="Test Trade Ext",
        tools=(
            tool_registry.Tool(
                name=ext_tool_name,
                description="Fetch a simulated quote for handbook coverage testing.",
                handler=lambda ctx, args: tool_registry.ToolResult(text="ok", ran=True),
                parameters={
                    "type": "object",
                    "properties": {"symbol": {"type": "string", "description": "Ticker symbol"}},
                    "required": ["symbol"],
                },
            ),
        ),
    )
    reg.register(ext)
    tool_registry.register(ext.tools[0])
    try:
        book = default_handbook()
        overview_sec = book.get("tools-overview")
        assert overview_sec is not None and ext_tool_name in overview_sec.body
        ext_sec = book.read("tools-extensions")
        assert ext_tool_name in ext_sec and ext_id in ext_sec
        single = book.read(f"tool:{ext_tool_name}")
        assert ext_tool_name in single and "symbol" in single and "Example:" in single
        hits = book.search(ext_tool_name)
        assert any(h.section_id in ("tools-extensions", "tools-overview") for h in hits)
    finally:
        reg.unregister(ext_id)
        tool_registry._TOOLS.pop(ext_tool_name, None)


def test_coverage_gate_every_registered_tool_is_documented():
    """Coverage gate: fail if any registered tool lacks a handbook entry."""
    _ensure_installed()
    book = default_handbook()
    registered_names = sorted(tool_registry.registered())
    assert len(registered_names) >= 48

    overview_sec = book.get("tools-overview")
    assert overview_sec is not None
    missing_overview = [n for n in registered_names if f"`{n}`" not in overview_sec.body]
    assert not missing_overview, f"Tools missing from tools-overview: {missing_overview}"

    missing_single = []
    for name in registered_names:
        sec = book.get(f"tool:{name}")
        if sec is None or "Example:" not in sec.body or "Safety / Gate:" not in sec.body:
            missing_single.append(name)
    assert not missing_single, f"Tools missing single-tool handbook docs: {missing_single}"


def test_coverage_gate_every_http_route_is_documented():
    """Coverage gate: fail if any Host, Mobile, or Scheduler HTTP route is missing from the handbook."""
    _ensure_installed()
    book = default_handbook()
    api_sec = book.get("http-api")
    assert api_sec is not None
    corpus = api_sec.body

    host_src = (WH_DIR / "host" / "server.py").read_text(encoding="utf-8")
    host_paths = sorted(set(re.findall(r'["\'](/api/v1/[a-zA-Z0-9_/{}.-]+)["\']', host_src)))
    missing_host = [p for p in host_paths if p not in corpus]
    assert not missing_host, f"Host HTTP routes missing from http-api section: {missing_host}"

    mob_src = (WH_DIR / "mobile" / "runtime.py").read_text(encoding="utf-8")
    mob_paths = sorted(set(re.findall(r'add_(?:get|post|put|delete|patch|route)\(\s*["\']([^"\']+)["\']', mob_src)))
    missing_mob = [p for p in mob_paths if p not in corpus]
    assert not missing_mob, f"Mobile HTTP routes missing from http-api section: {missing_mob}"

    sched_src = (WH_DIR / "mobile" / "scheduler_routes.py").read_text(encoding="utf-8")
    sched_suffixes = sorted(set(re.findall(r'add_(?:get|post|put|delete|patch)\(\s*f"\{prefix\}([^"]+)"', sched_src)))
    sched_paths = [f"/api/v1{s.replace('{{', '{').replace('}}', '}')}" for s in sched_suffixes]
    missing_sched = [p for p in sched_paths if p not in corpus]
    assert not missing_sched, f"Scheduler HTTP routes missing from http-api section: {missing_sched}"


def test_coverage_gate_every_top_level_module_is_documented():
    """Coverage gate: fail if any top-level waerhouse module or subpackage has no handbook section."""
    _ensure_installed()
    book = default_handbook()
    arch_corpus = "\n".join(s.body for s in book.sections() if s.category == "Architecture")

    expected_modules: list[str] = []
    for child in sorted(WH_DIR.iterdir()):
        if child.name.startswith("__") and child.name != "__main__.py":
            continue
        if child.is_dir() and (child / "__init__.py").exists():
            expected_modules.append(f"waerhouse.{child.name}")
        elif child.is_file() and child.suffix == ".py":
            expected_modules.append(f"waerhouse.{child.stem}")

    missing = [m for m in expected_modules if m not in arch_corpus]
    assert not missing, f"Top-level modules/packages missing from handbook architecture sections: {missing}"


def test_handbook_content_has_no_secrets_or_personal_paths():
    content_dir = WH_DIR / "handbook" / "content"
    forbidden = re.compile(r"(ananb|sjlr-h2|tail8ceaac|C:\\Users|/workspace/video|ghp_|gho_|github_pat_|sk-[A-Za-z0-9]{16})", re.I)
    for md in sorted(content_dir.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        m = forbidden.search(text)
        assert m is None, f"Forbidden string {m.group(0)!r} found in {md.name}"
