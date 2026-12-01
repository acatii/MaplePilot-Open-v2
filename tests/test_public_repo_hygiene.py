"""公开仓库卫生门禁：阻止本机路径、客户端名称与私有数据入库。"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELF = "tests/test_public_repo_hygiene.py"
TEXT_SUFFIXES = {".py", ".toml", ".yaml", ".yml", ".json", ".md", ".txt", ".cfg", ".ini"}
SKIPPED_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}


def _candidate_files() -> list[Path]:
    """返回被跟踪文件；首次提交前退化为扫描待入库文件。"""
    result = subprocess.run(
        ["git", "-c", "core.quotepath=false", "ls-files"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    names = [line for line in result.stdout.splitlines() if line]
    if names:
        return [ROOT / name for name in names]
    return [
        path
        for path in ROOT.rglob("*")
        if path.is_file() and not SKIPPED_PARTS.intersection(path.parts)
    ]


def _text_files() -> list[Path]:
    return [
        path
        for path in _candidate_files()
        if path.suffix.lower() in TEXT_SUFFIXES and path.relative_to(ROOT).as_posix() != SELF
    ]


def _line_hits(pattern: re.Pattern[str]) -> list[str]:
    hits: list[str] = []
    for path in _text_files():
        text = path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            match = pattern.search(line)
            if match:
                relative = path.relative_to(ROOT).as_posix()
                hits.append(f"{relative}:{line_number}: {match.group(0)} | {line.strip()}")
    return hits


def test_forbidden_private_data_is_absent() -> None:
    forbidden = (
        "knowledge/maps/beidou_raw",
        "knowledge/maps/beidou_minimap.json",
        "docs/AI3_MINING_LOG.md",
        "AI3_MINING_LOG.md",
        "scripts/reverse_engineer_a.py",
        "data/legacy",
    )
    present = [relative for relative in forbidden if (ROOT / relative).exists()]
    assert not present, f"私有数据或内部文档不得进入公开仓库：{present}"


def test_no_absolute_windows_paths() -> None:
    pattern = re.compile(r"[A-Za-z]:[\\/]|Users[\\/]", re.IGNORECASE)
    hits = _line_hits(pattern)
    assert not hits, "发现 Windows 本机路径：\n" + "\n".join(hits)


def test_no_real_client_names() -> None:
    # 英文精确匹配，避免把清单允许保留的 beidou 技术标识误判为客户端名称。
    terms = (
        "Maple" + "Star",
        "Wings" + "MS",
        "wings" + "ms",
        "Bei" + "Dou",
        "北" + "斗",
        "083" + "cn",
        "甜" + "菜",
    )
    pattern = re.compile("|".join(re.escape(term) for term in terms))
    hits = _line_hits(pattern)
    assert not hits, "发现真实客户端名称或本机用户名：\n" + "\n".join(hits)


def test_no_public_ip_addresses() -> None:
    address = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")
    hits = [
        hit
        for hit in _line_hits(address)
        if not any(local in hit for local in ("127.0.0.1", "0.0.0.0"))
    ]
    assert not hits, "发现疑似服务器地址：\n" + "\n".join(hits)


def test_no_embedded_credentials() -> None:
    credential = re.compile(
        r"(?i)\b(?:password|passwd|api[_-]?key|access[_-]?token|secret)\b"
        r"\s*[:=]\s*[rubf]*[\"'][^\"']+[\"']"
    )
    hits = _line_hits(credential)
    assert not hits, "发现疑似硬编码凭证：\n" + "\n".join(hits)


def test_gitignore_protects_private_data() -> None:
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8")
    required = {
        "knowledge/maps/beidou_raw/",
        "knowledge/maps/beidou_minimap.json",
        "data/legacy/",
        "config/local.toml",
        "config/local.yaml",
        ".env",
    }
    missing = sorted(rule for rule in required if rule not in rules.splitlines())
    assert not missing, f".gitignore 缺少保护规则：{missing}"
