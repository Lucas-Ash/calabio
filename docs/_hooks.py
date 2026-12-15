"""MkDocs hooks: serve repository figures and keep repo-relative links valid.

The Markdown under ``docs/`` links to repository files with ordinary relative paths
(``../../figures/x.png``, ``../../scripts/y.py``) so that the pages also render correctly
when browsed on GitHub. For the built site:

* every PNG/SVG under ``figures/`` is added to the site at ``figures/...``;
* links that leave ``docs/`` and point at ``figures/`` are rewritten to that copy;
* every other link that leaves ``docs/`` is rewritten to the file on GitHub;
* the root-level ``CONTRIBUTING.md``, ``CHANGELOG.md`` and ``roadmap.md`` are published as
  generated pages, with their repository-relative links fixed the same way.
"""
from __future__ import annotations

import posixpath
import re
from pathlib import Path

from mkdocs.structure.files import File

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/lucas-ash/calabio/blob/main/"
_LINK = re.compile(r"(\]\()((?:\.\./)+)([^)\s]+)(\))")
_ANY_LINK = re.compile(r"(\]\()([^)\s#][^)\s]*)(\))")
ROOT_PAGES = {"contributing.md": "CONTRIBUTING.md", "changelog.md": "CHANGELOG.md", "roadmap.md": "roadmap.md"}


def _repo_link(repo_rel: str, depth: int) -> str:
    if repo_rel.startswith("figures/"):
        return "../" * depth + repo_rel
    if repo_rel.startswith("docs/") and repo_rel.endswith(".md"):
        return "../" * depth + repo_rel[len("docs/"):]
    return REPO_URL + repo_rel


def on_files(files, config):
    site_dir = config["site_dir"]
    for path in sorted((ROOT / "figures").rglob("*")):
        if path.suffix.lower() in {".png", ".svg"} and path.is_file():
            rel = path.relative_to(ROOT).as_posix()
            files.append(File(rel, str(ROOT), site_dir, config["use_directory_urls"]))
    for page, src in ROOT_PAGES.items():
        files.append(File.generated(config, page, content=(ROOT / src).read_text(encoding="utf-8")))
    return files


def on_page_markdown(markdown, page, config, files):
    if page.file.src_uri in ROOT_PAGES:

        def fix_root(m: re.Match) -> str:
            target = m.group(2)
            if re.match(r"^[a-z]+:", target):
                return m.group(0)
            path, _, anchor = target.partition("#")
            link = _repo_link(posixpath.normpath(path), 0)
            return f"{m.group(1)}{link}{'#' + anchor if anchor else ''}{m.group(3)}"

        return _ANY_LINK.sub(fix_root, markdown)

    page_dir = posixpath.dirname(page.file.src_uri)  # relative to docs/
    depth = 0 if not page_dir else page_dir.count("/") + 1

    def fix(m: re.Match) -> str:
        ups, target = m.group(2), m.group(3)
        n_up = ups.count("../")
        if n_up <= depth:  # stays inside docs/
            return m.group(0)
        repo_rel = posixpath.normpath(posixpath.join("docs", page_dir, ups + target))
        if repo_rel.startswith("../"):
            return m.group(0)
        return f"{m.group(1)}{_repo_link(repo_rel, depth)}{m.group(4)}"

    return _LINK.sub(fix, markdown)
