"""Load the FastAPI tutorial docs and split them into section-level chunks with citable URLs."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"
RAW = "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/"
SITE = "https://fastapi.tiangolo.com/tutorial/"
PAGES = [
    "first-steps", "path-params", "query-params", "body", "response-model", "handling-errors",
    "background-tasks", "cors", "middleware", "testing", "bigger-applications", "request-files",
    "sql-databases", "debugging", "static-files", "metadata", "path-params-numeric-validations",
    "query-params-str-validations", "cookie-params", "header-params", "request-forms",
    "response-status-code", "encoder", "body-updates", "extra-models", "schema-extra-example",
    "path-operation-configuration", "security/first-steps", "security/get-current-user",
    "security/simple-oauth2", "security/oauth2-jwt", "dependencies/index",
    "dependencies/dependencies-with-yield", "dependencies/classes-as-dependencies",
    "dependencies/sub-dependencies", "dependencies/global-dependencies", "body-nested-models",
    "body-fields", "body-multiple-params", "request-forms-and-files",
]

_HEADING = re.compile(r"^(#{1,3}) (.+?)(?: \{ #([\w-]+) \})?\s*$")
_INCLUDE = re.compile(r"^\{\*.*\*\}\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    page: str
    title: str
    text: str
    url: str


def download() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for page in PAGES:
        path = DOCS_DIR / f"{page.replace('/', '_')}.md"
        if not path.exists():
            urlretrieve(f"{RAW}{page}.md", path)


def _page_url(page: str) -> str:
    return SITE + page.removesuffix("index").rstrip("/") + "/"


def load_chunks() -> list[Chunk]:
    """One chunk per `##`/`###` section, prefixed with the page title so each chunk stands alone."""
    download()
    chunks: list[Chunk] = []
    for page in PAGES:
        lines = (DOCS_DIR / f"{page.replace('/', '_')}.md").read_text(encoding="utf-8").splitlines()
        page_title, section, anchor, buf = page, "", "", []

        def flush() -> None:
            body = "\n".join(buf).strip()
            if len(body) > 80:
                title = f"{page_title} › {section}" if section else page_title
                url = _page_url(page) + (f"#{anchor}" if anchor else "")
                chunks.append(Chunk(f"{page}#{anchor or 'intro'}", page, title, f"{title}\n\n{body}", url))

        for line in lines:
            if _INCLUDE.match(line):
                continue  # code samples live in separate files upstream
            m = _HEADING.match(line)
            if m and len(m.group(1)) == 1:
                page_title = m.group(2).strip()
                continue
            if m:
                flush()
                section, anchor, buf = m.group(2).strip(), m.group(3) or "", []
                continue
            buf.append(line)
        flush()
    return chunks
