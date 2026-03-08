from __future__ import annotations

import json
import re
import tarfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator


HEADER_SPLIT = re.compile(r"\r?\n\r?\n", flags=re.MULTILINE)
WHITESPACE = re.compile(r"\s+")


@dataclass(slots=True)
class Document:
    idx: int
    category: str
    source_id: str
    text: str


def extract_archive(archive_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tf:
        tf.extractall(path=output_dir)
        root_members = [m.name.split("/")[0] for m in tf.getmembers() if "/" in m.name]
    root = sorted(set(root_members))[0]
    return output_dir / root


def _clean_newsgroup_text(raw_text: str) -> str:
    # Keep only a minimal "Subject" cue from headers and drop the rest, because
    # routing metadata (NNTP path, host IDs, posting servers) leaks artifacts that
    # are not semantic topic content and can dominate embeddings.
    parts = HEADER_SPLIT.split(raw_text, maxsplit=1)
    header = parts[0] if parts else ""
    body = parts[1] if len(parts) > 1 else raw_text

    subject = ""
    for line in header.splitlines():
        if line.lower().startswith("subject:"):
            subject = line.split(":", 1)[-1].strip()
            break

    # Remove quoted replies/signatures so clustering captures the author's content
    # rather than repeated context from previous messages.
    body_lines = []
    for line in body.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            continue
        if s.startswith("|"):
            continue
        if s.startswith("--"):
            continue
        body_lines.append(s)

    text = f"{subject}\n{' '.join(body_lines)}".strip()
    text = WHITESPACE.sub(" ", text).strip()
    return text


def iter_documents(dataset_root: Path) -> Iterator[Document]:
    idx = 0
    for category_dir in sorted([p for p in dataset_root.iterdir() if p.is_dir()]):
        for doc_path in sorted([p for p in category_dir.iterdir() if p.is_file()]):
            raw = doc_path.read_text(encoding="latin-1", errors="ignore")
            clean = _clean_newsgroup_text(raw)
            if len(clean) < 25:
                continue
            yield Document(
                idx=idx,
                category=category_dir.name,
                source_id=doc_path.name,
                text=clean,
            )
            idx += 1


def save_documents_jsonl(documents: list[Document], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(asdict(doc), ensure_ascii=True) + "\n")


def load_documents_jsonl(path: Path) -> list[Document]:
    docs: list[Document] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs.append(Document(**d))
    return docs
