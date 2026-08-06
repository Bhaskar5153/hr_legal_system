import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

from app.models import Chunk


def _clean(value: object) -> str:
    text = str(value or "")
    replacements = {"â€”": "—", "â€™": "’", "â€œ": "“", "â€\u009d": "”"}
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return re.sub(r"\s+", " ", text).strip()


def _split_text(text: str, max_chars: int = 5000, overlap: int = 400) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = max(text.rfind(". ", start, end), text.rfind("; ", start, end))
            if boundary > start + max_chars // 2:
                end = boundary + 1
        parts.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return parts


def _chunk_id(source: str, act: str, section: str, part: int, text: str) -> str:
    raw = f"{source}|{act}|{section}|{part}|{text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_chunks(data_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(data_dir.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        records: Iterable[dict] = payload.get("sections", payload if isinstance(payload, list) else [])
        for record in records:
            act = _clean(record.get("act") or path.stem)
            section = _clean(record.get("section_number"))
            title = _clean(record.get("section_title"))
            body = _clean(record.get("text"))
            if not body:
                continue
            for part, text in enumerate(_split_text(body), start=1):
                chunks.append(
                    Chunk(
                        id=_chunk_id(path.name, act, section, part, text),
                        text=text,
                        act=act,
                        section_number=section,
                        section_title=title,
                        keywords=[_clean(x) for x in record.get("keywords", [])],
                        document_types_applicable=[
                            _clean(x) for x in record.get("document_types_applicable", [])
                        ],
                        source_file=path.name,
                        part=part,
                    )
                )
    return chunks
