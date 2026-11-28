import json
import re
from collections import Counter

import fitz
import pdfplumber

from . import config

NOTE = re.compile(r"^(?:note\s+)?(\d{1,2})(?:[.)]|\s+)(?=\s*\D)", re.I)
REFERENCES = re.compile(
    r"\bnotes?\s+(\d{1,2}(?:\([a-z0-9]+\))?(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+)"
    r"\d{1,2}(?:\([a-z0-9]+\))?)*)", re.I
)


def references(text):
    return list(dict.fromkeys(
        number
        for match in REFERENCES.finditer(text)
        for number in re.findall(r"(?:^|,|\band\b)\s*(\d+)", match[1], re.I)
    ))


def semantic_parts(lines, get_model):
    text = "\n".join(line for _, line in lines)
    if len(text.split()) <= 300:
        return [(lines[0][0], lines[-1][0], text)]
    sentences = []
    for page, line in lines:
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            words = sentence.split()
            for start in range(0, len(words), 120):
                part = words[start:start + 120]
                if part:
                    sentences.append((page, " ".join(part), len(part)))
    vectors = get_model().encode(
        [sentence for _, sentence, _ in sentences], batch_size=32, normalize_embeddings=True
    )
    boundaries = (vectors[:-1] * vectors[1:]).sum(axis=1)
    result = []
    start = 0
    remaining = sum(words for _, _, words in sentences)
    while remaining > 300:
        size = 0
        candidates = []
        for end in range(start, len(sentences) - 1):
            size += sentences[end][2]
            if size > 300:
                break
            if size >= 60 and remaining - size >= 60:
                candidates.append((float(boundaries[end]), end, size))
        _, end, size = min(candidates)
        result.append((sentences[start][0], sentences[end][0],
                       " ".join(item[1] for item in sentences[start:end + 1])))
        start = end + 1
        remaining -= size
    result.append((sentences[start][0], sentences[-1][0],
                   " ".join(item[1] for item in sentences[start:])))
    return result


def page_elements(pdf):
    margins = Counter()
    body = Counter()
    pages = []
    settings = {"vertical_strategy": "text", "horizontal_strategy": "text"} if config.TEXT_TABLES else {}
    with fitz.open(pdf) as document, pdfplumber.open(pdf) as plumber:
        title = (document.metadata or {}).get("title") or pdf.stem
        if not any(page.get_text().strip() for page in document):
            raise ValueError("This PDF has no text layer. OCR is outside the scope of this project.")
        for page, table_page in zip(document, plumber.pages):
            tables = table_page.find_tables(settings)
            elements = []
            page_margins = set()
            for block in page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)["blocks"]:
                for line in block.get("lines", []):
                    x, y, right, bottom = line["bbox"]
                    if any(table.bbox[0] <= (x + right) / 2 <= table.bbox[2]
                           and table.bbox[1] <= (y + bottom) / 2 <= table.bbox[3]
                           for table in tables):
                        continue
                    spans = line["spans"]
                    text = " ".join(span["text"].strip() for span in spans).strip()
                    if not text:
                        continue
                    size = max(span["size"] for span in spans)
                    bold = all(span["flags"] & 16 for span in spans if span["text"].strip())
                    margin = ""
                    if y < page.rect.height * .07 or bottom > page.rect.height * .93:
                        margin = re.sub(r"\d+", "#", text.casefold())
                        page_margins.add(margin)
                    else:
                        body[round(size, 1)] += len(text.split())
                    elements.append((y, x, "line", (text, size, bold, margin)))
            for table in tables:
                rows = [[(cell or "").strip() for cell in row] for row in table.extract()]
                rows = [row for row in rows if any(row)]
                if rows:
                    elements.append((table.bbox[1], table.bbox[0], "table", rows))
            margins.update(page_margins)
            pages.append(sorted(elements, key=lambda element: element[:3]))
            table_page.close()
    typical = body.most_common(1)[0][0] if body else 10.0
    return title, pages, margins, typical


def markdown(rows):
    formatted = ["| " + " | ".join(cell.replace("\n", " ").replace("|", r"\|") for cell in row)
                 + " |" for row in rows]
    formatted.insert(1, "| " + " | ".join("---" for _ in rows[0]) + " |")
    return "\n".join(formatted)


def build(pdf, directory, get_model):
    title, pages, margins, typical = page_elements(pdf)
    chunks = []
    headings = []
    pending = []

    def add(kind, first, last, text, rows=None):
        path = [heading for _, heading in headings] or [title]
        chunk = dict(id=f"c{len(chunks) + 1:04d}", type=kind, section_path=path,
                     page_start=first, page_end=last, text=text, refs=references(text))
        for heading in reversed(path):
            match = NOTE.match(heading)
            if match:
                chunk["note_id"] = match[1]
                break
        if rows is not None:
            chunk["rows"] = rows
        chunks.append(chunk)

    def flush():
        if pending:
            for first, last, text in semantic_parts(pending, get_model):
                add("text", first, last, text)
            pending.clear()

    for page, elements in enumerate(pages, 1):
        for _, _, kind, value in elements:
            if kind == "table":
                flush()
                for offset in range(1, max(2, len(value)), 60):
                    rows = [value[0], *value[offset:offset + 60]]
                    add("table", page, page, markdown(rows), rows)
                continue
            text, size, bold, margin = value
            if margin and margins[margin] >= 2:
                continue
            short_bold = config.BOLD_HEADINGS and bold and len(text.split()) <= 12
            if len(text.split()) <= 30 and (size >= typical * config.HEADING_RATIO or short_bold):
                flush()
                level = round(size, 1) if size >= typical * config.HEADING_RATIO else 0
                while headings and headings[-1][0] <= level:
                    headings.pop()
                headings.append((level, text))
            else:
                pending.append((page, text))
    flush()
    if not chunks:
        raise ValueError("No usable text or table chunks were extracted.")
    config.save_json(directory / "document.json", {"title": title})
    with config.atomic_path(directory / "chunks.jsonl") as temporary:
        with temporary.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
