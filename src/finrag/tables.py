import json
import re
import sqlite3
from contextlib import closing
from decimal import Decimal
from difflib import SequenceMatcher

from . import config
from .graph import metrics

YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
CURRENCY = re.compile(r"(?<!\w)(?:Rs\.?|PKR|USD|EUR|GBP)(?!\w)|[$€£₹]", re.I)
SCALE = re.compile(r"\b(thousands?|millions?|billions?)\b|(?<!\d)'?000s?\b", re.I)


def scale_of(text):
    match = SCALE.search(text)
    if not match:
        return ""
    word = match[0].lower().rstrip("s")
    return word if word in ("million", "billion", "thousand") else "thousand"


def currency_of(text):
    match = CURRENCY.search(text)
    return match[0].upper().rstrip(".") if match else ""


def number(raw):
    value = CURRENCY.sub("", raw).strip()
    percent = "%" in value
    value = value.rstrip("%").strip()
    negative = value.startswith("(") and value.endswith(")")
    if negative:
        value = value[1:-1].strip().rstrip("%").strip()
    if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", value):
        return None, ""
    parsed = Decimal(value.replace(",", ""))
    return str(-parsed if negative else parsed), "%" if percent else currency_of(raw)


def build(directory, chunks):
    path = directory / "tables.sqlite"
    if path.exists():
        return
    previous_text = None
    with config.atomic_path(path) as temporary, closing(sqlite3.connect(temporary)) as db, db:
        db.execute("""
            CREATE TABLE cells (
                table_id TEXT, chunk_id TEXT, page INTEGER, section TEXT, caption TEXT,
                row_label TEXT, column_header TEXT, raw TEXT, value TEXT, unit TEXT,
                scale TEXT, year INTEGER
            )
        """)
        for chunk in chunks:
            if chunk["type"] != "table":
                previous_text = chunk
                continue
            section = chunk["section_path"]
            nearby = ""
            if (previous_text and previous_text["section_path"] == section
                    and chunk["page_start"] - previous_text["page_end"] <= 1):
                nearby = previous_text["text"][-400:]
                nearby = " ".join(re.findall(
                    r"[^\n.]*\b(?:in thousands|in millions|in billions|in ['’]?000s?)\b[^\n]*",
                    nearby, re.I
                ))
            headers, *rows = chunk["rows"]
            year_row = next(
                (i for i, row in enumerate(rows[:2]) if sum(bool(YEAR.search(cell)) for cell in row[1:]) >= 2),
                None,
            )
            if year_row is not None and not any(YEAR.search(header) for header in headers[1:]):
                for extra in rows[:year_row + 1]:
                    headers = [" ".join(filter(None, (header, extra[i] if i < len(extra) else "")))
                               for i, header in enumerate(headers)]
                rows = rows[year_row + 1:]
            table_context = " ".join((*section, nearby, *headers))
            for row in rows:
                if not row or not row[0].strip():
                    continue
                for header, raw in zip(headers[1:], row[1:]):
                    year = YEAR.search(header)
                    value, unit = number(raw)
                    unit = unit or ("%" if "%" in header or "%" in row[0]
                                    else currency_of(header) or currency_of(table_context))
                    scale = "" if unit == "%" else scale_of(header) or scale_of(table_context)
                    db.execute("INSERT INTO cells VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                               (chunk["id"], chunk["id"], chunk["page_start"],
                                json.dumps(section, ensure_ascii=False), section[-1], row[0], header,
                                raw, value, unit, scale, int(year[0]) if year else None))
        db.execute("CREATE INDEX cells_by_year ON cells(year)")


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def mentioned_metrics(question):
    normalized = normalize(question)
    matches = [aliases for aliases in metrics().values()
               if any(f" {normalize(alias)} " in f" {normalized} " for alias in aliases)]
    return matches


def is_numeric(question):
    return bool(re.search(r"\b(how much|total|ratio|growth|percent(?:age)?|change)\b|%", question, re.I)
                or YEAR.search(question) and mentioned_metrics(question))


def lookup(directory, question):
    years = list(dict.fromkeys(YEAR.findall(question)))
    growth = bool(re.search(r"\bgrowth\b|%\s*change|\bpercent(?:age)?\s+change\b", question, re.I))
    difference = not growth and bool(re.search(r"\b(change|difference)\b", question, re.I))
    if len(years) > 2:
        return None
    known = mentioned_metrics(question)
    if len(known) > 1:
        return None
    label = normalize(re.sub(
        r"\b(?:how much|what|was|were|is|the|in|for|from|to|vs|versus|growth|change|difference|and|between|percent|percentage)\b",
        "", YEAR.sub("", question), flags=re.I
    ))
    aliases = known[0] if known else [label] if label else []
    if not aliases:
        return None
    with closing(sqlite3.connect(directory / "tables.sqlite")) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM cells WHERE value IS NOT NULL").fetchall()
    ranked = []
    for row in rows:
        row_label = normalize(row["row_label"])
        score = max(
            max(SequenceMatcher(None, normalize(alias), row_label).ratio(),
                .95 if "total " + normalize(alias) == row_label else 0)
            for alias in aliases
        )
        if score >= .84:
            ranked.append((score, row))
    if not ranked:
        return None
    if not years:
        available = sorted({row["year"] for _, row in ranked if row["year"]}, reverse=True)
        if len(available) != 1:
            return None
        years = [str(available[0])]
    if (growth or difference) and len(years) == 1:
        earlier = {row["year"] for _, row in ranked if row["year"] and row["year"] < int(years[0])}
        if not earlier:
            return None
        years.append(str(max(earlier)))
    selected = []
    for year in years:
        candidates = sorted(((score, row) for score, row in ranked if str(row["year"]) == year),
                            key=lambda item: item[0], reverse=True)
        if not candidates:
            return None
        score, best = candidates[0]
        if any(other_score >= score - .02 and
               (row["value"], row["unit"], row["scale"]) != (best["value"], best["unit"], best["scale"])
               for other_score, row in candidates[1:]):
            return None
        selected.append(best)
    lines = [f'{row["row_label"]} ({row["year"]}): {row["raw"]}'
             + (f' ({row["unit"]} {row["scale"]})' if row["scale"] else
                f' ({row["unit"]})' if row["unit"] and not currency_of(row["raw"]) and "%" not in row["raw"] else "")
             + f' [{row["chunk_id"]}, p.{row["page"]}]' for row in selected]
    if growth or difference:
        current, prior = sorted(selected, key=lambda row: row["year"], reverse=True)
        if (current["unit"], current["scale"], normalize(current["row_label"])) != (
            prior["unit"], prior["scale"], normalize(prior["row_label"])
        ):
            return None
        if current["table_id"] != prior["table_id"]:
            return None
        new, old = Decimal(current["value"]), Decimal(prior["value"])
        if growth and old <= 0:
            return None
        result = f"{(new - old) / old * 100:.2f}%" if growth else f"{new - old:f}"
        if difference:
            suffix = "percentage points" if current["unit"] == "%" else " ".join(
                filter(None, (current["unit"], current["scale"]))
            )
            if suffix:
                result += f" {suffix}"
        lines.append(f"Computed {'growth' if growth else 'change'} from {prior['year']} to {current['year']}: {result}")
    return "\n".join(lines)
