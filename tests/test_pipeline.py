import fitz
import numpy as np
import pytest

from finrag import config, graph, index, parse_chunk, retrieve, tables


class FixtureEncoder:
    def encode(self, passages, **kwargs):
        def vector(text):
            if "revenue" in text.casefold():
                return [1., 0.]
            return [0., 1.]

        if isinstance(passages, str):
            return np.array(vector(passages), dtype=np.float32)
        return np.array([vector(text) for text in passages], dtype=np.float32)


def test_pdf_schema_and_references(tmp_path):
    pdf = tmp_path / "sample.pdf"
    with fitz.open() as document:
        page = document.new_page()
        page.insert_text((72, 110), "12. Revenue", fontsize=18)
        page.insert_text((72, 140), "See Notes 13 and 14. See Note 15(a) (see note 16).")
        document.save(pdf)
    parse_chunk.build(pdf, tmp_path, FixtureEncoder)
    chunks = config.load_chunks(tmp_path)
    assert chunks
    for chunk in chunks:
        assert isinstance(chunk["section_path"], list) and chunk["section_path"]
        assert chunk["id"].startswith("c")
        assert 1 <= chunk["page_start"] <= chunk["page_end"] <= 1
        assert chunk["type"] in {"text", "table"}
        assert chunk["text"].strip()
        assert chunk["type"] == "table" or len(chunk["text"].split()) <= 400
    assert chunks[0]["refs"] == ["13", "14", "15", "16"]
    assert chunks[0]["note_id"] == "12"


@pytest.fixture
def chunks():
    return [
        dict(id="c0001", type="text", text="Revenue policies are in Note 12. See Note 99.",
             section_path=["Statements"], page_start=1, page_end=1, refs=["12", "99"]),
        dict(id="c0002", type="text", text="Revenue recognition policies.",
             section_path=["Notes", "12. Revenue"], page_start=2, page_end=2, refs=[], note_id="12"),
        dict(id="c0003", type="table", text="Total revenue in thousands",
             section_path=["Notes", "12. Revenue"], page_start=2, page_end=2, refs=[], note_id="12",
             rows=[["Rs. in 000", "2023", "2022"], ["Total revenue", "1,234", "1,000"]]),
    ]


def test_index_graph_and_expansion(tmp_path, chunks, monkeypatch, caplog):
    import spacy

    monkeypatch.setattr(spacy, "load", lambda *args, **kwargs: spacy.blank("en"))
    config.save_json(tmp_path / "document.json", {"title": "Fixture"})
    model = FixtureEncoder()
    index.build(tmp_path, chunks, model)
    search = index.Index(tmp_path, model)
    for question in ("Revenue policies?", "Total revenue 2023?", "Where is revenue recognized?"):
        assert "c0002" in [identifier for identifier, _ in search.search(question, 5)]
    graph.build(tmp_path, chunks)
    network = graph.load(tmp_path)
    for chunk in chunks:
        for reference in chunk["refs"]:
            matching = [target["id"] for target in chunks if target.get("note_id") == reference]
            if matching:
                assert any(network.has_edge(chunk["id"], target, "REFERS_TO") for target in matching)
    assert "unresolved reference to Note 99" in caplog.text
    assert retrieve.expand(network, ["c0001"]) == ["c0002", "c0003"]


def test_table_values_and_growth(tmp_path, chunks):
    tables.build(tmp_path, chunks)
    assert tables.number("(Rs. 1,234)") == ("-1234", "RS")
    assert tables.number("(12.5%)") == ("-12.5", "%")
    assert "1,234 (RS thousand) [c0003, p.2]" in tables.lookup(tmp_path, "Total revenue 2023?")
    assert "23.40%" in tables.lookup(tmp_path, "Revenue growth from 2022 to 2023?")
