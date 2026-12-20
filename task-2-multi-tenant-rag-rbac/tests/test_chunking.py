"""Unit tests for deterministic document chunking."""

from __future__ import annotations

import pytest

from src.chunking import chunk_document


class TestChunking:
    """Comprehensive tests for chunk_document()."""

    def test_normal_document_chunking_and_offsets(self) -> None:
        text = (
            "Paragraph one introduces the multi-tenant architecture and security model.\n\n"
            "Paragraph two explains role-based access control and department isolation.\n\n"
            "Paragraph three covers deterministic chunking and vector indexing."
        )
        chunks = chunk_document("document_001", text, chunk_size=80, chunk_overlap=15)

        assert len(chunks) >= 2
        for idx, chunk in enumerate(chunks):
            assert chunk.doc_id == "document_001"
            assert chunk.chunk_index == idx
            assert chunk.chunk_id == f"document_001::chunk_{idx:04d}"
            assert text[chunk.char_start : chunk.char_end] == chunk.text

    def test_deterministic_chunk_ids_and_output(self) -> None:
        text = "Alpha beta gamma delta. " * 25
        first = chunk_document("doc_det", text, chunk_size=100, chunk_overlap=20)
        second = chunk_document("doc_det", text, chunk_size=100, chunk_overlap=20)
        assert first == second

    @pytest.mark.parametrize("bad_text", ["", "   ", "\n\t\n"])
    def test_empty_text_rejected(self, bad_text: str) -> None:
        with pytest.raises(ValueError):
            chunk_document("doc_1", bad_text)

    @pytest.mark.parametrize("bad_doc_id", ["", "   "])
    def test_empty_doc_id_rejected(self, bad_doc_id: str) -> None:
        with pytest.raises(ValueError):
            chunk_document(bad_doc_id, "Valid document text.")

    @pytest.mark.parametrize("bad_size", [0, -1, -100])
    def test_invalid_chunk_size_rejected(self, bad_size: int) -> None:
        with pytest.raises(ValueError):
            chunk_document("doc_1", "Valid text.", chunk_size=bad_size, chunk_overlap=0)

    @pytest.mark.parametrize("bad_overlap", [-1, 50, 100])
    def test_invalid_overlap_rejected(self, bad_overlap: int) -> None:
        with pytest.raises(ValueError):
            chunk_document("doc_1", "Valid text.", chunk_size=50, chunk_overlap=bad_overlap)

    def test_overlapping_chunk_boundaries(self) -> None:
        words = [f"word{i:03d}" for i in range(40)]
        text = " ".join(words)
        chunks = chunk_document("doc_ov", text, chunk_size=60, chunk_overlap=20)
        assert len(chunks) > 1
        for i in range(len(chunks) - 1):
            # Next chunk starts before or near the end of current chunk due to overlap
            assert chunks[i + 1].char_start < chunks[i].char_end

    def test_source_text_preserved(self) -> None:
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        chunks = chunk_document("doc_pres", text, chunk_size=25, chunk_overlap=5)
        # Every non-whitespace token in original text appears in at least one chunk
        combined = " ".join(c.text for c in chunks)
        for token in text.split():
            assert token in combined

    def test_small_document_single_chunk(self) -> None:
        text = "Short policy note."
        chunks = chunk_document("doc_small", text, chunk_size=500, chunk_overlap=50)
        assert len(chunks) == 1
        assert chunks[0].chunk_id == "doc_small::chunk_0000"
        assert chunks[0].char_start == 0
        assert chunks[0].char_end == len(text)
        assert chunks[0].text == text

    def test_large_document_behavior(self) -> None:
        paragraph = "Enterprise security requires strict tenant isolation. " * 10
        text = "\n\n".join([paragraph.strip() for _ in range(25)])
        chunks = chunk_document("doc_large", text, chunk_size=500, chunk_overlap=50)
        assert len(chunks) > 10
        for chunk in chunks:
            assert len(chunk.text) <= 500
            assert text[chunk.char_start : chunk.char_end] == chunk.text
