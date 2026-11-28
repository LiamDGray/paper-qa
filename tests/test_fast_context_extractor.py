"""Unit tests for FastContextExtractor CPU pre-filter for RCS."""

import asyncio
from unittest.mock import patch

import pytest

from paperqa.contrib.context import FastContextExtractor, extract_evidence_context
from paperqa.docs import Docs
from paperqa.settings import AnswerSettings, Settings
from paperqa.types import Doc, Text


def test_split_sentences_spans():
    extractor = FastContextExtractor(max_sentences=3)
    text = (
        "Recent advances in deep learning have transformed NLP. "
        "Specifically, models like BERT and GPT-3 achieved strong results. "
        "However, their computational cost remains high! "
        "In this work, we propose FastContextExtractor. "
        "Does it reduce prompt length? Yes, by up to 75%."
    )
    spans = extractor.split_sentences(text)
    assert len(spans) >= 5
    for start, end, sent_text in spans:
        assert text[start:end].strip() == sent_text
        assert len(sent_text) > 0


def test_score_sentence_token_overlap_late_interaction():
    extractor = FastContextExtractor(max_sentences=3)
    query_tokens = extractor.tokenize("CRISPR Cas9 gene editing efficiency")

    s1_tokens = extractor.tokenize(
        "We measured high CRISPR Cas9 gene editing efficiency across cell cultures."
    )
    s2_tokens = extractor.tokenize(
        "Background details on unrelated cellular sequencing protocols."
    )
    s3_tokens = extractor.tokenize("Editing efficiency was observed at modest levels.")

    score_s1 = extractor.score_sentence(query_tokens, s1_tokens)
    score_s2 = extractor.score_sentence(query_tokens, s2_tokens)
    score_s3 = extractor.score_sentence(query_tokens, s3_tokens)

    assert score_s1 > score_s3 > score_s2
    assert score_s2 == 0.0


def test_clamped_sentence_window_centering():
    extractor = FastContextExtractor(max_sentences=3)
    # 7 distinct sentences
    sentences = [
        "First sentence introduces the general background.",
        "Second sentence discusses prior classical techniques.",
        "Third sentence points out issues with current approaches.",
        "Fourth sentence reveals the key finding on quantum supremacy.",
        "Fifth sentence details the experimental setup.",
        "Sixth sentence provides secondary analysis.",
        "Seventh sentence concludes the study.",
    ]
    chunk = " ".join(sentences)

    # Question targeting the fourth sentence (index 3)
    # Centered window with max_sentences=3 should be indices [2, 3, 4]
    res_center = extractor.extract(
        question="quantum supremacy key finding",
        chunk_text=chunk,
        max_sentences=3,
    )
    assert "Third sentence" in res_center
    assert "Fourth sentence reveals the key finding on quantum supremacy." in res_center
    assert "Fifth sentence" in res_center
    assert "First sentence" not in res_center
    assert "Seventh sentence" not in res_center

    # Question targeting the first sentence (index 0) -> clamped at start [0, 1, 2]
    res_start = extractor.extract(
        question="general background introduces",
        chunk_text=chunk,
        max_sentences=3,
    )
    assert "First sentence introduces the general background." in res_start
    assert "Second sentence" in res_start
    assert "Third sentence" in res_start
    assert "Fourth sentence" not in res_start

    # Question targeting the seventh sentence (index 6) -> clamped at end [4, 5, 6]
    res_end = extractor.extract(
        question="Seventh concludes study",
        chunk_text=chunk,
        max_sentences=3,
    )
    assert "Fifth sentence" in res_end
    assert "Sixth sentence" in res_end
    assert "Seventh sentence concludes the study." in res_end
    assert "Third sentence" not in res_end


def test_preserves_short_chunks_unchanged():
    short_chunk_1 = "Only a single sentence in this chunk."
    assert (
        extract_evidence_context("question", short_chunk_1, max_sentences=3)
        == short_chunk_1
    )

    short_chunk_2 = "Sentence one here. Sentence two here."
    assert (
        extract_evidence_context("question", short_chunk_2, max_sentences=3)
        == short_chunk_2
    )

    short_chunk_3 = "Sentence one! Sentence two? Sentence three."
    assert (
        extract_evidence_context("question", short_chunk_3, max_sentences=3)
        == short_chunk_3
    )


def test_reduces_length_on_long_chunks_and_retains_evidence():
    filler = (
        "The standard protocol requires repeated calibration under controlled laboratory conditions. "
        "Each trial was conducted using calibrated instruments to minimize measurement error. "
        "Observations were recorded at regular five minute intervals across multiple sensors. "
        "Preliminary tests demonstrated consistent baseline readings throughout the facility. "
        "Ambient temperature and humidity were monitored continuously to prevent confounding effects. "
    )
    target = (
        "Critically, catalyst formulation Alpha-7 achieved an exceptional 99.4% yield under ambient conditions. "
        "This confirms that Alpha-7 drastically outperforms conventional alternatives in both speed and yield. "
    )
    long_text = (filler * 5) + target + (filler * 5)

    word_count_original = len(long_text.split())
    assert word_count_original >= 500

    extracted = extract_evidence_context(
        question="What yield was achieved by catalyst formulation Alpha-7?",
        chunk_text=long_text,
        max_sentences=3,
    )
    word_count_extracted = len(extracted.split())

    # Assert token/word length reduction >= 50%
    reduction = (word_count_original - word_count_extracted) / word_count_original
    assert reduction >= 0.50, f"Expected >= 50% reduction, got {reduction:.2%}"

    # Assert key evidence is preserved
    assert (
        "catalyst formulation Alpha-7 achieved an exceptional 99.4% yield" in extracted
    )


def test_settings_fast_context_prefilter_defaults_and_overrides():
    # Defaults
    settings_default = Settings()
    assert settings_default.evidence_fast_context_prefilter is False
    assert settings_default.answer.evidence_fast_context_prefilter is False
    assert settings_default.fast_context_max_sentences == 3
    assert settings_default.answer.fast_context_max_sentences == 3

    # Direct override on Settings
    settings_custom = Settings(
        evidence_fast_context_prefilter=True,
        fast_context_max_sentences=2,
    )
    assert settings_custom.evidence_fast_context_prefilter is True
    assert settings_custom.answer.evidence_fast_context_prefilter is True
    assert settings_custom.fast_context_max_sentences == 2
    assert settings_custom.answer.fast_context_max_sentences == 2

    # Override on AnswerSettings
    answer_settings = AnswerSettings(
        evidence_fast_context_prefilter=True,
        fast_context_max_sentences=4,
    )
    settings_from_ans = Settings(answer=answer_settings)
    assert settings_from_ans.answer.evidence_fast_context_prefilter is True
    assert settings_from_ans.evidence_fast_context_prefilter is True
    assert settings_from_ans.answer.fast_context_max_sentences == 4
    assert settings_from_ans.fast_context_max_sentences == 4


@pytest.mark.asyncio
async def test_docs_aget_evidence_prefilter_disabled_untouched():
    docs = Docs()
    doc = Doc(docname="test_doc", dockey="d1", citation="Test Citation (2024)")
    long_text = (
        "Sentence 1 discusses general background. "
        "Sentence 2 discusses related work in detail. "
        "Sentence 3 describes the dataset collection process. "
        "Sentence 4 reveals the primary result: model achieved 98% accuracy. "
        "Sentence 5 describes error cases and limitations. "
        "Sentence 6 discusses future work."
    )
    chunk = Text(text=long_text, name="chunk1", doc=doc)
    docs.docs[doc.dockey] = doc
    docs.texts = [chunk]

    settings = Settings(
        evidence_fast_context_prefilter=False,
        answer=AnswerSettings(evidence_retrieval=False),
    )

    captured_texts: list[str] = []

    async def fake_map_fxn_summary(**kwargs):
        await asyncio.sleep(0)
        captured_texts.append(kwargs["text"].text)
        return None, []

    with patch("paperqa.docs.map_fxn_summary", side_effect=fake_map_fxn_summary):
        await docs.aget_evidence(
            "What is the model accuracy?",
            settings=settings,
        )

    assert len(captured_texts) == 1
    # Candidate text should be completely untouched
    assert captured_texts[0] == long_text


@pytest.mark.asyncio
async def test_docs_aget_evidence_prefilter_enabled_prefiltered():
    docs = Docs()
    doc = Doc(docname="test_doc", dockey="d1", citation="Test Citation (2024)")
    long_text = (
        "Sentence 1 discusses general background. "
        "Sentence 2 discusses related work in detail. "
        "Sentence 3 describes the dataset collection process. "
        "Sentence 4 reveals the primary result: model achieved 98% accuracy. "
        "Sentence 5 describes error cases and limitations. "
        "Sentence 6 discusses future work."
    )
    chunk = Text(text=long_text, name="chunk1", doc=doc)
    docs.docs[doc.dockey] = doc
    docs.texts = [chunk]

    settings = Settings(
        evidence_fast_context_prefilter=True,
        fast_context_max_sentences=2,
        answer=AnswerSettings(evidence_retrieval=False),
    )

    captured_texts: list[str] = []

    async def fake_map_fxn_summary(**kwargs):
        await asyncio.sleep(0)
        captured_texts.append(kwargs["text"].text)
        return None, []

    with patch("paperqa.docs.map_fxn_summary", side_effect=fake_map_fxn_summary):
        await docs.aget_evidence(
            "What is the model accuracy?",
            settings=settings,
        )

    assert len(captured_texts) == 1
    # Candidate text should be pre-filtered and contain the target evidence
    assert captured_texts[0] != long_text
    assert "model achieved 98% accuracy" in captured_texts[0]
    # Length should be significantly shorter than the 6 sentences
    assert len(captured_texts[0].split()) < len(long_text.split())
