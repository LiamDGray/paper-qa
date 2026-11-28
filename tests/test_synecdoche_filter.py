from __future__ import annotations

import pytest

from paperqa.contrib.synecdoche import (
    BOOK_REVIEW_WARNING_TAG,
    AntiSynecdocheFilter,
    is_book_review,
)
from paperqa.docs import Docs
from paperqa.settings import Settings
from paperqa.types import DocDetails, Text


def test_is_book_review_detected_patterns() -> None:
    # Assert detection of common academic journal book review patterns in titles/citations
    review_titles = [
        "Book Review: The Origins of Totalitarianism",
        "Review of Thinking, Fast and Slow by Daniel Kahneman",
        "Critical Notice: The Structure of Scientific Revolutions",
        "Book Reviews : The Structure of Scientific Revolutions. By Thomas S. Kuhn",
        "Review: The Concept of Mind",
        "Book Review - The Origins of Totalitarianism",
        "Book Reviews: The Structure of Scientific Revolutions",
        "Critical Notices: The Structure of Scientific Revolutions",
        "Books Reviewed: Knowledge and Its Limits",
        "Review Essay: The Origins of Totalitarianism",
        "Thinking, Fast and Slow [Book Review]",
        "Thinking, Fast and Slow (Book Review)",
    ]
    for title in review_titles:
        assert is_book_review(
            title
        ), f"Expected '{title}' to be detected as book review"


def test_genuine_monographs_not_flagged() -> None:
    # Assert that genuine monograph titles without review markers are NOT flagged
    genuine_titles = [
        "The Origins of Totalitarianism",
        "Thinking, Fast and Slow",
        "A Review of Neural Architecture Search",  # literature review, not book review
        "An Overview of Deep Learning Techniques",
        "Review of Clinical Trials in Oncology",  # survey / field review, no "by <Author>"
        "The Concept of Mind",
        "The Structure of Scientific Revolutions",
    ]
    for title in genuine_titles:
        assert not is_book_review(
            title
        ), f"Expected '{title}' NOT to be detected as book review"


def test_is_book_review_citation_detection() -> None:
    # Review pattern in citation even when title is ambiguous or primary
    assert is_book_review(
        title="Thinking, Fast and Slow",
        citation="Smith, J. (2012). Review of Thinking, Fast and Slow by Daniel Kahneman. Mind, 121(483), 100-105.",
    )
    assert is_book_review(
        title="",
        citation="Book Review: The Origins of Totalitarianism. Political Theory, 1952.",
    )
    assert not is_book_review(
        title="Thinking, Fast and Slow",
        citation="Kahneman, D. (2011). Thinking, Fast and Slow. Farrar, Straus and Giroux.",
    )


def test_anti_synecdoche_filter_unit() -> None:
    doc_review = DocDetails(
        docname="review2012",
        dockey="review2012",
        title="Review of Thinking, Fast and Slow by Daniel Kahneman",
        citation="Smith, J. (2012). Review of Thinking, Fast and Slow by Daniel Kahneman.",
    )
    doc_monograph = DocDetails(
        docname="kahneman2011",
        dockey="kahneman2011",
        title="Thinking, Fast and Slow",
        citation="Kahneman, D. (2011). Thinking, Fast and Slow.",
    )

    text_review = Text(
        text="This book review critiques Kahneman's dual-system model.",
        name="review2012-0",
        doc=doc_review,
    )
    text_monograph = Text(
        text="System 1 operates automatically and quickly, with little or no effort.",
        name="kahneman2011-0",
        doc=doc_monograph,
    )

    asf = AntiSynecdocheFilter()
    assert asf.is_book_review(text_review) is True
    assert asf.is_book_review(text_monograph) is False

    # Filter with action="drop"
    dropped = asf.filter_texts([text_review, text_monograph], action="drop")
    assert len(dropped) == 1
    assert dropped[0].name == text_monograph.name

    # Filter with action="warn"
    warned = asf.filter_texts([text_review, text_monograph], action="warn")
    assert len(warned) == 2
    warned_review = next(t for t in warned if t.name == text_review.name)
    assert BOOK_REVIEW_WARNING_TAG in warned_review.text
    assert getattr(warned_review, "is_book_review", False) is True


@pytest.mark.asyncio
async def test_evidence_retrieval_synecdoche_action_drop() -> None:
    doc_review = DocDetails(
        docname="kuhn_review",
        dockey="kuhn_review",
        title="Critical Notice: The Structure of Scientific Revolutions",
        citation="Reviewer, A. Critical Notice: The Structure of Scientific Revolutions.",
    )
    doc_clean = DocDetails(
        docname="kuhn1962",
        dockey="kuhn1962",
        title="The Structure of Scientific Revolutions",
        citation="Kuhn, T. S. (1962). The Structure of Scientific Revolutions.",
    )
    text_review = Text(
        text="A critical notice discussing paradigm shifts.",
        name="kuhn_review-0",
        doc=doc_review,
    )
    text_clean = Text(
        text="Paradigms gain their status because they are more successful than their competitors.",
        name="kuhn1962-0",
        doc=doc_clean,
    )

    docs = Docs(
        docs={
            doc_review.dockey: doc_review,
            doc_clean.dockey: doc_clean,
        },
        texts=[text_review, text_clean],
        docnames={doc_review.docname, doc_clean.docname},
    )

    settings = Settings()
    settings.answer.evidence_skip_summary = True
    settings.answer.evidence_retrieval = False
    settings.evidence_synecdoche_filter = True
    settings.synecdoche_action = "drop"

    session = await docs.aget_evidence(
        "How do paradigm shifts occur?", settings=settings
    )
    assert len(session.contexts) == 1
    assert session.contexts[0].text.name == text_clean.name
    assert all(c.text.name != text_review.name for c in session.contexts)


@pytest.mark.asyncio
async def test_evidence_retrieval_synecdoche_action_warn() -> None:
    doc_review = DocDetails(
        docname="arendt_review",
        dockey="arendt_review",
        title="Book Review: The Origins of Totalitarianism",
        citation="Reviewer, B. Book Review: The Origins of Totalitarianism.",
    )
    doc_clean = DocDetails(
        docname="arendt1951",
        dockey="arendt1951",
        title="The Origins of Totalitarianism",
        citation="Arendt, H. (1951). The Origins of Totalitarianism.",
    )
    text_review = Text(
        text="Review assessing Arendt's analysis of imperialism and totalitarianism.",
        name="arendt_review-0",
        doc=doc_review,
    )
    text_clean = Text(
        text="Totalitarianism differs essentially from other forms of political oppression.",
        name="arendt1951-0",
        doc=doc_clean,
    )

    docs = Docs(
        docs={
            doc_review.dockey: doc_review,
            doc_clean.dockey: doc_clean,
        },
        texts=[text_review, text_clean],
        docnames={doc_review.docname, doc_clean.docname},
    )

    settings = Settings()
    settings.answer.evidence_skip_summary = True
    settings.answer.evidence_retrieval = False
    settings.evidence_synecdoche_filter = True
    settings.synecdoche_action = "warn"

    session = await docs.aget_evidence("What is totalitarianism?", settings=settings)
    assert len(session.contexts) == 2

    review_context = next(
        c for c in session.contexts if c.text.name == text_review.name
    )
    assert BOOK_REVIEW_WARNING_TAG in review_context.context
    assert BOOK_REVIEW_WARNING_TAG in review_context.text.text
    assert getattr(review_context, "is_book_review", False) is True
    assert (
        getattr(review_context, "synecdoche_warning", None) == BOOK_REVIEW_WARNING_TAG
    )


@pytest.mark.asyncio
async def test_evidence_retrieval_synecdoche_filter_disabled_by_default() -> None:
    doc_review = DocDetails(
        docname="arendt_review",
        dockey="arendt_review",
        title="Book Review: The Origins of Totalitarianism",
        citation="Reviewer, B. Book Review: The Origins of Totalitarianism.",
    )
    text_review = Text(
        text="Review assessing Arendt's analysis.",
        name="arendt_review-0",
        doc=doc_review,
    )

    docs = Docs(
        docs={doc_review.dockey: doc_review},
        texts=[text_review],
        docnames={doc_review.docname},
    )

    settings = Settings()
    settings.answer.evidence_skip_summary = True
    settings.answer.evidence_retrieval = False

    session = await docs.aget_evidence("What is totalitarianism?", settings=settings)
    assert len(session.contexts) == 1
    assert BOOK_REVIEW_WARNING_TAG not in session.contexts[0].context
    assert getattr(session.contexts[0], "is_book_review", None) is None
