from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from paperqa.types import Context, Doc, DocDetails, Text

logger = logging.getLogger(__name__)

BOOK_REVIEW_WARNING_TAG = "[BOOK REVIEW / COMMENTARY WARNING]"
_IS_BOOK_REVIEW_ATTR = "is_book_review"
_SYNECDOCHE_WARN_ATTR = "synecdoche_warning"

BOOK_REVIEW_TITLE_PATTERNS = [
    # Book Review(s) / Reviewed / Notes / Forum prefix
    re.compile(
        r"^\s*books?\s+(?:reviews?|reviewed|notes?|forums?)\s*[:\-\u2013\u2014]",
        re.IGNORECASE,
    ),
    # Critical Notice(s) prefix (frequent in philosophy / humanities for book reviews)
    re.compile(r"^\s*critical\s+notices?\s*[:\-\u2013\u2014]", re.IGNORECASE),
    # Review: or Reviews: prefix (e.g. "Review: The Concept of Mind")
    re.compile(r"^\s*reviews?\s*[:\-\u2013\u2014]", re.IGNORECASE),
    # Review Essay(s) prefix
    re.compile(r"^\s*review\s+essays?\s*[:\-\u2013\u2014]", re.IGNORECASE),
    # "Review of <Book> by <Author>" or "[A] Review of <Book>. By <Author>"
    re.compile(
        r"^\s*(?:a\s+)?reviews?\s+of\s+.+?(?:[\s,]+|\.\s+)by\s+.+",
        re.IGNORECASE,
    ),
    # Bracketed or parenthetical [Book Review] / (Book Review)
    re.compile(r"[\[\(]\s*book\s+reviews?\s*[\]\)]", re.IGNORECASE),
    # Suffixes such as ": A Book Review", " - Book Review"
    re.compile(r"[:\-\u2013\u2014]\s*a?\s*book\s+reviews?\s*$", re.IGNORECASE),
]

BOOK_REVIEW_CITATION_PATTERNS = [
    re.compile(
        r"(?:^|[.\s\"'\(])books?\s+(?:reviews?|reviewed|notes?|forums?)\s*[:\-\u2013\u2014]",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[.\s\"'\(])critical\s+notices?\s*[:\-\u2013\u2014]",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[.\s\"'\(])reviews?\s*[:\-\u2013\u2014]",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[.\s\"'\(])review\s+essays?\s*[:\-\u2013\u2014]",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[.\s\"'\(])(?:a\s+)?reviews?\s+of\s+[^.]+?(?:[\s,]+|\.\s+)by\s+[A-Z]",
        re.IGNORECASE,
    ),
    re.compile(r"[\[\(]\s*book\s+reviews?\s*[\]\)]", re.IGNORECASE),
]


def is_book_review(
    title: str | None,
    citation: str | None = None,
    custom_patterns: Sequence[re.Pattern[str] | str] | None = None,
    hook: Callable[[str, str | None], bool] | None = None,
) -> bool:
    """Check whether a title or citation indicates an academic journal book review.

    Prevents synecdoche errors where a commentary, critical notice, or book review
    is misattributed as the primary monograph itself.

    Args:
        title: The work title to evaluate.
        citation: Optional citation string to evaluate if title is ambiguous or missing.
        custom_patterns: Optional list of additional regex patterns (strings or compiled).
        hook: Optional callable hook taking (title, citation) and returning bool.

    Returns:
        True if the item is classified as a book review / secondary commentary, False otherwise.
    """
    if hook is not None and hook(title or "", citation):
        return True

    if custom_patterns:
        for pat in custom_patterns:
            compiled = re.compile(pat, re.IGNORECASE) if isinstance(pat, str) else pat
            if title and compiled.search(title):
                return True
            if citation and compiled.search(citation):
                return True

    if title:
        for pat in BOOK_REVIEW_TITLE_PATTERNS:
            if pat.search(title):
                return True

    if citation:
        for pat in BOOK_REVIEW_CITATION_PATTERNS:
            if pat.search(citation):
                return True

    return False


def extract_title_and_citation_from_target(
    item: Any,
) -> tuple[str | None, str | None]:
    """Extract title and citation from a target (string, Doc, DocDetails, Text, Context)."""
    if isinstance(item, str):
        return item, None

    # Check Context
    if hasattr(item, "text") and hasattr(item.text, "doc"):
        doc = item.text.doc
        return getattr(doc, "title", None), getattr(doc, "citation", None)

    # Check Text
    if hasattr(item, "doc"):
        doc = item.doc
        return getattr(doc, "title", None), getattr(doc, "citation", None)

    # Check Doc / DocDetails
    title = getattr(item, "title", None)
    citation = getattr(item, "citation", None)
    return title, citation


class AntiSynecdocheFilter:
    """Filter to detect, exclude, or flag book reviews and secondary commentaries."""

    def __init__(
        self,
        action: Literal["drop", "warn"] = "drop",
        custom_patterns: Sequence[re.Pattern[str] | str] | None = None,
        is_book_review_hook: Callable[[str, str | None], bool] | None = None,
    ) -> None:
        self.action: Literal["drop", "warn"] = action
        self.custom_patterns = custom_patterns
        self.is_book_review_hook = is_book_review_hook

    @classmethod
    def from_settings(cls, settings: Any) -> AntiSynecdocheFilter | None:
        """Create an AntiSynecdocheFilter instance from settings if enabled, or None."""
        evidence_synecdoche_filter = getattr(
            settings, "evidence_synecdoche_filter", False
        )
        answer_config = getattr(settings, "answer", None)
        if answer_config is not None:
            evidence_synecdoche_filter = evidence_synecdoche_filter or getattr(
                answer_config, "evidence_synecdoche_filter", False
            )

        if not evidence_synecdoche_filter:
            return None

        synecdoche_action: Literal["drop", "warn"] = "drop"
        if getattr(settings, "synecdoche_action", None) == "warn" or (
            answer_config is not None
            and getattr(answer_config, "synecdoche_action", None) == "warn"
        ):
            synecdoche_action = "warn"
        elif getattr(settings, "synecdoche_action", None) in {"drop", "warn"}:
            synecdoche_action = settings.synecdoche_action
        elif answer_config is not None and getattr(
            answer_config, "synecdoche_action", None
        ) in {"drop", "warn"}:
            synecdoche_action = answer_config.synecdoche_action

        return cls(action=synecdoche_action)

    def is_book_review(
        self, item: str | Doc | DocDetails | Text | Context | Any
    ) -> bool:
        """Check if an item is a book review / secondary commentary."""
        if getattr(item, "is_book_review", False) is True:
            return True

        doc = getattr(item, "doc", None)
        if doc is not None and getattr(doc, "is_book_review", False) is True:
            return True

        if (
            hasattr(item, "text")
            and hasattr(item.text, "doc")
            and getattr(item.text.doc, "is_book_review", False) is True
        ):
            return True

        title, citation = extract_title_and_citation_from_target(item)
        return is_book_review(
            title=title,
            citation=citation,
            custom_patterns=self.custom_patterns,
            hook=self.is_book_review_hook,
        )

    def apply_to_matches(self, matches: Sequence[Text]) -> list[Text]:
        """Apply the configured synecdoche action to evidence matches."""
        if self.action == "drop":
            return [m for m in matches if not self.is_book_review(m)]
        return self.filter_texts(matches, action="warn")

    def apply_to_contexts(self, contexts: Sequence[Context]) -> list[Context]:
        """Apply the configured synecdoche action to gathered contexts."""
        return self.filter_contexts(contexts)

    def filter_texts(
        self,
        texts: Sequence[Text],
        action: Literal["drop", "warn"] | None = None,
    ) -> list[Text]:
        """Apply synecdoche policy to a list of Text chunks."""
        chosen_action = action or self.action
        output: list[Text] = []
        for t in texts:
            if self.is_book_review(t):
                if chosen_action == "drop":
                    continue
                if chosen_action == "warn":
                    warned_t = t.model_copy(deep=True)
                    if not warned_t.text.startswith(BOOK_REVIEW_WARNING_TAG):
                        warned_t.text = f"{BOOK_REVIEW_WARNING_TAG} {warned_t.text}"
                    setattr(warned_t, _IS_BOOK_REVIEW_ATTR, True)
                    setattr(warned_t, _SYNECDOCHE_WARN_ATTR, BOOK_REVIEW_WARNING_TAG)
                    output.append(warned_t)
                    continue
            output.append(t)
        return output

    def filter_contexts(
        self,
        contexts: Sequence[Context],
        action: Literal["drop", "warn"] | None = None,
    ) -> list[Context]:
        """Apply synecdoche policy to a list of Contexts."""
        chosen_action = action or self.action
        output: list[Context] = []
        for c in contexts:
            if self.is_book_review(c) or self.is_book_review(c.text):
                if chosen_action == "drop":
                    continue
                if chosen_action == "warn":
                    warned_c = c.model_copy(deep=True)
                    if not warned_c.context.startswith(BOOK_REVIEW_WARNING_TAG):
                        warned_c.context = (
                            f"{BOOK_REVIEW_WARNING_TAG} {warned_c.context}"
                        )
                    if not warned_c.text.text.startswith(BOOK_REVIEW_WARNING_TAG):
                        warned_c.text.text = (
                            f"{BOOK_REVIEW_WARNING_TAG} {warned_c.text.text}"
                        )
                    setattr(warned_c, _IS_BOOK_REVIEW_ATTR, True)
                    setattr(warned_c, _SYNECDOCHE_WARN_ATTR, BOOK_REVIEW_WARNING_TAG)
                    setattr(warned_c.text, _IS_BOOK_REVIEW_ATTR, True)
                    setattr(
                        warned_c.text, _SYNECDOCHE_WARN_ATTR, BOOK_REVIEW_WARNING_TAG
                    )
                    output.append(warned_c)
                    continue
            output.append(c)
        return output
