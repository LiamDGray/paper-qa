"""FastContextExtractor CPU pre-filter for Re-ranking and Contextual Summarization."""

from __future__ import annotations

import re

COMMON_ABBREVIATIONS: set[str] = {
    "al.",
    "approx.",
    "dept.",
    "dr.",
    "e.g.",
    "eq.",
    "eqs.",
    "etc.",
    "fig.",
    "figs.",
    "i.e.",
    "mr.",
    "mrs.",
    "ms.",
    "no.",
    "prof.",
    "ref.",
    "sec.",
    "vol.",
    "vs.",
}

DEFAULT_STOPWORDS: set[str] = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "aren't",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can't",
    "cannot",
    "could",
    "couldn't",
    "did",
    "didn't",
    "do",
    "does",
    "doesn't",
    "doing",
    "don't",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "hadn't",
    "has",
    "hasn't",
    "have",
    "haven't",
    "having",
    "he",
    "he'd",
    "he'll",
    "he's",
    "her",
    "here",
    "here's",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "how's",
    "i",
    "i'd",
    "i'll",
    "i'm",
    "i've",
    "if",
    "in",
    "into",
    "is",
    "isn't",
    "it",
    "it's",
    "its",
    "itself",
    "let's",
    "me",
    "more",
    "most",
    "mustn't",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "ought",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "shan't",
    "she",
    "she'd",
    "she'll",
    "she's",
    "should",
    "shouldn't",
    "so",
    "some",
    "such",
    "than",
    "that",
    "that's",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "there's",
    "these",
    "they",
    "they'd",
    "they'll",
    "they're",
    "they've",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "wasn't",
    "we",
    "we'd",
    "we'll",
    "we're",
    "we've",
    "were",
    "weren't",
    "what",
    "what's",
    "when",
    "when's",
    "where",
    "where's",
    "which",
    "while",
    "who",
    "who's",
    "whom",
    "why",
    "why's",
    "with",
    "won't",
    "would",
    "wouldn't",
    "you",
    "you'd",
    "you'll",
    "you're",
    "you've",
    "your",
    "yours",
    "yourself",
    "yourselves",
}


_INITIAL_LENGTH: int = 2
_MIN_STEM_LEN: int = 3


class FastContextExtractor:
    """Fast CPU sentence extractor using late-interaction token MaxSim scoring."""

    def __init__(
        self,
        max_sentences: int = 3,
        stopwords: set[str] | None = None,
    ) -> None:
        self.max_sentences = max_sentences
        self.stopwords = stopwords if stopwords is not None else DEFAULT_STOPWORDS
        self._boundary_pattern = re.compile(r"([.!?]+)(?:\s+|\Z)|(\n{2,})")
        self._token_pattern = re.compile(r"\b\w+\b")

    def split_sentences(self, text: str) -> list[tuple[int, int, str]]:
        """Split text into sentence spans (start_char, end_char, sentence_text)."""
        if not text.strip():
            return []

        spans: list[tuple[int, int, str]] = []
        start = 0

        for match in self._boundary_pattern.finditer(text):
            punct = match.group(1)
            end = match.end()

            if punct and punct.endswith("."):
                match_start = match.start(1)
                preceding = text[start:match_start].rstrip()
                last_word = (preceding.split()[-1] if preceding.split() else "") + "."
                # Ignore abbreviation or single letter initials (e.g. 'A.')
                if last_word.lower() in COMMON_ABBREVIATIONS or (
                    len(last_word) == _INITIAL_LENGTH and last_word[0].isupper()
                ):
                    continue
                # Ignore decimal numbers like 3.14
                if match_start > 0 and text[match_start - 1].isdigit():
                    after = text[match.end() :]
                    if after and after[0].isdigit():
                        continue

            sent_text = text[start:end].strip()
            if sent_text:
                s_start = text.find(sent_text, start)
                s_end = s_start + len(sent_text)
                spans.append((s_start, s_end, sent_text))
                start = end

        if start < len(text):
            sent_text = text[start:].strip()
            if sent_text:
                s_start = text.find(sent_text, start)
                s_end = s_start + len(sent_text)
                spans.append((s_start, s_end, sent_text))

        return spans

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text into lowercase alphanumeric tokens."""
        return [m.group(0).lower() for m in self._token_pattern.finditer(text)]

    def score_sentence(
        self, query_tokens: list[str], sent_tokens: list[str]
    ) -> float:
        """Score a sentence against query tokens using late-interaction (MaxSim) matching."""
        if not query_tokens or not sent_tokens:
            return 0.0

        # Filter stopwords from query if non-stopwords exist
        filtered_query = [t for t in query_tokens if t not in self.stopwords]
        q_tokens = filtered_query or query_tokens

        total_sim = 0.0
        for q in q_tokens:
            max_sim = 0.0
            for d in sent_tokens:
                if q == d:
                    sim = 1.0
                elif (
                    len(q) >= _MIN_STEM_LEN
                    and len(d) >= _MIN_STEM_LEN
                    and (q.startswith(d) or d.startswith(q))
                ):
                    sim = 0.8 * min(len(q), len(d)) / max(len(q), len(d))
                else:
                    sim = 0.0

                if sim > max_sim:
                    max_sim = sim
                    if max_sim == 1.0:
                        break
            total_sim += max_sim

        return total_sim

    def extract(
        self,
        question: str,
        chunk_text: str,
        max_sentences: int | None = None,
    ) -> str:
        """Extract a clamped window of sentences centered on the top-scoring sentence."""
        k = max_sentences if max_sentences is not None else self.max_sentences
        spans = self.split_sentences(chunk_text)

        # Short chunks preserved unchanged
        if len(spans) <= k:
            return chunk_text

        query_tokens = self.tokenize(question)
        sentence_scores = [
            self.score_sentence(query_tokens, self.tokenize(sent_str))
            for _, _, sent_str in spans
        ]

        best_idx = 0
        best_score = -1.0
        for idx, score in enumerate(sentence_scores):
            if score > best_score:
                best_score = score
                best_idx = idx

        # Calculate clamped window centered on best_idx
        half_before = (k - 1) // 2
        half_after = k - 1 - half_before
        start_idx = best_idx - half_before
        end_idx = best_idx + half_after + 1

        n = len(spans)
        if start_idx < 0:
            end_idx = min(n, end_idx - start_idx)
            start_idx = 0
        elif end_idx > n:
            start_idx = max(0, start_idx - (end_idx - n))
            end_idx = n

        start_char = spans[start_idx][0]
        end_char = spans[end_idx - 1][1]
        return chunk_text[start_char:end_char].strip()


def extract_evidence_context(
    question: str,
    chunk_text: str,
    max_sentences: int = 3,
) -> str:
    """Extract candidate evidence context centered around the highest scoring sentence."""
    extractor = FastContextExtractor(max_sentences=max_sentences)
    return extractor.extract(
        question=question,
        chunk_text=chunk_text,
        max_sentences=max_sentences,
    )
