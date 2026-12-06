"""Lexical, n-gram, and lightweight semantic similarity utilities."""

import math
import re
from collections import Counter

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "over",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "under",
        "up",
        "use",
        "used",
        "using",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
    }
)

CITATION_PATTERN = re.compile(r"\[S(\d+)\]", re.IGNORECASE)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def _light_stem(token: str) -> str:
    """Apply conservative suffix normalization without aggressive over-stemming."""
    if len(token) <= 4:
        return token
    for suffix in ("ings", "ment", "tion", "ation", "ities", "ity", "ing", "ied", "ies", "ed", "es", "ly", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            if suffix == "ied":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def strip_citations(text: str) -> str:
    """Remove inline [S#] citation markers for clean text comparison."""
    return re.sub(r"\s*\[S\d+\]", "", text, flags=re.IGNORECASE).strip()


def tokenize(text: str, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenize text into normalized content tokens."""
    cleaned = strip_citations(text).lower()
    raw_tokens = TOKEN_PATTERN.findall(cleaned)
    result: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        result.append(_light_stem(tok) if stem else tok)
    return result


def jaccard_similarity(tokens_a: list[str] | set[str], tokens_b: list[str] | set[str]) -> float:
    """Compute Jaccard overlap between two token collections."""
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def question_similarity(q1: str, q2: str) -> float:
    """Measure overlap between two planner questions for deduplication."""
    t1 = tokenize(q1, remove_stopwords=True, stem=True)
    t2 = tokenize(q2, remove_stopwords=True, stem=True)
    if not t1 or not t2:
        return 0.0
    set1, set2 = set(t1), set(t2)
    jacc = len(set1 & set2) / len(set1 | set2)
    containment = len(set1 & set2) / min(len(set1), len(set2))
    return 0.65 * jacc + 0.35 * containment


def lexical_overlap_score(claim: str, quote: str) -> float:
    """Compute directional lexical overlap from claim to supporting quote.

    Uses weighted blend of:
    - Content-token containment (how much of the claim's content words appear in the quote)
    - Content-token bigram containment
    - Jaccard similarity (mild penalty for completely unrelated extra tokens)
    """
    claim_tokens = tokenize(claim, remove_stopwords=True, stem=True)
    quote_tokens = tokenize(quote, remove_stopwords=True, stem=True)
    if not claim_tokens or not quote_tokens:
        return 0.0

    claim_set = set(claim_tokens)
    quote_set = set(quote_tokens)
    token_containment = len(claim_set & quote_set) / len(claim_set)

    claim_bigrams = set(zip(claim_tokens, claim_tokens[1:], strict=False))
    quote_bigrams = set(zip(quote_tokens, quote_tokens[1:], strict=False))
    if claim_bigrams and quote_bigrams:
        bigram_containment = len(claim_bigrams & quote_bigrams) / len(claim_bigrams)
    else:
        bigram_containment = token_containment

    jacc = len(claim_set & quote_set) / len(claim_set | quote_set)
    score = 0.65 * token_containment + 0.20 * bigram_containment + 0.15 * jacc
    return round(min(1.0, max(0.0, score)), 4)


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    """Build character n-gram frequency map for morphological/semantic similarity."""
    normalized = re.sub(r"\s+", " ", strip_citations(text).lower()).strip()
    if len(normalized) < n:
        return Counter([normalized]) if normalized else Counter()
    return Counter(normalized[i : i + n] for i in range(len(normalized) - n + 1))


def _cosine_counter(c1: Counter[str], c2: Counter[str]) -> float:
    """Compute cosine similarity between two sparse frequency counters."""
    if not c1 or not c2:
        return 0.0
    dot = sum(val * c2[key] for key, val in c1.items() if key in c2)
    if dot == 0:
        return 0.0
    norm1 = math.sqrt(sum(v * v for v in c1.values()))
    norm2 = math.sqrt(sum(v * v for v in c2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def semantic_overlap_score(claim: str, quote: str) -> float:
    """Deterministic semantic-proxy overlap using subword n-grams + stemmed token cosine.

    Captures morphological variants, compound technical terms, and partial paraphrases
    without requiring heavy external embedding models.
    """
    claim_clean = strip_citations(claim)
    quote_clean = strip_citations(quote)
    if not claim_clean or not quote_clean:
        return 0.0

    tri_cos = _cosine_counter(_char_ngrams(claim_clean, 3), _char_ngrams(quote_clean, 3))
    quad_cos = _cosine_counter(_char_ngrams(claim_clean, 4), _char_ngrams(quote_clean, 4))

    claim_tok = Counter(tokenize(claim_clean, remove_stopwords=True, stem=True))
    quote_tok = Counter(tokenize(quote_clean, remove_stopwords=True, stem=True))
    tok_cos = _cosine_counter(claim_tok, quote_tok)

    score = 0.50 * tok_cos + 0.30 * tri_cos + 0.20 * quad_cos
    return round(min(1.0, max(0.0, score)), 4)


def extract_citations(sentence: str) -> list[str]:
    """Extract normalized source IDs like ['S1', 'S2'] preserving first-seen order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_PATTERN.finditer(sentence):
        sid = f"S{int(match.group(1))}"
        if sid not in seen:
            seen.add(sid)
            ordered.append(sid)
    return ordered


def split_report_sentences(report_text: str) -> list[str]:
    """Split a markdown report into auditable claim sentences.

    Skips markdown headings (# ...), horizontal rules, and trailing References/Sources sections.
    Handles common abbreviations and decimal numbers without false splits.
    """
    lines = report_text.splitlines()
    body_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            body_lines.append("")
            continue
        # Stop before a trailing Sources / References section
        if re.match(r"^#{1,4}\s*(sources|references|citations)\s*$", stripped, re.IGNORECASE):
            break
        # Skip markdown headings & dividers from sentence audit
        if stripped.startswith("#") or re.match(r"^[-*_]{3,}$", stripped):
            continue
        # Strip leading markdown bullet/numbered list marker
        cleaned_line = re.sub(r"^(?:[-*+]|\d+\.)\s+", "", stripped)
        body_lines.append(cleaned_line)

    # Protect abbreviations and decimals before splitting
    text = " ".join(part for part in body_lines if part)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    protected = text
    abbreviations = ("e.g.", "i.e.", "U.S.", "E.U.", "Dr.", "Mr.", "Ms.", "vs.", "etc.", "Art.", "Sec.")
    for idx, abbr in enumerate(abbreviations):
        protected = protected.replace(abbr, f"__ABBR{idx}__")
    # Protect decimal numbers like 3.14 or 2024.1
    protected = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", protected)

    # Split on sentence-ending punctuation, but do not split right before an inline [S#] tag
    raw_parts = re.split(r"(?<=[.!?])\s+(?!\[S\d+\])(?=[A-Z0-9\"'(\[])", protected)

    sentences: list[str] = []
    for part in raw_parts:
        restored = part.replace("__DOT__", ".")
        for idx, abbr in enumerate(abbreviations):
            restored = restored.replace(f"__ABBR{idx}__", abbr)
        restored = restored.strip()
        if len(restored) >= 8:
            sentences.append(restored)
    return sentences
