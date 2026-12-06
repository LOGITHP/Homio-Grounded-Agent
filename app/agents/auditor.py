"""Grounding Auditor (Critic/Verifier) enforcing sentence-level citation and overlap thresholds."""

from app.memory.shared_memory import SharedMemory
from app.schemas import AuditReport, GroundingStatus, SentenceAudit
from app.utils.text_similarity import (
    extract_citations,
    lexical_overlap_score,
    semantic_overlap_score,
    split_report_sentences,
)


class GroundingAuditor:
    """Verifies every report sentence against stored quotes in SharedMemory."""

    def __init__(
        self,
        lexical_threshold: float = 0.22,
        semantic_threshold: float = 0.28,
        combined_threshold: float = 0.25,
        strict_blocking: bool = True,
    ) -> None:
        self.lexical_threshold = lexical_threshold
        self.semantic_threshold = semantic_threshold
        self.combined_threshold = combined_threshold
        self.strict_blocking = strict_blocking

    def audit(self, report_text: str, memory: SharedMemory) -> AuditReport:
        """Audit each sentence for citation presence, valid source ID, and quote overlap."""
        sentences = split_report_sentences(report_text)
        counts: dict[GroundingStatus, int] = {
            "ok": 0,
            "uncited": 0,
            "unknown_id": 0,
            "unsupported": 0,
        }
        results: list[SentenceAudit] = []
        blocking_reasons: list[str] = []

        if not sentences:
            return AuditReport(
                passed=False,
                decision="blocked" if self.strict_blocking else "flagged",
                total_sentences=0,
                counts=counts,
                grounding_rate=0.0,
                sentences=[],
                blocking_reasons=["Report contains no verifiable sentences."],
            )

        for idx, sentence in enumerate(sentences, start=1):
            cited_ids = extract_citations(sentence)
            if not cited_ids:
                counts["uncited"] += 1
                reason = "Missing inline [S#] citation."
                results.append(
                    SentenceAudit(
                        index=idx,
                        sentence=sentence,
                        cited_ids=[],
                        status="uncited",
                        lexical_score=0.0,
                        semantic_score=0.0,
                        combined_score=0.0,
                        reason=reason,
                    )
                )
                blocking_reasons.append(f"Sentence {idx}: {reason}")
                continue

            unknown_ids: list[str] = []
            valid_sources = []
            for sid in cited_ids:
                rec = memory.get_source(sid)
                if rec is None or not rec.quotes:
                    unknown_ids.append(sid)
                else:
                    valid_sources.append(rec)

            if unknown_ids:
                counts["unknown_id"] += 1
                reason = f"Cites unknown or quote-less source ID(s): {', '.join(unknown_ids)}."
                results.append(
                    SentenceAudit(
                        index=idx,
                        sentence=sentence,
                        cited_ids=cited_ids,
                        status="unknown_id",
                        lexical_score=0.0,
                        semantic_score=0.0,
                        combined_score=0.0,
                        reason=reason,
                    )
                )
                blocking_reasons.append(f"Sentence {idx}: {reason}")
                continue

            # Evaluate against all quotes of all cited valid sources and keep best match
            best_lex = 0.0
            best_sem = 0.0
            best_comb = 0.0
            best_sid: str | None = None
            best_quote: str | None = None

            for src in valid_sources:
                for quote in src.quotes:
                    lex = lexical_overlap_score(sentence, quote)
                    sem = semantic_overlap_score(sentence, quote)
                    comb = round(0.55 * lex + 0.45 * sem, 4)
                    if comb > best_comb:
                        best_lex = lex
                        best_sem = sem
                        best_comb = comb
                        best_sid = src.source_id
                        best_quote = quote

            passes_overlap = (
                best_comb >= self.combined_threshold
                and (
                    best_lex >= self.lexical_threshold
                    or best_sem >= self.semantic_threshold
                )
            )

            if passes_overlap:
                counts["ok"] += 1
                results.append(
                    SentenceAudit(
                        index=idx,
                        sentence=sentence,
                        cited_ids=cited_ids,
                        status="ok",
                        lexical_score=best_lex,
                        semantic_score=best_sem,
                        combined_score=best_comb,
                        best_source_id=best_sid,
                        best_quote=best_quote,
                        reason=f"Grounded in {best_sid} (combined overlap {best_comb:.2f}).",
                    )
                )
            else:
                counts["unsupported"] += 1
                reason = (
                    f"Low overlap with cited source(s) {', '.join(cited_ids)}: "
                    f"lex={best_lex:.2f}, sem={best_sem:.2f}, combined={best_comb:.2f} "
                    f"< threshold {self.combined_threshold:.2f}."
                )
                results.append(
                    SentenceAudit(
                        index=idx,
                        sentence=sentence,
                        cited_ids=cited_ids,
                        status="unsupported",
                        lexical_score=best_lex,
                        semantic_score=best_sem,
                        combined_score=best_comb,
                        best_source_id=best_sid,
                        best_quote=best_quote,
                        reason=reason,
                    )
                )
                blocking_reasons.append(f"Sentence {idx}: {reason}")

        total = len(sentences)
        grounding_rate = round(counts["ok"] / total, 4) if total else 0.0
        has_failures = (counts["uncited"] + counts["unknown_id"] + counts["unsupported"]) > 0

        if not has_failures:
            passed = True
            decision = "approved"
        elif self.strict_blocking:
            passed = False
            decision = "blocked"
        else:
            passed = False
            decision = "flagged"

        return AuditReport(
            passed=passed,
            decision=decision,
            total_sentences=total,
            counts=counts,
            grounding_rate=grounding_rate,
            sentences=results,
            blocking_reasons=blocking_reasons,
        )
