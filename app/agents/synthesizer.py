"""Synthesizer Agent that generates reports with inline [S#] citations."""

from app.llm.client import BaseLLMClient
from app.schemas import AuditReport, SourceRecord, ValidatedEvidenceNote

SYNTHESIZER_SYSTEM_PROMPT = (
    "You are a precision synthesis writer. Write a concise, clear technical/policy report "
    "answering the user's question using ONLY the verified evidence notes provided. "
    "Every factual sentence MUST end with one or more inline source citations like [S1] or [S1][S2]. "
    "Do NOT invent source IDs or introduce facts not supported by the quotes."
)


class SynthesizerAgent:
    """Produces cited markdown briefs from SharedMemory evidence notes."""

    def __init__(self, llm: BaseLLMClient) -> None:
        self.llm = llm

    def _format_evidence(
        self, notes: list[ValidatedEvidenceNote], sources: list[SourceRecord]
    ) -> str:
        lines: list[str] = ["Verified Evidence Notes:"]
        for note in notes:
            lines.append(
                f"- [{note.source_id}] Claim: {note.claim} | Quote: {note.quote}"
            )
        lines.append("\nValid Source IDs:")
        for src in sources:
            lines.append(f"- [{src.source_id}] {src.title} ({src.canonical_url})")
        return "\n".join(lines)

    async def synthesize(
        self,
        question: str,
        notes: list[ValidatedEvidenceNote],
        sources: list[SourceRecord],
        agent_id: str = "synthesizer",
    ) -> str:
        """Generate an initial cited report."""
        evidence_block = self._format_evidence(notes, sources)
        user_prompt = (
            f"Question: {question}\n\n"
            f"{evidence_block}\n\n"
            "Write a concise multi-paragraph markdown report where every factual sentence "
            "cites its supporting source ID like [S1]."
        )
        response = await self.llm.generate(
            agent_id=agent_id,
            role="synthesizer",
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
        )
        return response.content.strip()

    async def revise_with_feedback(
        self,
        question: str,
        draft_report: str,
        audit: AuditReport,
        notes: list[ValidatedEvidenceNote],
        sources: list[SourceRecord],
        agent_id: str = "synthesizer",
    ) -> str:
        """Revise a draft report using targeted sentence-level diagnostics from the Auditor."""
        issues = [
            f"- Sentence {s.index} ({s.status}): \"{s.sentence}\" -> {s.reason}"
            for s in audit.sentences
            if s.status != "ok"
        ]
        evidence_block = self._format_evidence(notes, sources)
        user_prompt = (
            f"Question: {question}\n\n"
            f"Previous Draft:\n{draft_report}\n\n"
            "AUDITOR FEEDBACK (remove or rewrite every flagged sentence so it is strictly supported "
            "by a valid [S#] quote):\n"
            + "\n".join(issues)
            + f"\n\n{evidence_block}"
        )
        response = await self.llm.generate(
            agent_id=agent_id,
            role="synthesizer",
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
        )
        return response.content.strip()
