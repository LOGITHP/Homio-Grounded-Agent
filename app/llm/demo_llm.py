"""Deterministic mock LLM client for offline/free-tier evaluation and fault-recovery demos."""

import json
import re
from typing import Literal

from app.llm.client import BaseLLMClient, LLMResponse
from app.memory.budget import BudgetManager


def _approx_tokens(text: str) -> int:
    return max(24, len(text.split()) * 2)


class DeterministicDemoLLMClient(BaseLLMClient):
    """Simulates Planner, Researcher, and Synthesizer outputs deterministically."""

    def __init__(
        self,
        budget: BudgetManager,
        scenario: Literal["clean", "fault_recovery", "ungrounded_block"] = "clean",
    ) -> None:
        self.budget = budget
        self.scenario = scenario
        self._planner_calls = 0
        self._synth_calls = 0

    async def generate(
        self,
        agent_id: str,
        role: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMResponse:
        prompt_tok = _approx_tokens(system_prompt + user_prompt)
        self.budget.check_token_budget(agent_id, role, estimated_tokens=prompt_tok + 180)

        if role == "planner":
            content = self._handle_planner(user_prompt)
        elif role == "researcher":
            content = self._handle_researcher(user_prompt)
        elif role == "synthesizer":
            content = self._handle_synthesizer(user_prompt)
        else:
            content = "{}"

        comp_tok = _approx_tokens(content)
        self.budget.record_tokens(agent_id, role, prompt_tok, comp_tok)
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
        )

    def _detect_topic(self, prompt: str) -> str:
        low = prompt.lower()
        if any(k in low for k in ("kubernetes", "hpa", "autoscal", "thrashing", "pod")):
            return "k8s_hpa"
        if any(k in low for k in ("rag", "grounding", "citation", "hallucin", "auditor")):
            return "rag_grounding"
        return "eu_ai_act"

    def _handle_planner(self, user_prompt: str) -> str:
        self._planner_calls += 1
        topic = self._detect_topic(user_prompt)

        # In fault_recovery scenario, emit malformed schema on first call to demonstrate retry gate
        if self.scenario == "fault_recovery" and self._planner_calls == 1:
            return json.dumps(
                {
                    "tasks": [
                        {"id": "T1", "question": "Too short"},  # missing 'why' & min_length violation
                    ]
                }
            )

        if topic == "k8s_hpa":
            tasks = [
                {
                    "id": "T1",
                    "question": "How does the Kubernetes HPA stabilization window prevent replica thrashing?",
                    "why": "Establish the default cooldown mechanism used during metric fluctuations.",
                },
                {
                    "id": "T2",
                    "question": "How does the HPA desiredReplicas algorithm and 10% tolerance band work?",
                    "why": "Clarify the scaling math and deadband threshold before tuning policies.",
                },
                {
                    "id": "T3",
                    "question": "What role do readiness probes and cpu-initialization-period play in HPA stability?",
                    "why": "Identify pod startup protections against cold-start CPU skew.",
                },
                {
                    "id": "T4",
                    "question": "How does Kubernetes HPA stabilization window prevent replica flapping?",
                    "why": "Intentionally overlapping check to exercise question deduplication.",
                },
            ]
        elif topic == "rag_grounding":
            tasks = [
                {
                    "id": "T1",
                    "question": "How does sentence-level attribution verification detect unsupported claims in RAG outputs?",
                    "why": "Define atomic sentence checking against retrieved evidence passages.",
                },
                {
                    "id": "T2",
                    "question": "Why do structured worker handoffs with verbatim quotes reduce citation drift?",
                    "why": "Explain how separating extraction from synthesis preserves provenance.",
                },
                {
                    "id": "T3",
                    "question": "How do reject-and-revise grounding gates handle uncited or invalid source IDs?",
                    "why": "Specify pre-delivery blocking and targeted revision behavior.",
                },
            ]
        else:
            tasks = [
                {
                    "id": "T1",
                    "question": "What transparency and documentation duties apply to GPAI providers under Article 53?",
                    "why": "Identify baseline technical documentation, copyright, and training summary obligations.",
                },
                {
                    "id": "T2",
                    "question": "How does the EU AI Act classify systemic risk GPAI models and what extra duties apply?",
                    "why": "Determine the 10^25 FLOPs threshold and heightened evaluation/incident rules.",
                },
                {
                    "id": "T3",
                    "question": "When do EU AI Act GPAI obligations take effect and what are the non-compliance fines?",
                    "why": "Establish enforcement dates and financial penalty ceilings.",
                },
                {
                    "id": "T4",
                    "question": "Which Article 53 transparency duties are exempted for open-source GPAI models?",
                    "why": "Clarify scope boundaries for free and open-source model releases.",
                },
            ]
        return json.dumps({"tasks": tasks})

    def _handle_researcher(self, user_prompt: str) -> str:
        # Extract evidence items injected into the researcher prompt
        pattern = re.compile(
            r"\[HIT \d+\]\s*URL:\s*(?P<url>\S+)\s*\nTitle:\s*(?P<title>.*?)\nQuote:\s*(?P<quote>.*?)(?=\n\[HIT|\nReturn JSON)",
            re.DOTALL,
        )
        notes = []
        for match in pattern.finditer(user_prompt):
            url = match.group("url").strip()
            quote = " ".join(match.group("quote").strip().split())
            # Build a crisp factual claim directly grounded in the quote
            first_clause = quote.split(",")[0].strip()
            if len(first_clause) < 25:
                first_clause = quote[:180].strip()
            claim = first_clause.rstrip(".") + "."
            notes.append({"claim": claim, "quote": quote, "url": url})

        if not notes:
            notes.append(
                {
                    "claim": "No external evidence passages were retrieved for this query.",
                    "quote": "No external evidence passages were retrieved for this query.",
                    "url": "https://example.org/empty",
                }
            )
        return json.dumps({"notes": notes[:2]})

    def _handle_synthesizer(self, user_prompt: str) -> str:
        self._synth_calls += 1

        # Parse available [S#] notes from prompt
        note_pattern = re.compile(
            r"-\s*\[(S\d+)\]\s*Claim:\s*(.*?)\s*\|\s*Quote:\s*(.*?)(?=\n-\s*\[S|\n\n|\Z)",
            re.DOTALL,
        )
        entries: list[tuple[str, str, str]] = []
        seen_sids: set[str] = set()
        for m in note_pattern.finditer(user_prompt):
            sid = m.group(1)
            claim = " ".join(m.group(2).split())
            quote = " ".join(m.group(3).split())
            if sid not in seen_sids:
                seen_sids.add(sid)
                entries.append((sid, claim, quote))

        if self.scenario == "ungrounded_block":
            first_sid = entries[0][0] if entries else "S1"
            first_quote = entries[0][2] if entries else "Article 53 requires providers of general-purpose AI models to draw up and keep up-to-date technical documentation."
            return (
                "## Grounded Research Brief (Audit Stress Test)\n\n"
                f"{first_quote} [{first_sid}]. "
                "Every enterprise deploying open-weight models must also deposit a mandatory 50 million EUR escrow bond in Brussels within 48 hours. "
                "National regulators run automated source-code seizures every Friday morning [S99]. "
                f"Independent third-party quantum cryptography audits are required for all web chatbots [{first_sid}]."
            )

        # In fault_recovery scenario, initial draft includes an uncited sentence that revision repairs
        is_revision = "AUDITOR FEEDBACK" in user_prompt
        paragraphs: list[str] = ["## Grounded Synthesis Report\n"]
        bullets: list[str] = []
        for sid, _claim, quote in entries[:4]:
            # Condense quote slightly while preserving strong lexical & semantic overlap
            sentence = quote.rstrip(".")
            if len(sentence) > 220:
                cut = sentence[:220].rsplit(" ", 1)[0]
                sentence = cut
            bullets.append(f"{sentence} [{sid}].")

        if self.scenario == "fault_recovery" and not is_revision and self._synth_calls == 1:
            bullets.append(
                "Regulators universally mandate weekly manual compliance sign-offs across all member states."
            )

        paragraphs.extend(bullets)
        return "\n\n".join(paragraphs)
