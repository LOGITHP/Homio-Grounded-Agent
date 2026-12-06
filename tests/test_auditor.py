"""Unit tests for sentence-level Grounding Auditor citation & overlap verification."""

from app.agents.auditor import GroundingAuditor
from app.memory.shared_memory import SharedMemory


def _seed_memory() -> SharedMemory:
    mem = SharedMemory()
    mem.add_quote(
        "https://artificialintelligenceact.eu/article/53",
        (
            "Article 53 requires providers of general-purpose AI models to draw up technical "
            "documentation, publish a training content summary, and comply with Union copyright law."
        ),
        title="EU AI Act Article 53",
    )
    return mem


def test_auditor_classifies_all_four_grounding_statuses() -> None:
    memory = _seed_memory()
    auditor = GroundingAuditor(
        lexical_threshold=0.22,
        semantic_threshold=0.28,
        combined_threshold=0.25,
        strict_blocking=True,
    )
    report = (
        "Article 53 requires GPAI model providers to maintain technical documentation and publish a training content summary [S1]. "
        "Companies must also pay a mandatory annual compliance fee in Brussels. "
        "Regulators conduct surprise server inspections every Friday [S99]. "
        "Quantum encryption keys are required for all residential smart thermostats [S1]."
    )
    result = auditor.audit(report, memory)
    assert result.passed is False
    assert result.decision == "blocked"
    assert result.total_sentences == 4
    assert result.counts == {
        "ok": 1,
        "uncited": 1,
        "unknown_id": 1,
        "unsupported": 1,
    }
    statuses = [s.status for s in result.sentences]
    assert statuses == ["ok", "uncited", "unknown_id", "unsupported"]


def test_auditor_approves_fully_grounded_report() -> None:
    memory = _seed_memory()
    auditor = GroundingAuditor(strict_blocking=True)
    report = (
        "Under Article 53, providers of general-purpose AI models must draw up technical documentation "
        "and publish a training content summary while complying with Union copyright law [S1]."
    )
    result = auditor.audit(report, memory)
    assert result.passed is True
    assert result.decision == "approved"
    assert result.grounding_rate == 1.0
    assert result.counts["ok"] == 1


def test_auditor_flags_instead_of_blocking_when_strict_is_false() -> None:
    memory = _seed_memory()
    auditor = GroundingAuditor(strict_blocking=False)
    result = auditor.audit("An uncited policy claim without any source.", memory)
    assert result.passed is False
    assert result.decision == "flagged"
