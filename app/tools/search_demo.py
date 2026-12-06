"""Deterministic fixture-backed search corpus for reliable demo evaluation."""

from app.schemas import SearchHit
from app.utils.text_similarity import lexical_overlap_score
from app.utils.url_norm import canonicalize_url

DEMO_CORPUS: list[dict[str, str]] = [
    # Topic 1: EU AI Act & GPAI
    {
        "topic": "eu_ai_act",
        "title": "EU AI Act Article 53: Obligations for Providers of General-Purpose AI Models",
        "url": "https://www.artificialintelligenceact.eu/article/53/?utm_source=newsletter&fbclid=123",
        "snippet": "Providers of general-purpose AI models must maintain up-to-date technical documentation, supply downstream integrators with capability summaries, and publish a sufficiently detailed training content summary.",
        "quote": "Article 53 requires providers of general-purpose AI models to draw up and keep up-to-date technical documentation of the model, provide information and documentation to downstream providers, put in place a policy to comply with Union copyright law, and draw up and make publicly available a sufficiently detailed summary about the content used for training.",
    },
    {
        "topic": "eu_ai_act",
        "title": "European Parliament Briefing: Systemic Risk Thresholds for GPAI Models",
        "url": "http://europarl.europa.eu/RegData/etudes/BRIE/2024/gpai-systemic-risk/",
        "snippet": "Models trained with cumulative compute exceeding 10^25 FLOPs are presumed to carry systemic risk, triggering adversarial testing, risk mitigation, and incident reporting.",
        "quote": "A general-purpose AI model is classified as having systemic risk when the cumulative amount of computation used for its training measured in floating point operations is greater than 10^25 FLOPs, obligating providers to perform model evaluations, assess and mitigate systemic risks, and report serious incidents to the AI Office.",
    },
    {
        "topic": "eu_ai_act",
        "title": "EU AI Office Enforcement Timeline and Penalties Overview",
        "url": "https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai?ref=homepage",
        "snippet": "GPAI governance rules apply 12 months after entry into force (August 2025), with administrative fines reaching up to 3% of global annual turnover or 15 million EUR for GPAI non-compliance.",
        "quote": "Obligations for general-purpose AI models take effect 12 months after entry into force on 2 August 2025, and providers of GPAI models that fail to comply face administrative fines of up to 15 million EUR or 3% of total worldwide annual turnover, whichever is higher.",
    },
    {
        "topic": "eu_ai_act",
        "title": "Open-Source Exceptions Under EU AI Act Article 53(2)",
        "url": "https://artificialintelligenceact.eu/article/53?utm_medium=social",
        "snippet": "Free and open-source GPAI models without systemic risk receive exemptions from technical documentation and downstream info duties, but still must respect copyright and publish training summaries.",
        "quote": "Models released under a free and open-source licence whose parameters, weights, architecture, and usage information are publicly available are exempt from technical documentation and downstream provider disclosure duties unless they present systemic risk, though copyright policy and training data summary obligations still apply.",
    },
    # Topic 2: Kubernetes HPA & Thrashing
    {
        "topic": "k8s_hpa",
        "title": "Kubernetes Documentation: HorizontalPodAutoscaler Stabilization Window",
        "url": "https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/?utm_campaign=docs",
        "snippet": "The HPA controller uses a default 300-second scale-down stabilization window to prevent replica flapping when load fluctuates rapidly.",
        "quote": "To avoid thrashing when metric values fluctuate, the HorizontalPodAutoscaler defaults to a 300-second stabilizationWindowSeconds for scaleDown, selecting the highest recommended replica count within that window before reducing pods.",
    },
    {
        "topic": "k8s_hpa",
        "title": "Kubernetes Autoscaling Algorithm and Tolerance Band",
        "url": "http://www.kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/#algorithm-details",
        "snippet": "HPA computes desiredReplicas = ceil(currentReplicas * (currentMetric / desiredMetric)) and skips scaling if the ratio is within a default 10% tolerance band around 1.0.",
        "quote": "The HPA controller calculates desired replicas as ceil(currentReplicas * (currentMetricValue / desiredMetricValue)) and ignores changes when the usage ratio stays within the default 0.1 tolerance band (0.9 to 1.1) around the target utilization.",
    },
    {
        "topic": "k8s_hpa",
        "title": "Production Tuning for HPA Scaling Policies and Readiness Probes",
        "url": "https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/?ref=arch",
        "snippet": "Combining behavior.scaleUp/scaleDown rate limits with cpu-initialization-period and readiness probes ensures warming pods do not distort utilization averages.",
        "quote": "Configuring explicit behavior.scaleDown policies alongside accurate readiness probes and the horizontal-pod-autoscaler-cpu-initialization-period flag prevents newly started pods with cold caches or startup CPU spikes from skewing scaling decisions.",
    },
    # Topic 3: RAG Citation Grounding
    {
        "topic": "rag_grounding",
        "title": "Attributable Question Answering and Sentence-Level Verification",
        "url": "https://arxiv.org/abs/2305.14627?utm_source=arxiv_digest",
        "snippet": "Post-hoc attribution auditors decompose generated prose into atomic claims and verify each claim against retrieved evidence passages via entailment and lexical overlap.",
        "quote": "Sentence-level attribution verification decomposes long-form generated answers into individual statements and evaluates whether each statement cites a valid retrieved passage that entails or lexically supports the stated claim.",
    },
    {
        "topic": "rag_grounding",
        "title": "Structured Evidence Handoffs in Multi-Agent Research Pipelines",
        "url": "http://www.arxiv.org/abs/2305.14627#section-3",
        "snippet": "Requiring worker agents to return verbatim quotes paired with canonical URLs reduces synthesis drift and enables deterministic citation checks.",
        "quote": "Separating evidence extraction from synthesis by enforcing structured worker handoffs containing a concise claim, verbatim source quote, and canonical URL prevents downstream synthesis agents from fabricating unsupported citations.",
    },
    {
        "topic": "rag_grounding",
        "title": "Mitigating Citation Hallucinations with Reject-and-Revise Gates",
        "url": "https://aclanthology.org/2023.emnlp-main.100/?gclid=test",
        "snippet": "Grounding gates flag or block sentences with missing citations, invalid source IDs, or low source overlap before user delivery.",
        "quote": "Automated grounding gates classify each output sentence as supported, uncited, invalid-ID, or unsupported, blocking unverified claims or feeding diagnostic overlap scores back into a targeted revision pass.",
    },
]


def _make_hit(item: dict[str, str]) -> SearchHit:
    return SearchHit(
        title=item["title"],
        url=item["url"],
        canonical_url=canonicalize_url(item["url"]),
        snippet=item["snippet"],
        quote=item["quote"],
    )


def search_demo_corpus(query: str, max_results: int = 4) -> list[SearchHit]:
    """Deterministically rank and return fixture corpus hits for a query."""
    scored: list[tuple[float, int, dict[str, str]]] = []
    q_lower = query.lower()
    for idx, item in enumerate(DEMO_CORPUS):
        combined_doc = f"{item['title']} {item['snippet']} {item['quote']}"
        score = lexical_overlap_score(query, combined_doc)
        if any(kw in q_lower for kw in ("eu ai", "gpai", "article 53", "systemic risk", "open-source", "open source")) and item["topic"] == "eu_ai_act":
            score += 0.35
        if any(kw in q_lower for kw in ("kubernetes", "hpa", "autoscal", "thrashing", "stabilization", "pod")) and item["topic"] == "k8s_hpa":
            score += 0.35
        if any(kw in q_lower for kw in ("rag", "grounding", "citation", "hallucin", "auditor", "attribution")) and item["topic"] == "rag_grounding":
            score += 0.35
        scored.append((score, -idx, item))

    scored.sort(reverse=True)
    top = [entry[2] for entry in scored[:max_results] if entry[0] > 0.05]
    if not top:
        # Deterministic fallback so arbitrary custom queries in demo mode still work cleanly
        top = DEMO_CORPUS[:max_results]
    return [_make_hit(item) for item in top]
