"""Pre-configured deterministic sample topics for instant demo evaluation."""

DEMO_TOPICS: list[dict[str, str]] = [
    {
        "id": "eu_ai_act",
        "label": "EU AI Act GPAI Rules",
        "question": "How does the EU AI Act regulate general-purpose AI models, systemic risk, and open-source exemptions?",
        "category": "Policy",
    },
    {
        "id": "k8s_hpa",
        "label": "Kubernetes HPA Stability",
        "question": "How does Kubernetes HorizontalPodAutoscaler prevent replica thrashing and handle cold-start pod spikes?",
        "category": "Infrastructure",
    },
    {
        "id": "rag_grounding",
        "label": "RAG Citation Grounding",
        "question": "How do multi-agent RAG systems enforce sentence-level citation grounding and prevent hallucinations?",
        "category": "AI Engineering",
    },
]
