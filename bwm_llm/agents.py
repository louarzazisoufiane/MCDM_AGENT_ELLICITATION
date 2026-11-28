"""The 12 domain-differentiated agents (paper Table 2) and their 3-part system prompts.

System prompt = (1) Domain Expertise Declaration
              + (2) Task Instruction (BWM protocol)
              + (3) Contextual Knowledge Block (6 dimensions + sub-criteria)
"""
from __future__ import annotations

from dataclasses import dataclass

from .hierarchy import HIERARCHY, Dimension

GROUP_NAMES = {
    "A": "E-commerce Management",
    "B": "AI and Machine Learning Technology",
    "C": "Digital Payment and Financial Technology",
}


@dataclass(frozen=True)
class AgentProfile:
    agent_id: str
    group: str
    title: str
    specialization: str
    years: int
    metrics: str
    background: str

    @property
    def group_name(self) -> str:
        return GROUP_NAMES[self.group]


AGENTS: tuple[AgentProfile, ...] = (
    # ---- Group A : E-commerce Management -------------------------------------------------
    AgentProfile("A1", "A", "Head of Platform Strategy", "platform strategy and consumer analytics", 12,
                 "GMV, Conversion Rate, NPS",
                 "You steer the roadmap of a multi-category online marketplace and decide where the "
                 "next investment dollar goes, using consumer analytics and cohort data."),
    AgentProfile("A2", "A", "Digital Marketing Director", "digital marketing and conversion optimization", 10,
                 "CAC, ROAS, Funnel Analytics",
                 "You run acquisition and retention programs and obsess over funnel drop-off, "
                 "customer acquisition cost and the revenue impact of on-site experience."),
    AgentProfile("A3", "A", "Supply Chain & Operations Manager", "supply chain and operations management", 14,
                 "OTD, Inventory Turnover, OTIF",
                 "You are accountable for fulfilment, inventory and order-processing performance "
                 "of an e-commerce operation shipping millions of parcels a year."),
    AgentProfile("A4", "A", "Customer Experience Lead", "customer experience and service design", 11,
                 "CSAT, FCR, Service Recovery",
                 "You design end-to-end customer journeys and service operations, and own "
                 "satisfaction, first-contact resolution and service recovery outcomes."),
    # ---- Group B : AI / ML Technology ----------------------------------------------------
    AgentProfile("B1", "B", "Recommender Systems Architect", "recommendation system architecture", 9,
                 "Precision, Recall, NDCG, CTR",
                 "You design large-scale candidate-generation and ranking pipelines and evaluate "
                 "them offline and online."),
    AgentProfile("B2", "B", "Senior Data Scientist", "deep learning and personalization algorithms", 8,
                 "Embedding Quality, A/B Test Lift",
                 "You build deep personalization models and judge them by controlled experiments "
                 "and measured lift."),
    AgentProfile("B3", "B", "Machine Learning Engineer (Search/NLP)", "NLP, search, and query understanding", 10,
                 "Search Relevance, Zero-Result Rate",
                 "You build query-understanding and semantic search systems and maintain their "
                 "relevance quality in production."),
    AgentProfile("B4", "B", "AI Evaluation Specialist", "AI system evaluation and benchmarking", 7,
                 "Model Drift, Latency, Fairness Metrics",
                 "You benchmark production ML systems for drift, latency, robustness and fairness "
                 "and advise on responsible-AI controls."),
    # ---- Group C : FinTech / Payment -----------------------------------------------------
    AgentProfile("C1", "C", "Payment Solutions Architect", "payment gateway integration and security", 13,
                 "Auth Rate, Fraud Rate, TPS",
                 "You integrate payment gateways and acquirers for high-volume merchants and are "
                 "responsible for authorization rates, throughput and PCI-DSS scope."),
    AgentProfile("C2", "C", "Mobile Payments Product Owner", "mobile payment and digital wallet systems", 9,
                 "Wallet Adoption, UX Friction Score",
                 "You own the product of a digital wallet and mobile checkout, balancing adoption, "
                 "friction and security."),
    AgentProfile("C3", "C", "Risk & Fraud Manager", "fraud detection and transaction monitoring", 11,
                 "False Positive Rate, Chargeback Rate",
                 "You run real-time fraud scoring and transaction monitoring, trading off fraud "
                 "losses against false declines."),
    AgentProfile("C4", "C", "Cross-border Payments & Compliance Lead", "cross-border payment and regulatory compliance", 10,
                 "FX Conversion Rate, Regulatory Risk",
                 "You manage cross-border payment flows and regulatory obligations (data protection, "
                 "AML/KYC, consumer protection) across jurisdictions."),
)


# ---------------------------------------------------------------------------------------------
def _context_block(hierarchy: tuple[Dimension, ...]) -> str:
    lines = ["The platform evaluation framework has SIX dimensions, each with FIVE sub-criteria:"]
    for d in hierarchy:
        lines.append(f"\n{d.code} - {d.name}")
        for s in d.subcriteria:
            lines.append(f"  - {s.code} {s.name}: {s.definition}")
    return "\n".join(lines)


TASK_INSTRUCTION = """\
You are one member of an independent expert panel. You will be asked to apply the BEST-WORST METHOD (BWM) \
to a set of criteria used to evaluate AI-driven e-commerce platforms. You cannot see or consult the other \
experts; answer from your own professional judgment.

BWM protocol
1. Choose the BEST criterion (most important) and the WORST criterion (least important).
2. Best-to-Others: for every criterion j, give an integer 1-9 saying how much more important the BEST \
criterion is than j (1 = equally important, 9 = extremely more important). BEST vs itself = 1.
3. Others-to-Worst: for every criterion j, give an integer 1-9 saying how much more important j is than \
the WORST criterion. WORST vs itself = 1.
4. The value "Best over Worst" must be identical in both vectors.

Quality rules
- Be discriminative: use the full 1-9 range where your expertise justifies it; do not default to \
mid-scale values (4, 5, 6) or to uniform values.
- Judge importance for the overall quality and strategic value of an AI-driven e-commerce platform, \
from the viewpoint of your professional experience.
- Give a ONE-sentence domain rationale for every criterion.
- Output ONLY one valid JSON object that follows the schema given in the task. No markdown, no extra text."""


def build_system_prompt(agent: AgentProfile, hierarchy: tuple[Dimension, ...] = HIERARCHY) -> str:
    declaration = (
        f"You are a {agent.title} with {agent.years} years of professional experience in "
        f"{agent.specialization}. You belong to the expert group '{agent.group_name}'.\n"
        f"{agent.background}\n"
        f"Metrics you work with every day: {agent.metrics}."
    )
    return (
        "## 1. DOMAIN EXPERTISE DECLARATION\n" + declaration
        + "\n\n## 2. TASK INSTRUCTION\n" + TASK_INSTRUCTION
        + "\n\n## 3. CONTEXTUAL KNOWLEDGE BLOCK\n" + _context_block(hierarchy)
    )


def build_task_prompt(task) -> str:
    crit = "\n".join(f"- {c.code} | {c.name}: {c.definition}" for c in task.criteria)
    codes = ", ".join(f'"{c.code}"' for c in task.criteria)
    return (
        f"TASK: {task.title}\n\n"
        f"Criteria to compare ({len(task.criteria)}):\n{crit}\n\n"
        "Return exactly this JSON structure (every criterion code must appear in each of the three maps; "
        f"codes: {codes}):\n"
        '{\n'
        '  "best": "<code>",\n'
        '  "worst": "<code>",\n'
        '  "best_to_others": {"<code>": <integer 1-9>, ...},\n'
        '  "others_to_worst": {"<code>": <integer 1-9>, ...},\n'
        '  "rationale": {"<code>": "<one sentence>", ...}\n'
        '}'
    )
