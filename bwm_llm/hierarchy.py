"""Evaluation hierarchy of the paper (Table 1 + Appendix A): 6 dimensions x 5 sub-criteria."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Criterion:
    code: str
    name: str
    definition: str


@dataclass(frozen=True)
class Dimension:
    code: str
    name: str
    subcriteria: tuple[Criterion, ...]


def _dim(code: str, name: str, subs: list[tuple[str, str]]) -> Dimension:
    return Dimension(
        code, name,
        tuple(Criterion(f"{code}-{i}", n, d) for i, (n, d) in enumerate(subs, start=1)),
    )


HIERARCHY: tuple[Dimension, ...] = (
    _dim("C1", "AI Recommendation Effectiveness", [
        ("Recommendation Accuracy", "Precision / Recall / RMSE metrics"),
        ("Personalization Depth", "User preference modeling depth"),
        ("Real-Time Responsiveness", "Latency and feed update speed"),
        ("Conversion Contribution", "Recommendation-driven GMV share"),
        ("Content Diversity", "Coverage and novelty of recommendations"),
    ]),
    _dim("C2", "Multiple Payment Mechanisms", [
        ("Payment Diversity", "Number of supported payment methods"),
        ("Payment Convenience", "Steps-to-checkout and one-click support"),
        ("Payment Security", "Encryption, PCI-DSS compliance, fraud rate"),
        ("Financial System Stability", "Uptime and transaction success rate"),
        ("Cross-Platform Payment Support", "Third-party wallet integration"),
    ]),
    _dim("C3", "Platform Usability", [
        ("Interface Ease of Use", "TAM perceived ease of use"),
        ("Navigation Clarity", "Information architecture quality"),
        ("Shopping Flow Smoothness", "Cart-to-checkout friction score"),
        ("Mobile Device Compatibility", "Mobile-first responsiveness"),
        ("Product Search Efficiency", "Zero-result rate and relevance"),
    ]),
    _dim("C4", "Transaction Security and Trust", [
        ("Personal Data Protection", "GDPR/PIPL compliance, data governance"),
        ("Transaction Transparency", "Audit trail and disclosure quality"),
        ("Merchant Information Credibility", "Seller verification and badge system"),
        ("Dispute Resolution Assurance", "Claim resolution SLA and success rate"),
        ("Platform Reputation Mechanism", "Review system and trust signals"),
    ]),
    _dim("C5", "Operational Management Efficiency", [
        ("Order Processing Efficiency", "Order-to-ship cycle time"),
        ("Inventory Management Support", "Stock accuracy and replenishment"),
        ("Data Analytics Support", "BI dashboard and reporting capability"),
        ("System Stability", "Uptime SLA and error recovery"),
        ("Overall Operational Efficiency", "Composite operations score"),
    ]),
    _dim("C6", "Customer Service Support", [
        ("Response Speed", "First response time (FRT)"),
        ("Problem Resolution Capability", "First-contact resolution and resolution quality"),
        ("After-Sales Service Completeness", "Return/exchange policy scope"),
        ("Multi-Channel Support", "Channel coverage (chat / voice / email)"),
        ("Customer Satisfaction Management", "CSAT and NPS tracking system"),
    ]),
)

L1_TASK = "L1"


@dataclass(frozen=True)
class Task:
    """One BWM comparison task = one set of criteria to be compared."""
    task_id: str            # "L1" or a dimension code "C1".."C6"
    title: str
    criteria: tuple[Criterion, ...]

    @property
    def codes(self) -> list[str]:
        return [c.code for c in self.criteria]


def build_tasks(hierarchy: tuple[Dimension, ...] = HIERARCHY) -> dict[str, Task]:
    """7 tasks per agent and per round: Level 1 + one Level 2 group per dimension."""
    tasks = {
        L1_TASK: Task(
            L1_TASK,
            "Level 1 - the six evaluation dimensions of an AI-driven e-commerce platform",
            tuple(Criterion(d.code, d.name, f"Dimension covering: "
                            + ", ".join(s.name for s in d.subcriteria)) for d in hierarchy),
        )
    }
    for d in hierarchy:
        tasks[d.code] = Task(d.code, f"Level 2 - sub-criteria of {d.code} '{d.name}'", d.subcriteria)
    return tasks
