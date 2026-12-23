"""Data models for think-trim."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CATEGORIES = ("useful", "hedge", "loop", "tail")


@dataclass
class TraceRecord:
    """Normalized representation of a single LLM reasoning trace."""

    trace_id: str
    thinking: str
    content: str = ""
    model: str = "unknown"
    done_reason: str | None = None
    eval_count: int | None = None
    passed: bool | None = None
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StepAnalysis:
    """Classification of a single logical reasoning step."""

    index: int
    text: str
    category: str
    tokens: int
    reason: str
    similarity: float = 0.0
    similar_to: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TraceReport:
    """Waste analysis summary for a single trace."""

    trace_id: str
    model: str
    source: str
    passed: bool | None
    done_reason: str | None
    truncated: bool
    total_thinking_tokens: int
    estimated_answer_tokens: int
    token_source: str
    useful_tokens: int
    hedge_tokens: int
    loop_tokens: int
    tail_tokens: int
    waste_tokens: int
    waste_pct: float
    tokens_to_convergence: int
    convergence_step: int | None
    content_preview: str
    steps: list[StepAnalysis] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "model": self.model,
            "source": self.source,
            "passed": self.passed,
            "done_reason": self.done_reason,
            "truncated": self.truncated,
            "total_thinking_tokens": self.total_thinking_tokens,
            "estimated_answer_tokens": self.estimated_answer_tokens,
            "token_source": self.token_source,
            "useful_tokens": self.useful_tokens,
            "hedge_tokens": self.hedge_tokens,
            "loop_tokens": self.loop_tokens,
            "tail_tokens": self.tail_tokens,
            "waste_tokens": self.waste_tokens,
            "waste_pct": self.waste_pct,
            "tokens_to_convergence": self.tokens_to_convergence,
            "convergence_step": self.convergence_step,
            "content_preview": self.content_preview,
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass
class CutoffRecommendation:
    """Recommended num_predict cutoffs derived from trace convergence points."""

    p50: int
    p75: int
    p90: int
    safety_buffer: int
    current_avg_total_tokens: float
    current_max_total_tokens: int
    savings_pct_p50: float
    savings_pct_p75: float
    savings_pct_p90: float
    sample_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AggregateReport:
    """Aggregate waste report across a batch of traces."""

    trace_count: int
    truncated_count: int
    passed_count: int | None
    models: list[str]
    total_thinking_tokens: int
    total_answer_tokens: int
    useful_tokens: int
    hedge_tokens: int
    loop_tokens: int
    tail_tokens: int
    waste_tokens: int
    waste_pct: float
    avg_waste_pct: float
    avg_thinking_tokens: float
    avg_tokens_to_convergence: float
    recommendation: CutoffRecommendation
    traces: list[TraceReport] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_count": self.trace_count,
            "truncated_count": self.truncated_count,
            "passed_count": self.passed_count,
            "models": list(self.models),
            "total_thinking_tokens": self.total_thinking_tokens,
            "total_answer_tokens": self.total_answer_tokens,
            "useful_tokens": self.useful_tokens,
            "hedge_tokens": self.hedge_tokens,
            "loop_tokens": self.loop_tokens,
            "tail_tokens": self.tail_tokens,
            "waste_tokens": self.waste_tokens,
            "waste_pct": self.waste_pct,
            "avg_waste_pct": self.avg_waste_pct,
            "avg_thinking_tokens": self.avg_thinking_tokens,
            "avg_tokens_to_convergence": self.avg_tokens_to_convergence,
            "recommendation": self.recommendation.to_dict(),
            "traces": [trace.to_dict() for trace in self.traces],
        }
