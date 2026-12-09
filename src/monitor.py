"""SHA-256 corpus diffing, stale-citation auditing, PSI/JSD score drift, and regression alerts."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ChunkSnapshot:
    """Immutable snapshot of an indexed RAG chunk."""

    chunk_id: str
    doc_id: str
    text: str
    sha256: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.chunk_id:
            raise ValueError("chunk_id must be non-empty")
        if not self.sha256:
            object.__setattr__(self, "sha256", compute_sha256(self.text))


@dataclass(frozen=True)
class CitationRef:
    """Reference to a previously cited chunk."""

    query_id: str
    chunk_id: str
    expected_sha256: Optional[str] = None


@dataclass(frozen=True)
class CorpusDiff:
    """Diff between baseline and current chunk snapshots."""

    added: List[str]
    modified: List[str]
    removed: List[str]
    unchanged: List[str]
    baseline_count: int
    current_count: int
    churn_rate: float


@dataclass(frozen=True)
class StaleCitationReport:
    """Audit of previous citations against current corpus snapshot."""

    stale_removed: List[CitationRef]
    stale_mutated: List[CitationRef]
    valid_count: int
    total_citations: int
    stale_rate: float


@dataclass(frozen=True)
class RetrievalTelemetry:
    """Retrieval run snapshot containing chunks, similarity scores, latencies, and hit outcomes."""

    chunks: Sequence[ChunkSnapshot]
    scores: Sequence[float]
    latencies_ms: Sequence[float]
    hits: Sequence[bool]
    citations: Sequence[CitationRef] = ()


@dataclass(frozen=True)
class DriftThresholds:
    """Thresholds controlling WARN and CRITICAL drift alerts."""

    psi_warn: float = 0.10
    psi_critical: float = 0.25
    jsd_warn: float = 0.05
    jsd_critical: float = 0.15
    max_stale_citation_rate: float = 0.05
    max_churn_rate: float = 0.25
    max_p95_latency_ratio: float = 1.50
    max_hit_rate_drop: float = 0.08
    bins: int = 10
    score_range: Tuple[float, float] = (0.0, 1.0)


@dataclass(frozen=True)
class DriftAlert:
    """Structured alert emitted when a metric breaches threshold."""

    code: str
    severity: str  # "WARN" | "CRITICAL"
    message: str
    value: float
    threshold: float


@dataclass(frozen=True)
class DriftReport:
    """Full corpus, citation, score-distribution, and regression drift report."""

    status: str  # "HEALTHY" | "WARN" | "CRITICAL"
    corpus_diff: CorpusDiff
    stale_citations: StaleCitationReport
    psi: float
    jsd: float
    baseline_p95_ms: float
    current_p95_ms: float
    baseline_hit_rate: float
    current_hit_rate: float
    alerts: List[DriftAlert]


def _index_chunks(chunks: Sequence[ChunkSnapshot]) -> Dict[str, ChunkSnapshot]:
    by_id: Dict[str, ChunkSnapshot] = {}
    for ch in chunks:
        if ch.chunk_id in by_id:
            raise ValueError(f"Duplicate chunk_id in snapshot: {ch.chunk_id!r}")
        by_id[ch.chunk_id] = ch
    return by_id


def diff_corpus(baseline_chunks: Sequence[ChunkSnapshot], current_chunks: Sequence[ChunkSnapshot]) -> CorpusDiff:
    """Compute SHA-256 diff across baseline and current chunk snapshots."""
    base_map = _index_chunks(baseline_chunks)
    curr_map = _index_chunks(current_chunks)

    base_ids: Set[str] = set(base_map.keys())
    curr_ids: Set[str] = set(curr_map.keys())

    added = sorted(curr_ids - base_ids)
    removed = sorted(base_ids - curr_ids)
    common = sorted(base_ids & curr_ids)

    modified: List[str] = []
    unchanged: List[str] = []
    for cid in common:
        if base_map[cid].sha256 != curr_map[cid].sha256:
            modified.append(cid)
        else:
            unchanged.append(cid)

    denom = max(1, len(base_map))
    churn = (len(added) + len(modified) + len(removed)) / denom
    return CorpusDiff(
        added=added,
        modified=modified,
        removed=removed,
        unchanged=unchanged,
        baseline_count=len(base_map),
        current_count=len(curr_map),
        churn_rate=round(churn, 4),
    )


def detect_stale_citations(
    previous_citations: Sequence[CitationRef],
    current_chunks: Sequence[ChunkSnapshot],
    baseline_chunks: Optional[Sequence[ChunkSnapshot]] = None,
) -> StaleCitationReport:
    """Flag previous citations whose chunk was deleted or mutated in current_chunks."""
    curr_map = _index_chunks(current_chunks)
    base_map = _index_chunks(baseline_chunks) if baseline_chunks is not None else {}

    stale_removed: List[CitationRef] = []
    stale_mutated: List[CitationRef] = []
    valid_count = 0

    for ref in previous_citations:
        curr = curr_map.get(ref.chunk_id)
        if curr is None:
            stale_removed.append(ref)
            continue

        expected_hash = ref.expected_sha256
        if expected_hash is None and ref.chunk_id in base_map:
            expected_hash = base_map[ref.chunk_id].sha256

        if expected_hash is not None and curr.sha256 != expected_hash:
            stale_mutated.append(ref)
        else:
            valid_count += 1

    total = len(previous_citations)
    stale_total = len(stale_removed) + len(stale_mutated)
    stale_rate = round(stale_total / total, 4) if total > 0 else 0.0
    return StaleCitationReport(
        stale_removed=stale_removed,
        stale_mutated=stale_mutated,
        valid_count=valid_count,
        total_citations=total,
        stale_rate=stale_rate,
    )


def build_histogram(
    values: Sequence[float],
    bins: int = 10,
    value_range: Tuple[float, float] = (0.0, 1.0),
    eps: float = 1e-6,
) -> List[float]:
    """Bin numeric scores into a smoothed probability distribution summing to 1.0."""
    if bins < 2:
        raise ValueError("bins must be >= 2")
    lo, hi = value_range
    if hi <= lo:
        raise ValueError("value_range upper bound must exceed lower bound")
    if not values:
        raise ValueError("values must be non-empty")

    counts = [eps] * bins
    width = (hi - lo) / bins
    for val in values:
        v = float(val)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite score: {val!r}")
        clamped = min(hi, max(lo, v))
        idx = min(bins - 1, int((clamped - lo) / width))
        counts[idx] += 1.0

    total = sum(counts)
    return [c / total for c in counts]


def population_stability_index(
    baseline_scores: Sequence[float],
    current_scores: Sequence[float],
    bins: int = 10,
    value_range: Tuple[float, float] = (0.0, 1.0),
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between baseline and current score histograms."""
    p_base = build_histogram(baseline_scores, bins=bins, value_range=value_range, eps=eps)
    p_curr = build_histogram(current_scores, bins=bins, value_range=value_range, eps=eps)
    psi = sum((qc - pb) * math.log(qc / pb) for pb, qc in zip(p_base, p_curr))
    return round(max(0.0, psi), 6)


def jensen_shannon_divergence(
    baseline_scores: Sequence[float],
    current_scores: Sequence[float],
    bins: int = 10,
    value_range: Tuple[float, float] = (0.0, 1.0),
    eps: float = 1e-6,
) -> float:
    """Compute base-2 Jensen-Shannon divergence in [0.0, 1.0] between score histograms."""
    p = build_histogram(baseline_scores, bins=bins, value_range=value_range, eps=eps)
    q = build_histogram(current_scores, bins=bins, value_range=value_range, eps=eps)
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    kl_pm = sum(pi * math.log2(pi / mi) for pi, mi in zip(p, m))
    kl_qm = sum(qi * math.log2(qi / mi) for qi, mi in zip(q, m))
    jsd = 0.5 * (kl_pm + kl_qm)
    return round(max(0.0, min(1.0, jsd)), 6)


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolated percentile p in [0, 100]."""
    if not values:
        return 0.0
    if not (0.0 <= p <= 100.0):
        raise ValueError("percentile p must be in [0, 100]")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def evaluate_drift(
    baseline: RetrievalTelemetry,
    current: RetrievalTelemetry,
    thresholds: Optional[DriftThresholds] = None,
) -> DriftReport:
    """Evaluate corpus diff, stale citations, PSI/JSD score drift, latency, and hit-rate regressions."""
    cfg = thresholds or DriftThresholds()
    corpus_diff = diff_corpus(baseline.chunks, current.chunks)
    stale_report = detect_stale_citations(
        baseline.citations,
        current.chunks,
        baseline_chunks=baseline.chunks,
    )

    psi = population_stability_index(
        baseline.scores, current.scores, bins=cfg.bins, value_range=cfg.score_range
    )
    jsd = jensen_shannon_divergence(
        baseline.scores, current.scores, bins=cfg.bins, value_range=cfg.score_range
    )

    base_p95 = round(percentile(baseline.latencies_ms, 95.0), 3)
    curr_p95 = round(percentile(current.latencies_ms, 95.0), 3)
    base_hit = round(sum(1 for h in baseline.hits if h) / max(1, len(baseline.hits)), 4)
    curr_hit = round(sum(1 for h in current.hits if h) / max(1, len(current.hits)), 4)

    alerts: List[DriftAlert] = []

    if psi >= cfg.psi_critical:
        alerts.append(DriftAlert("SCORE_PSI_CRITICAL", "CRITICAL", f"Score PSI {psi:.4f} >= {cfg.psi_critical}", psi, cfg.psi_critical))
    elif psi >= cfg.psi_warn:
        alerts.append(DriftAlert("SCORE_PSI_WARN", "WARN", f"Score PSI {psi:.4f} >= {cfg.psi_warn}", psi, cfg.psi_warn))

    if jsd >= cfg.jsd_critical:
        alerts.append(DriftAlert("SCORE_JSD_CRITICAL", "CRITICAL", f"Score JSD {jsd:.4f} >= {cfg.jsd_critical}", jsd, cfg.jsd_critical))
    elif jsd >= cfg.jsd_warn:
        alerts.append(DriftAlert("SCORE_JSD_WARN", "WARN", f"Score JSD {jsd:.4f} >= {cfg.jsd_warn}", jsd, cfg.jsd_warn))

    if stale_report.stale_rate > cfg.max_stale_citation_rate:
        alerts.append(
            DriftAlert(
                "STALE_CITATIONS",
                "CRITICAL",
                f"Stale citation rate {stale_report.stale_rate:.2%} > {cfg.max_stale_citation_rate:.2%}",
                stale_report.stale_rate,
                cfg.max_stale_citation_rate,
            )
        )

    if corpus_diff.churn_rate > cfg.max_churn_rate:
        alerts.append(
            DriftAlert(
                "CORPUS_CHURN",
                "WARN",
                f"Corpus churn rate {corpus_diff.churn_rate:.2%} > {cfg.max_churn_rate:.2%}",
                corpus_diff.churn_rate,
                cfg.max_churn_rate,
            )
        )

    if base_p95 > 0.0 and (curr_p95 / base_p95) > cfg.max_p95_latency_ratio:
        ratio = round(curr_p95 / base_p95, 3)
        alerts.append(
            DriftAlert(
                "LATENCY_P95_REGRESSION",
                "CRITICAL",
                f"p95 latency {curr_p95:.1f}ms is {ratio:.2f}x baseline ({base_p95:.1f}ms)",
                ratio,
                cfg.max_p95_latency_ratio,
            )
        )

    hit_drop = round(base_hit - curr_hit, 4)
    if hit_drop > cfg.max_hit_rate_drop:
        alerts.append(
            DriftAlert(
                "HIT_RATE_REGRESSION",
                "CRITICAL",
                f"Hit rate dropped by {hit_drop:.2%} ({base_hit:.2%} -> {curr_hit:.2%})",
                hit_drop,
                cfg.max_hit_rate_drop,
            )
        )

    if any(a.severity == "CRITICAL" for a in alerts):
        status = "CRITICAL"
    elif alerts:
        status = "WARN"
    else:
        status = "HEALTHY"

    return DriftReport(
        status=status,
        corpus_diff=corpus_diff,
        stale_citations=stale_report,
        psi=psi,
        jsd=jsd,
        baseline_p95_ms=base_p95,
        current_p95_ms=curr_p95,
        baseline_hit_rate=base_hit,
        current_hit_rate=curr_hit,
        alerts=alerts,
    )
