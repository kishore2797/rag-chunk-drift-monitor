"""CLI runner for RAG corpus diff, stale-citation audit, and score/latency drift report."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from typing import List

from .monitor import (
    ChunkSnapshot,
    CitationRef,
    DriftReport,
    RetrievalTelemetry,
    evaluate_drift,
)


def build_sample_runs(drifted: bool = True) -> tuple[RetrievalTelemetry, RetrievalTelemetry]:
    base_chunks = [
        ChunkSnapshot("c-auth-1", "doc-auth", "Verify HMAC SHA256 signature and audience claim before tool call."),
        ChunkSnapshot("c-auth-2", "doc-auth", "Enforce PKCE S256 on all public OAuth 2.1 clients."),
        ChunkSnapshot("c-rag-1", "doc-rag", "Reciprocal rank fusion merges BM25 and dense retrieval scores."),
        ChunkSnapshot("c-rag-2", "doc-rag", "Maximal marginal relevance reduces redundant context chunks."),
        ChunkSnapshot("c-sla-1", "doc-sla", "Enterprise p95 latency target is 45ms across regional edges."),
        ChunkSnapshot("c-sla-2", "doc-sla", "Standard tier supports 100k queries per month."),
    ]
    citations = [
        CitationRef("q1", "c-auth-1"),
        CitationRef("q2", "c-rag-1"),
        CitationRef("q3", "c-sla-1"),
        CitationRef("q4", "c-sla-2"),
    ]
    base_scores = [0.84, 0.81, 0.79, 0.88, 0.76, 0.83, 0.80, 0.85, 0.77, 0.82]
    base_latencies = [28.0, 31.0, 33.0, 30.0, 35.0, 32.0, 29.0, 34.0, 36.0, 38.0]
    base_hits = [True] * 9 + [False]

    baseline = RetrievalTelemetry(
        chunks=base_chunks,
        scores=base_scores,
        latencies_ms=base_latencies,
        hits=base_hits,
        citations=citations,
    )

    if not drifted:
        current = RetrievalTelemetry(
            chunks=base_chunks,
            scores=base_scores,
            latencies_ms=base_latencies,
            hits=base_hits,
            citations=citations,
        )
        return baseline, current

    curr_chunks = [
        base_chunks[0],
        base_chunks[1],
        ChunkSnapshot("c-rag-1", "doc-rag", "Reciprocal rank fusion merges sparse BM25 with vector embeddings (v2)."),
        base_chunks[3],
        # c-sla-1 removed (creates stale deleted citation)
        base_chunks[5],
        ChunkSnapshot("c-edge-1", "doc-edge", "Edge cache invalidation runs via tenant-scoped purge."),
    ]
    curr_scores = [0.42, 0.38, 0.45, 0.31, 0.49, 0.36, 0.41, 0.52, 0.39, 0.44]
    curr_latencies = [45.0, 52.0, 58.0, 49.0, 61.0, 55.0, 63.0, 68.0, 74.0, 79.0]
    curr_hits = [True, True, False, True, False, True, False, True, False, True]

    current = RetrievalTelemetry(
        chunks=curr_chunks,
        scores=curr_scores,
        latencies_ms=curr_latencies,
        hits=curr_hits,
    )
    return baseline, current


def format_markdown_report(report: DriftReport) -> str:
    diff = report.corpus_diff
    stale = report.stale_citations
    lines = [
        f"# RAG Chunk & Retrieval Drift Report — Status: **{report.status}**",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Corpus Diff | +{len(diff.added)} added, ~{len(diff.modified)} modified, -{len(diff.removed)} removed (churn={diff.churn_rate:.2%}) |",
        f"| Stale Citations | {len(stale.stale_removed)} deleted, {len(stale.stale_mutated)} mutated / {stale.total_citations} total ({stale.stale_rate:.2%}) |",
        f"| Score Drift | PSI={report.psi:.4f}, JSD={report.jsd:.4f} |",
        f"| p95 Latency | {report.baseline_p95_ms:.1f}ms -> {report.current_p95_ms:.1f}ms |",
        f"| Hit Rate | {report.baseline_hit_rate:.2%} -> {report.current_hit_rate:.2%} |",
        "",
        "## Alerts",
    ]
    if not report.alerts:
        lines.append("- None (all drift indicators within thresholds)")
    else:
        for alert in report.alerts:
            lines.append(f"- **[{alert.severity}] `{alert.code}`**: {alert.message}")
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RAG chunk & retrieval drift monitor report.")
    parser.add_argument("--healthy", action="store_true", help="Simulate healthy zero-drift run")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    args = parser.parse_args(argv)

    baseline, current = build_sample_runs(drifted=not args.healthy)
    report = evaluate_drift(baseline, current)
    if args.format == "json":
        print(json.dumps(asdict(report), indent=2))
    else:
        print(format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
