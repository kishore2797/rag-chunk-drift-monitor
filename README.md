# rag-chunk-drift-monitor

[![CI](https://github.com/kishore2797/rag-chunk-drift-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/kishore2797/rag-chunk-drift-monitor/actions/workflows/ci.yml)

Zero-dependency Python 3 production RAG corpus and retrieval drift monitor providing SHA-256 chunk diffing, stale-citation auditing, Population Stability Index (PSI) and Jensen-Shannon divergence (JSD) on similarity score histograms, and p95 latency / hit-rate regression alerting.

## Architecture

```mermaid
flowchart LR
  Base["Baseline Snapshot (Chunks + Scores + Citations + Latency)"] --> Diff["diff_corpus (SHA-256 Added/Modified/Removed)"]
  Curr["Current Snapshot"] --> Diff
  Curr --> Stale["detect_stale_citations (Deleted & Mutated)"]
  Base --> Stale
  Base --> Dist["PSI & Base-2 JSD Histograms"]
  Curr --> Dist
  Diff --> Eval["evaluate_drift (Thresholds -> HEALTHY / WARN / CRITICAL)"]
  Stale --> Eval
  Dist --> Eval
  Eval --> CLI["src.cli (Markdown / JSON Drift Report)"]
```

## Capabilities

- **SHA-256 Corpus Diffing (`diff_corpus`)**: Detects `added`, `modified`, `removed`, `unchanged` chunks and `churn_rate`.
- **Stale Citation Auditing (`detect_stale_citations`)**: Flags previously cited `chunk_id`s that were deleted or whose content hash changed.
- **Score Distribution Drift (`population_stability_index`, `jensen_shannon_divergence`)**: Smoothed histogram binning with standard `PSI >= 0.10 / 0.25` and symmetric base-2 `JSD in [0, 1]` checks.
- **Latency & Hit-Rate Regression Flags (`evaluate_drift`)**: Tracks p95 latency ratio and hit-rate drop to emit structured `WARN` / `CRITICAL` alerts.

## Quick Start & Sample Output

```bash
python3 -m src.cli
```

```markdown
# RAG Chunk & Retrieval Drift Report — Status: **CRITICAL**

| Metric | Value |
| --- | --- |
| Corpus Diff | +1 added, ~1 modified, -1 removed (churn=50.00%) |
| Stale Citations | 1 deleted, 1 mutated / 4 total (50.00%) |
| Score Drift | PSI=30.6819, JSD=1.0000 |
| p95 Latency | 37.1ms -> 76.8ms |
| Hit Rate | 90.00% -> 60.00% |
```

## Testing

```bash
python3 -m unittest discover -s tests -v
```
