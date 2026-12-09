"""Unit tests for RAG corpus diffing, stale-citation detection, PSI/JSD drift, and alerts."""

import unittest

from src.cli import build_sample_runs, format_markdown_report
from src.monitor import (
    ChunkSnapshot,
    CitationRef,
    RetrievalTelemetry,
    detect_stale_citations,
    diff_corpus,
    evaluate_drift,
    jensen_shannon_divergence,
    percentile,
    population_stability_index,
)


class TestCorpusDiffAndCitations(unittest.TestCase):
    def test_sha256_diff_tracks_added_modified_removed_and_unchanged(self) -> None:
        base = [
            ChunkSnapshot("c1", "d1", "original one"),
            ChunkSnapshot("c2", "d1", "unchanged text"),
            ChunkSnapshot("c3", "d2", "to be removed"),
        ]
        curr = [
            ChunkSnapshot("c1", "d1", "modified one"),
            ChunkSnapshot("c2", "d1", "unchanged text"),
            ChunkSnapshot("c4", "d3", "newly added"),
        ]

        diff = diff_corpus(base, curr)
        self.assertEqual(diff.added, ["c4"])
        self.assertEqual(diff.modified, ["c1"])
        self.assertEqual(diff.removed, ["c3"])
        self.assertEqual(diff.unchanged, ["c2"])
        self.assertAlmostEqual(diff.churn_rate, 1.0)

    def test_stale_citation_detection_catches_deleted_and_mutated_chunks(self) -> None:
        base = [
            ChunkSnapshot("c1", "d1", "alpha"),
            ChunkSnapshot("c2", "d1", "beta"),
            ChunkSnapshot("c3", "d1", "gamma"),
        ]
        curr = [
            ChunkSnapshot("c1", "d1", "alpha"),
            ChunkSnapshot("c2", "d1", "beta mutated"),
        ]
        refs = [
            CitationRef("q1", "c1"),
            CitationRef("q2", "c2"),
            CitationRef("q3", "c3"),
        ]

        report = detect_stale_citations(refs, curr, baseline_chunks=base)
        self.assertEqual(report.valid_count, 1)
        self.assertEqual([r.chunk_id for r in report.stale_mutated], ["c2"])
        self.assertEqual([r.chunk_id for r in report.stale_removed], ["c3"])
        self.assertAlmostEqual(report.stale_rate, round(2 / 3, 4))


class TestScoreDriftAndRegressions(unittest.TestCase):
    def test_psi_and_jsd_invariants(self) -> None:
        same = [0.75, 0.80, 0.82, 0.85, 0.78, 0.81]
        self.assertAlmostEqual(population_stability_index(same, same), 0.0, places=5)
        self.assertAlmostEqual(jensen_shannon_divergence(same, same), 0.0, places=5)

        shifted = [0.15, 0.22, 0.28, 0.19, 0.25, 0.30]
        psi = population_stability_index(same, shifted)
        jsd = jensen_shannon_divergence(same, shifted)
        self.assertGreater(psi, 0.25)
        self.assertGreater(jsd, 0.15)
        self.assertLessEqual(jsd, 1.0)
        # JSD is symmetric
        self.assertAlmostEqual(jsd, jensen_shannon_divergence(shifted, same), places=6)

    def test_evaluate_drift_healthy_vs_critical_and_cli_report(self) -> None:
        base_ok, curr_ok = build_sample_runs(drifted=False)
        healthy = evaluate_drift(base_ok, curr_ok)
        self.assertEqual(healthy.status, "HEALTHY")
        self.assertEqual(healthy.alerts, [])

        base_bad, curr_bad = build_sample_runs(drifted=True)
        drifted = evaluate_drift(base_bad, curr_bad)
        self.assertEqual(drifted.status, "CRITICAL")
        codes = {a.code for a in drifted.alerts}
        self.assertIn("SCORE_PSI_CRITICAL", codes)
        self.assertIn("SCORE_JSD_CRITICAL", codes)
        self.assertIn("STALE_CITATIONS", codes)
        self.assertIn("LATENCY_P95_REGRESSION", codes)
        self.assertIn("HIT_RATE_REGRESSION", codes)

        md = format_markdown_report(drifted)
        self.assertIn("CRITICAL", md)
        self.assertIn("SCORE_PSI_CRITICAL", md)

    def test_percentile_and_validation_edges(self) -> None:
        self.assertEqual(percentile([], 95), 0.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0], 50), 25.0)
        with self.assertRaises(ValueError):
            diff_corpus([ChunkSnapshot("dup", "d1", "a"), ChunkSnapshot("dup", "d1", "b")], [])
        with self.assertRaises(ValueError):
            evaluate_drift(
                RetrievalTelemetry([], [float("nan")], [10.0], [True]),
                RetrievalTelemetry([], [0.5], [10.0], [True]),
            )


if __name__ == "__main__":
    unittest.main()
