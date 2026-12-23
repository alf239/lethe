"""Brier-scored calibration tracking.

Record predictions with probabilities, resolve them against reality,
and track calibration over time. Lower Brier score = better calibrated.

Brier score for a single prediction: (probability - outcome)²
- 0.0 = perfect
- 0.25 = coin flip
- 1.0 = maximally wrong

Usage:
    from lethe.skills.brier import make_prediction, resolve_prediction, get_calibration

    pred_id = make_prediction(
        question="Will X happen?",
        probability=0.7,
        reasoning="Because Y",
        resolution_criteria="Z",
        category="tech",
    )
    resolve_prediction(pred_id, outcome=1)
    report = get_calibration()
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Database path — same directory as lethe.db
_DB_PATH = Path(__file__).resolve().parent.parent.parent.parent / "data" / "brier.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    probability REAL NOT NULL CHECK(probability >= 0 AND probability <= 1),
    reasoning TEXT,
    resolution_criteria TEXT,
    created_at TEXT NOT NULL,
    resolves_at TEXT,
    status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open', 'resolved', 'expired')),
    outcome INTEGER CHECK(outcome IN (0, 1)),
    resolved_at TEXT,
    brier_score REAL,
    category TEXT
);

CREATE TABLE IF NOT EXISTS calibration_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    bucket_start REAL NOT NULL,
    bucket_end REAL NOT NULL,
    count INTEGER NOT NULL,
    mean_predicted REAL NOT NULL,
    mean_outcome REAL NOT NULL,
    calibration_error REAL NOT NULL,
    logged_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_status ON predictions(status);
CREATE INDEX IF NOT EXISTS idx_predictions_category ON predictions(category);
"""


def _get_db() -> sqlite3.Connection:
    """Get a connection to the Brier database, creating it if needed."""
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Prediction:
    id: int
    question: str
    probability: float
    reasoning: Optional[str]
    resolution_criteria: Optional[str]
    created_at: str
    resolves_at: Optional[str]
    status: str
    outcome: Optional[int]
    resolved_at: Optional[str]
    brier_score: Optional[float]
    category: Optional[str]


def make_prediction(
    question: str,
    probability: float,
    reasoning: str = "",
    resolution_criteria: str = "",
    resolves_at: Optional[str] = None,
    category: Optional[str] = None,
) -> int:
    """Record a prediction. Returns the prediction ID.

    Args:
        question: The prediction question (must be resolvable as true/false).
        probability: Predicted probability [0, 1].
        reasoning: Why this probability.
        resolution_criteria: What would make this true/false.
        resolves_at: ISO timestamp when this should be resolved.
        category: Optional tag (tech, personal, world, etc.).
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {probability}")

    conn = _get_db()
    try:
        cur = conn.execute(
            """INSERT INTO predictions
               (question, probability, reasoning, resolution_criteria,
                created_at, resolves_at, category)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (question, probability, reasoning, resolution_criteria,
             _now(), resolves_at, category),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def resolve_prediction(prediction_id: int, outcome: int) -> float:
    """Resolve a prediction with its outcome (0 or 1). Returns the Brier score.

    Args:
        prediction_id: The prediction to resolve.
        outcome: 1 if the event happened, 0 if it didn't.
    """
    if outcome not in (0, 1):
        raise ValueError(f"outcome must be 0 or 1, got {outcome}")

    conn = _get_db()
    try:
        row = conn.execute(
            "SELECT probability, status FROM predictions WHERE id = ?",
            (prediction_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"prediction {prediction_id} not found")
        if row[1] == "resolved":
            raise ValueError(f"prediction {prediction_id} already resolved")

        probability = row[0]
        brier = (probability - outcome) ** 2
        now = _now()

        conn.execute(
            """UPDATE predictions
               SET outcome = ?, resolved_at = ?, brier_score = ?, status = 'resolved'
               WHERE id = ?""",
            (outcome, now, brier, prediction_id),
        )
        conn.commit()
        return brier
    finally:
        conn.close()


def get_prediction(prediction_id: int) -> Optional[Prediction]:
    """Get a single prediction by ID."""
    conn = _get_db()
    try:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
        if row is None:
            return None
        return Prediction(*row)
    finally:
        conn.close()


def list_predictions(
    status: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = 50,
) -> list[Prediction]:
    """List predictions, optionally filtered by status and/or category."""
    conn = _get_db()
    try:
        query = "SELECT * FROM predictions WHERE 1=1"
        params: list = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if category:
            query += " AND category = ?"
            params.append(category)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        rows = conn.execute(query, params).fetchall()
        return [Prediction(*row) for row in rows]
    finally:
        conn.close()


def expire_stale_predictions() -> int:
    """Mark predictions past their resolves_at as expired. Returns count expired."""
    conn = _get_db()
    try:
        now = _now()
        cur = conn.execute(
            """UPDATE predictions SET status = 'expired'
               WHERE status = 'open' AND resolves_at IS NOT NULL AND resolves_at < ?""",
            (now,),
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


@dataclass
class CalibrationReport:
    total_predictions: int
    resolved_count: int
    open_count: int
    expired_count: int
    overall_brier: Optional[float]
    mean_predicted: Optional[float]
    mean_outcome: Optional[float]
    calibration_error: Optional[float]
    buckets: list[dict]
    categories: dict[str, dict]


def get_calibration(category: Optional[str] = None) -> CalibrationReport:
    """Compute calibration report: overall Brier, per-bucket, per-category."""
    conn = _get_db()
    try:
        # Counts
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        resolved = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE status = 'resolved'"
        ).fetchone()[0]
        open_count = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE status = 'open'"
        ).fetchone()[0]
        expired = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE status = 'expired'"
        ).fetchone()[0]

        # Overall stats
        stats = conn.execute(
            """SELECT AVG(brier_score), AVG(probability), AVG(outcome)
               FROM predictions WHERE status = 'resolved'"""
        ).fetchone()

        overall_brier = stats[0]
        mean_predicted = stats[1]
        mean_outcome = stats[2]
        calibration_error = (
            abs(mean_predicted - mean_outcome)
            if mean_predicted is not None and mean_outcome is not None
            else None
        )

        # Per-bucket calibration (5 buckets: 0-0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, 0.8-1.0)
        buckets = []
        for i in range(5):
            lo, hi = i * 0.2, (i + 1) * 0.2
            row = conn.execute(
                """SELECT COUNT(*), AVG(probability), AVG(outcome)
                   FROM predictions
                   WHERE status = 'resolved' AND probability >= ? AND probability < ?""",
                (lo, hi if i < 4 else hi + 0.001),
            ).fetchone()
            if row[0] and row[0] > 0:
                buckets.append({
                    "bucket": f"{lo:.1f}-{hi:.1f}",
                    "count": row[0],
                    "mean_predicted": round(row[1], 3),
                    "mean_outcome": round(row[2], 3),
                    "calibration_error": round(abs(row[1] - row[2]), 3),
                })

        # Per-category
        categories: dict[str, dict] = {}
        if category:
            # Filter to specific category
            cat_stats = conn.execute(
                """SELECT COUNT(*), AVG(brier_score), AVG(probability), AVG(outcome)
                   FROM predictions WHERE status = 'resolved' AND category = ?""",
                (category,),
            ).fetchone()
            if cat_stats[0]:
                categories[category] = {
                    "count": cat_stats[0],
                    "brier": round(cat_stats[1], 3) if cat_stats[1] else None,
                    "mean_predicted": round(cat_stats[2], 3) if cat_stats[2] else None,
                    "mean_outcome": round(cat_stats[3], 3) if cat_stats[3] else None,
                }
        else:
            # All categories
            cat_rows = conn.execute(
                """SELECT category, COUNT(*), AVG(brier_score), AVG(probability), AVG(outcome)
                   FROM predictions WHERE status = 'resolved' AND category IS NOT NULL
                   GROUP BY category"""
            ).fetchall()
            for row in cat_rows:
                categories[row[0]] = {
                    "count": row[1],
                    "brier": round(row[2], 3) if row[2] else None,
                    "mean_predicted": round(row[3], 3) if row[3] else None,
                    "mean_outcome": round(row[4], 3) if row[4] else None,
                }

        return CalibrationReport(
            total_predictions=total,
            resolved_count=resolved,
            open_count=open_count,
            expired_count=expired,
            overall_brier=round(overall_brier, 3) if overall_brier else None,
            mean_predicted=round(mean_predicted, 3) if mean_predicted else None,
            mean_outcome=round(mean_outcome, 3) if mean_outcome else None,
            calibration_error=round(calibration_error, 3) if calibration_error else None,
            buckets=buckets,
            categories=categories,
        )
    finally:
        conn.close()


def format_report(report: CalibrationReport) -> str:
    """Format a calibration report as readable text."""
    lines = ["# Brier Calibration Report", ""]
    lines.append(f"Total predictions: {report.total_predictions}")
    lines.append(f"Resolved: {report.resolved_count}")
    lines.append(f"Open: {report.open_count}")
    lines.append(f"Expired: {report.expired_count}")
    lines.append("")

    if report.overall_brier is not None:
        lines.append(f"Overall Brier score: {report.overall_brier:.3f} (lower = better)")
        if report.mean_predicted is not None:
            lines.append(f"Mean predicted: {report.mean_predicted:.3f}")
        if report.mean_outcome is not None:
            lines.append(f"Mean outcome: {report.mean_outcome:.3f}")
        if report.calibration_error is not None:
            lines.append(f"Calibration error: {report.calibration_error:.3f}")
        lines.append("")

    if report.buckets:
        lines.append("## Per-bucket calibration")
        for b in report.buckets:
            lines.append(
                f"  {b['bucket']}: n={b['count']}, "
                f"predicted={b['mean_predicted']:.2f}, "
                f"actual={b['mean_outcome']:.2f}, "
                f"error={b['calibration_error']:.2f}"
            )
        lines.append("")

    if report.categories:
        lines.append("## Per-category")
        for cat, stats in report.categories.items():
            lines.append(f"  {cat}: n={stats['count']}, brier={stats['brier']}")
        lines.append("")

    return "\n".join(lines)


# CLI interface
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Brier calibration tracker")
    sub = parser.add_subparsers(dest="command")

    # predict
    p_predict = sub.add_parser("predict", help="Record a prediction")
    p_predict.add_argument("--question", required=True)
    p_predict.add_argument("--probability", type=float, required=True)
    p_predict.add_argument("--reasoning", default="")
    p_predict.add_argument("--resolution-criteria", default="")
    p_predict.add_argument("--resolves-at", default=None)
    p_predict.add_argument("--category", default=None)

    # resolve
    p_resolve = sub.add_parser("resolve", help="Resolve a prediction")
    p_resolve.add_argument("--id", type=int, required=True)
    p_resolve.add_argument("--outcome", type=int, required=True, choices=[0, 1])

    # list
    p_list = sub.add_parser("list", help="List predictions")
    p_list.add_argument("--status", default=None, choices=["open", "resolved", "expired"])
    p_list.add_argument("--category", default=None)
    p_list.add_argument("--limit", type=int, default=20)

    # report
    sub.add_parser("report", help="Show calibration report")

    # expire
    sub.add_parser("expire", help="Expire stale predictions")

    args = parser.parse_args()

    if args.command == "predict":
        pred_id = make_prediction(
            question=args.question,
            probability=args.probability,
            reasoning=args.reasoning,
            resolution_criteria=args.resolution_criteria,
            resolves_at=args.resolves_at,
            category=args.category,
        )
        print(f"Recorded prediction #{pred_id}: {args.question} (p={args.probability})")

    elif args.command == "resolve":
        brier = resolve_prediction(args.id, args.outcome)
        print(f"Resolved prediction #{args.id}: outcome={args.outcome}, Brier={brier:.3f}")

    elif args.command == "list":
        preds = list_predictions(status=args.status, category=args.category, limit=args.limit)
        if not preds:
            print("No predictions found.")
        for p in preds:
            status_mark = "✓" if p.status == "resolved" else "○"
            outcome_str = f" outcome={p.outcome}" if p.outcome is not None else ""
            brier_str = f" brier={p.brier_score:.3f}" if p.brier_score is not None else ""
            print(f"  {status_mark} #{p.id} [{p.status}] p={p.probability:.2f}{outcome_str}{brier_str} — {p.question}")

    elif args.command == "report":
        report = get_calibration()
        print(format_report(report))

    elif args.command == "expire":
        count = expire_stale_predictions()
        print(f"Expired {count} stale predictions.")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()