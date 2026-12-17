"""Gold mart: `gold/gold_client_engagement`,
grain `(client_id, client_tier, event_type, event_date)`.

Inputs (Silver): `silver_crm_events`.

Metrics & judgement calls (`docs/STUDENT_ASSIGNMENT.md` §4.2.C, `docs/GOLD_HANDOFF.md`):
- Grain: `(client_id, client_tier, event_type, event_date)` — no join to `silver_clients`
  is needed because `silver_crm_events` is already enriched with `client_tier`, and a
  `groupBy` performs map-side partial aggregation that handles `VIP_CORP_001` skew cleanly.
- `event_count`: `COUNT(*)` of valid CRM events in the grain bucket.
- `avg_api_latency_ms`: `ROUND(AVG(api_latency_ms), 2)` — only `api_call` rows populate
  `api_latency_ms`; other event types evaluate to `NULL`.
- `critical_ticket_count`: `SUM(CAST(is_critical_ticket AS INT))` — counts
  `support_ticket` events with `ticket_severity = 'critical'` (`0` for other rows).
- `pipeline_arr_delta_eur`: `ROUND(COALESCE(SUM(arr_delta_eur), 0.0), 2)` — sums
  `contract_renewal` ARR impact in EUR, defaulting to `0.0` when `arr_delta_eur` is `NULL`.

Idempotency: the table is rebuilt from `silver_crm_events` as of `batch_date`
(`event_date <= batch_date`) and fully overwritten (`overwriteSchema`), so re-running
a date produces the exact same table and running future dates extends it cleanly.
"""

from __future__ import annotations

import argparse
import uuid

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

TABLE_NAME = "gold_client_engagement"
GRAIN = ("client_id", "client_tier", "event_type", "event_date")
OUTPUT_COLUMNS = (
    "client_id",
    "client_tier",
    "event_type",
    "event_date",
    "event_count",
    "avg_api_latency_ms",
    "critical_ticket_count",
    "pipeline_arr_delta_eur",
)


def build(crm_events: DataFrame) -> DataFrame:
    """Aggregate conformed CRM events to `(client_id, client_tier, event_type, event_date)`."""
    aggregated = crm_events.groupBy(*GRAIN).agg(
        F.count(F.lit(1)).alias("event_count"),
        F.round(F.avg("api_latency_ms"), 2).alias("avg_api_latency_ms"),
        F.coalesce(F.sum(F.col("is_critical_ticket").cast("int")), F.lit(0))
        .cast("long")
        .alias("critical_ticket_count"),
        F.round(F.coalesce(F.sum("arr_delta_eur"), F.lit(0.0)), 2).alias("pipeline_arr_delta_eur"),
    )
    return aggregated.select(*OUTPUT_COLUMNS)


def run(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> DataFrame:
    """Rebuild `gold/gold_client_engagement` as of `batch_date` (full overwrite)."""
    lakehouse = get_lakehouse_root(lakehouse_root)
    resolved_run_id = run_id or f"manual_{uuid.uuid4().hex[:8]}"

    as_of = F.to_date(F.lit(batch_date))
    crm_events = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "silver", "silver_crm_events"))
        .filter(F.col("event_date") <= as_of)
    )

    result = build(crm_events).select(
        *OUTPUT_COLUMNS,
        as_of.alias("_as_of_date"),
        F.lit(resolved_run_id).alias("_run_id"),
        F.current_timestamp().alias("_gold_updated_at"),
    )
    (
        result.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(join_path(lakehouse, "gold", TABLE_NAME))
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gold_client_engagement.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("gold-client-engagement")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
