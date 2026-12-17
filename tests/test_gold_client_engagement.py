"""Tests for Gold `gold_client_engagement` mart."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from spark_jobs.gold import build_client_engagement as gce

CRM_SCHEMA = (
    "client_id string, client_tier string, event_type string, event_date date, "
    "api_latency_ms double, is_critical_ticket boolean, arr_delta_eur double"
)


@pytest.fixture()
def crm_events(spark: SparkSession):
    return spark.createDataFrame(
        [
            # Two api_call events for VIP_CORP_001 on D1 -> avg latency 150.33
            ("VIP_CORP_001", "Enterprise", "api_call", date(2026, 1, 5), 100.25, False, None),
            ("VIP_CORP_001", "Enterprise", "api_call", date(2026, 1, 5), 200.41, False, None),
            # Support tickets for VIP_CORP_001 on D1 (1 critical, 1 non-critical)
            ("VIP_CORP_001", "Enterprise", "support_ticket", date(2026, 1, 5), None, True, None),
            ("VIP_CORP_001", "Enterprise", "support_ticket", date(2026, 1, 5), None, False, None),
            # Contract renewals for CLI_0002 on D2
            (
                "CLI_0002",
                "Gold",
                "contract_renewal",
                date(2026, 1, 6),
                None,
                False,
                12500.125,
            ),
            ("CLI_0002", "Gold", "contract_renewal", date(2026, 1, 6), None, False, 2500.0),
            # Future event after 2026-01-14 cutoff
            ("CLI_0002", "Gold", "page_view", date(2026, 1, 20), None, False, None),
        ],
        CRM_SCHEMA,
    )


def _rows(df):
    return {
        (r["client_id"], r["client_tier"], r["event_type"], r["event_date"]): r
        for r in df.collect()
    }


def test_build_aggregates_engagement_metrics(crm_events):
    out = gce.build(crm_events)
    assert tuple(out.columns) == gce.OUTPUT_COLUMNS

    rows = _rows(out)
    assert set(rows) == {
        ("VIP_CORP_001", "Enterprise", "api_call", date(2026, 1, 5)),
        ("VIP_CORP_001", "Enterprise", "support_ticket", date(2026, 1, 5)),
        ("CLI_0002", "Gold", "contract_renewal", date(2026, 1, 6)),
        ("CLI_0002", "Gold", "page_view", date(2026, 1, 20)),
    }

    api = rows[("VIP_CORP_001", "Enterprise", "api_call", date(2026, 1, 5))]
    assert api["event_count"] == 2
    assert api["avg_api_latency_ms"] == pytest.approx(150.33)
    assert api["critical_ticket_count"] == 0
    assert api["pipeline_arr_delta_eur"] == 0.0

    tickets = rows[("VIP_CORP_001", "Enterprise", "support_ticket", date(2026, 1, 5))]
    assert tickets["event_count"] == 2
    assert tickets["avg_api_latency_ms"] is None
    assert tickets["critical_ticket_count"] == 1
    assert tickets["pipeline_arr_delta_eur"] == 0.0

    renewals = rows[("CLI_0002", "Gold", "contract_renewal", date(2026, 1, 6))]
    assert renewals["event_count"] == 2
    assert renewals["avg_api_latency_ms"] is None
    assert renewals["critical_ticket_count"] == 0
    assert renewals["pipeline_arr_delta_eur"] == pytest.approx(15000.13)


def test_run_is_idempotent_and_respects_as_of_date(spark: SparkSession, crm_events, tmp_path: Path):
    lake = str(tmp_path)
    crm_events.write.format("delta").save(f"{lake}/silver/silver_crm_events")

    gce.run(spark, "2026-01-14", lake, run_id="r1")
    gce.run(spark, "2026-01-14", lake, run_id="r2")

    out = spark.read.format("delta").load(f"{lake}/gold/{gce.TABLE_NAME}")
    assert tuple(out.columns) == (
        *gce.OUTPUT_COLUMNS,
        "_as_of_date",
        "_run_id",
        "_gold_updated_at",
    )
    assert out.count() == 3  # Excludes 2026-01-20 future event
    assert {r["_run_id"] for r in out.collect()} == {"r2"}
    assert {r["_as_of_date"] for r in out.collect()} == {date(2026, 1, 14)}
    assert out.groupBy(*gce.GRAIN).count().filter("count > 1").count() == 0
    assert sum(r["event_count"] for r in out.collect()) == 6
