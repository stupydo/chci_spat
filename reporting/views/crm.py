"""CRM Client Engagement reporting view (`reporting/views/crm.py`).

Reads strictly from `gold/gold_client_engagement` via `reporting.db.read_delta_table`
and covers all KPIs required by `docs/STUDENT_ASSIGNMENT.md` §4.5.3:
- Event volume by `client_tier` and `event_type`
- `VIP_CORP_001` traffic share
- Average API latency & critical support ticket trends
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from reporting.db import read_delta_table

VIP_CLIENT_ID = "VIP_CORP_001"


def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dtypes on the Gold CRM dataframe for filtering and charting."""
    out = df.copy()
    out["event_date"] = pd.to_datetime(out["event_date"]).dt.date
    out["event_count"] = pd.to_numeric(out["event_count"], errors="coerce").fillna(0).astype(int)
    out["critical_ticket_count"] = (
        pd.to_numeric(out["critical_ticket_count"], errors="coerce").fillna(0).astype(int)
    )
    out["avg_api_latency_ms"] = pd.to_numeric(out["avg_api_latency_ms"], errors="coerce")
    out["pipeline_arr_delta_eur"] = pd.to_numeric(
        out["pipeline_arr_delta_eur"], errors="coerce"
    ).fillna(0.0)
    return out


def render() -> None:
    """Render the CRM Client Engagement view strictly from `gold/gold_client_engagement`."""
    st.subheader("CRM Client Engagement")
    raw_df = read_delta_table("gold/gold_client_engagement")
    if raw_df is None or raw_df.empty:
        st.info("gold_client_engagement is not built yet.")
        return

    df = _prepare_frame(raw_df)
    try:
        from reporting.filters import PERIOD_KEY, filter_by_period

        if PERIOD_KEY in st.session_state:
            df = filter_by_period(df, "event_date")
    except ImportError:
        pass

    if df.empty:
        st.warning("No CRM engagement rows fall within the selected dashboard period.")
        return

    min_date, max_date = df["event_date"].min(), df["event_date"].max()
    tiers = sorted(df["client_tier"].dropna().unique().tolist())
    event_types = sorted(df["event_type"].dropna().unique().tolist())
    clients = sorted(df["client_id"].dropna().unique().tolist())

    f1, f2, f3, f4 = st.columns([2, 2, 2, 2])
    with f1:
        selected_tiers = st.multiselect(
            "Client Tier", options=tiers, default=tiers, key="crm_tiers"
        )
    with f2:
        selected_types = st.multiselect(
            "Event Type", options=event_types, default=event_types, key="crm_event_types"
        )
    with f3:
        selected_clients = st.multiselect(
            "Client ID (optional)", options=clients, default=[], key="crm_clients"
        )
    with f4:
        date_range = st.date_input(
            "Event Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="crm_date_range",
        )

    mask = df["client_tier"].isin(selected_tiers) & df["event_type"].isin(selected_types)
    if selected_clients:
        mask &= df["client_id"].isin(selected_clients)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
        mask &= (df["event_date"] >= start_d) & (df["event_date"] <= end_d)

    filtered = df.loc[mask]
    if filtered.empty:
        st.warning("No CRM engagement rows match the current filter selection.")
        return

    total_events = int(filtered["event_count"].sum())
    vip_events = int(filtered.loc[filtered["client_id"] == VIP_CLIENT_ID, "event_count"].sum())
    vip_share_pct = (vip_events / total_events * 100.0) if total_events > 0 else 0.0

    api_rows = filtered.loc[
        (filtered["event_type"] == "api_call") & filtered["avg_api_latency_ms"].notna()
    ]
    if not api_rows.empty and api_rows["event_count"].sum() > 0:
        weighted_latency = float(
            (api_rows["avg_api_latency_ms"] * api_rows["event_count"]).sum()
            / api_rows["event_count"].sum()
        )
        latency_label = f"{weighted_latency:.1f} ms"
    else:
        latency_label = "N/A"

    critical_tickets = int(filtered["critical_ticket_count"].sum())
    arr_delta_eur = float(filtered["pipeline_arr_delta_eur"].sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total CRM Events", f"{total_events:,}")
    k2.metric(f"{VIP_CLIENT_ID} Traffic Share", f"{vip_share_pct:.2f}%", f"{vip_events:,} events")
    k3.metric("Weighted Avg API Latency", latency_label)
    k4.metric("Critical Support Tickets", f"{critical_tickets:,}")
    k5.metric("Pipeline ARR Delta (EUR)", f"€{arr_delta_eur:,.2f}")

    c1, c2 = st.columns(2)
    with c1:
        vol_df = (
            filtered.groupby(["client_tier", "event_type"], as_index=False)["event_count"]
            .sum()
            .sort_values("event_count", ascending=False)
        )
        fig_vol = px.bar(
            vol_df,
            x="client_tier",
            y="event_count",
            color="event_type",
            barmode="stack",
            title="Event Volume by Client Tier and Event Type",
            labels={"client_tier": "Client Tier", "event_count": "Events", "event_type": "Type"},
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    with c2:
        share_df = pd.DataFrame(
            [
                {"segment": VIP_CLIENT_ID, "event_count": vip_events},
                {"segment": "All Other Clients", "event_count": max(total_events - vip_events, 0)},
            ]
        )
        fig_vip = px.pie(
            share_df,
            names="segment",
            values="event_count",
            hole=0.45,
            title=f"{VIP_CLIENT_ID} Traffic Share vs. Rest of Clients",
        )
        st.plotly_chart(fig_vip, use_container_width=True)

    t1, t2 = st.columns(2)
    with t1:
        if not api_rows.empty:
            lat_daily = (
                api_rows.assign(_weighted=api_rows["avg_api_latency_ms"] * api_rows["event_count"])
                .groupby("event_date", as_index=False)
                .agg(_weighted=("_weighted", "sum"), events=("event_count", "sum"))
            )
            lat_daily["avg_api_latency_ms"] = (lat_daily["_weighted"] / lat_daily["events"]).round(
                2
            )
            fig_lat = px.line(
                lat_daily.sort_values("event_date"),
                x="event_date",
                y="avg_api_latency_ms",
                markers=True,
                title="Daily Weighted Average API Latency (ms)",
                labels={"event_date": "Date", "avg_api_latency_ms": "Avg Latency (ms)"},
            )
            st.plotly_chart(fig_lat, use_container_width=True)
        else:
            st.info("No `api_call` latency data in the selected filter range.")

    with t2:
        crit_daily = (
            filtered.groupby("event_date", as_index=False)["critical_ticket_count"]
            .sum()
            .sort_values("event_date")
        )
        fig_crit = px.bar(
            crit_daily,
            x="event_date",
            y="critical_ticket_count",
            title="Daily Critical Support Tickets",
            labels={"event_date": "Date", "critical_ticket_count": "Critical Tickets"},
        )
        st.plotly_chart(fig_crit, use_container_width=True)

    st.markdown("#### Client Engagement Breakdown")
    top_clients = (
        filtered.groupby(["client_id", "client_tier"], as_index=False)
        .agg(
            event_count=("event_count", "sum"),
            critical_ticket_count=("critical_ticket_count", "sum"),
            pipeline_arr_delta_eur=("pipeline_arr_delta_eur", "sum"),
        )
        .sort_values("event_count", ascending=False)
    )
    top_clients["traffic_share_pct"] = (
        (top_clients["event_count"] / total_events * 100.0).round(2) if total_events else 0.0
    )
    st.dataframe(top_clients, use_container_width=True, hide_index=True)
