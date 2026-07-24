"""Sidebar: run selector + stage-status indicator, shared by every page."""

from __future__ import annotations

import streamlit as st

from .data_loader import get_available_runs, get_manifest_reader

_STATUS_ICON = {"complete": "✅", "skipped": "⏭️", "failed": "❌", "running": "⏳", "pending": "⬜"}


def render_sidebar() -> str | None:
    st.sidebar.title("🔬 WM811K Platform")
    runs = get_available_runs()

    if not runs:
        st.sidebar.warning("No pipeline runs found. Run `python main.py` first.")
        return None

    run_id = st.sidebar.selectbox("Pipeline run", runs, index=0)
    reader = get_manifest_reader(run_id)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Stage status")
    for stage, status in reader.all_stage_statuses().items():
        icon = _STATUS_ICON.get(status["status"], "⬜")
        elapsed = f" · {status['elapsed_seconds']:.1f}s" if status.get("elapsed_seconds") else ""
        st.sidebar.markdown(f"{icon} `{stage}`{elapsed}")

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Run: `{run_id}`")
    st.sidebar.caption(f"Created: {reader.manifest.get('created_at', '—')[:19].replace('T', ' ')}")

    return run_id
