"""
ui/streamlit_app.py

Streamlit web interface for the AI Automation Audit Agent.

Run:
    streamlit run ui/streamlit_app.py
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Automation Audit Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Styles
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
<style>
/* Global */
.main { background-color: #f8f9fc; }

/* Metric cards */
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    text-align: center;
    border-left: 4px solid #4f46e5;
}
.metric-number {
    font-size: 2.4rem;
    font-weight: 700;
    color: #4f46e5;
    line-height: 1;
}
.metric-label {
    font-size: 0.85rem;
    color: #64748b;
    margin-top: 6px;
    font-weight: 500;
}

/* Pain point cards */
.pain-card {
    background: white;
    border-radius: 10px;
    padding: 16px 20px;
    margin: 8px 0;
    border-left: 4px solid #ef4444;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.pain-card h4 { margin: 0 0 6px 0; color: #1e293b; font-size: 0.95rem; }
.pain-card p { margin: 0; color: #64748b; font-size: 0.85rem; }

/* Automation cards */
.auto-card {
    background: white;
    border-radius: 10px;
    padding: 18px 22px;
    margin: 10px 0;
    border-left: 4px solid #10b981;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.auto-card h3 { margin: 0 0 8px 0; color: #1e293b; font-size: 1rem; }

/* Badges */
.badge-low { background: #dcfce7; color: #166534; padding: 2px 10px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; }
.badge-medium { background: #fef9c3; color: #854d0e; padding: 2px 10px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; }
.badge-high { background: #fee2e2; color: #991b1b; padding: 2px 10px; border-radius: 20px; font-size: 0.78rem; font-weight: 600; }

/* Roadmap phase */
.phase-card {
    background: white;
    border-radius: 10px;
    padding: 18px 22px;
    margin: 10px 0;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.phase-1 { border-top: 4px solid #10b981; }
.phase-2 { border-top: 4px solid #3b82f6; }
.phase-3 { border-top: 4px solid #8b5cf6; }

/* Section header */
.section-header {
    font-size: 1.3rem;
    font-weight: 700;
    color: #1e293b;
    margin: 24px 0 12px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid #e2e8f0;
}
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/bot.png",
        width=64,
    )
    st.title("AI Automation Audit Agent")
    st.caption("Powered by LangChain + ChromaDB + OpenAI")

    st.divider()

    # API status check
    st.subheader("🔌 API Status")
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if resp.status_code == 200:
            health = resp.json()
            st.success("API Connected ✓")
            st.caption(f"Model: `{health.get('model', 'unknown')}`")
            st.caption(f"Docs in store: `{health.get('vector_store_doc_count', 0)}`")
        else:
            st.error("API Error")
    except Exception:
        st.error("API Offline")
        st.caption(f"Start API: `python main.py`")

    st.divider()

    # Settings
    st.subheader("⚙️ Settings")
    api_url = st.text_input("API URL", value=API_BASE_URL)
    target_platforms = st.multiselect(
        "Target Platforms",
        options=["make.com", "zapier", "n8n", "native"],
        default=["make.com", "zapier"],
    )
    reset_store = st.checkbox(
        "Reset vector store before analysis",
        value=False,
        help="Clear previous documents before analyzing new ones",
    )

    st.divider()

    # Quick links
    st.subheader("🔗 Quick Links")
    st.markdown(f"[📘 API Docs]({api_url}/docs)")
    st.markdown(f"[🎬 Run Demo]({api_url}/demo)")
    st.markdown("[🔧 Make.com](https://make.com)")
    st.markdown("[⚡ Zapier](https://zapier.com)")


def _render_report(report: Dict[str, Any]):
    """Render the full analysis report in the Streamlit UI."""

    st.divider()
    st.markdown("## 📊 Automation Audit Report")
    st.caption(
        f"Report ID: `{report.get('report_id', 'N/A')[:20]}...` | "
        f"Generated: {report.get('generated_at', 'N/A')[:19]}"
    )

    # ── KPI Metrics Row ──────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)

    total_automations = report.get("total_automations_identified", 0)
    total_hours = report.get("total_estimated_hours_saved_per_week", 0)
    pain_points = len(report.get("identified_pain_points", []))
    blueprints = len(report.get("make_blueprints", []))

    with col1:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-number">{total_automations}</div>'
            f'<div class="metric-label">Automations Found</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-number">{total_hours:.0f}h</div>'
            f'<div class="metric-label">Saved Per Week</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-number">{pain_points}</div>'
            f'<div class="metric-label">Pain Points</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-number">{blueprints}</div>'
            f'<div class="metric-label">Make.com Blueprints</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Workflow Summary ─────────────────────────────────────────
    st.markdown('<div class="section-header">📋 Workflow Summary</div>', unsafe_allow_html=True)
    summary = report.get("workflow_summary", "No summary available.")
    st.markdown(
        f'<div style="background:white;padding:20px;border-radius:10px;'
        f'box-shadow:0 1px 4px rgba(0,0,0,0.06);line-height:1.7;color:#374151;">'
        f"{summary}</div>",
        unsafe_allow_html=True,
    )

    # ── Pain Points ──────────────────────────────────────────────
    st.markdown('<div class="section-header">🚨 Identified Pain Points</div>', unsafe_allow_html=True)
    pain_points_data = report.get("identified_pain_points", [])

    if pain_points_data:
        for pp in pain_points_data:
            score = pp.get("automation_potential_score", 5)
            hours = pp.get("estimated_hours_wasted_per_week", 0)
            score_color = "#ef4444" if score >= 8 else "#f59e0b" if score >= 5 else "#6b7280"

            st.markdown(
                f'<div class="pain-card">'
                f'<h4>🔴 {pp.get("title", "Untitled")}</h4>'
                f'<p>{pp.get("description", "")}</p>'
                f'<p style="margin-top:8px;">'
                f'<strong>Frequency:</strong> {pp.get("frequency", "unknown")} &nbsp;|&nbsp; '
                f'<strong>Time wasted:</strong> ~{hours:.1f}h/week &nbsp;|&nbsp; '
                f'<strong>Potential:</strong> <span style="color:{score_color};font-weight:700;">{score}/10</span>'
                f"</p></div>",
                unsafe_allow_html=True,
            )
    else:
        st.info("No pain points detected.")

    # ── Automation Opportunities ─────────────────────────────────
    st.markdown(
        '<div class="section-header">⚡ Automation Opportunities</div>',
        unsafe_allow_html=True,
    )
    opportunities = report.get("automation_opportunities", [])

    if opportunities:
        for i, opp in enumerate(opportunities, 1):
            complexity = opp.get("complexity", "medium")
            badge_class = f"badge-{complexity}"
            platform = opp.get("platform", "make.com")
            hours_saved = opp.get("estimated_time_saved_hours_per_week", 0)
            roi = opp.get("roi_score", 5)
            actions = opp.get("actions", [])

            with st.expander(
                f"#{i}: {opp.get('title', 'Unnamed')} "
                f"— {hours_saved:.1f}h/week saved | ROI: {roi}/10"
            ):
                col_left, col_right = st.columns([3, 2])

                with col_left:
                    st.markdown(f"**Description:** {opp.get('description', '')}")
                    st.markdown(f"**Trigger:** `{opp.get('trigger', 'Unknown')}`")
                    st.markdown("**Actions:**")
                    for action in actions:
                        st.markdown(f"  - {action}")

                with col_right:
                    st.markdown(
                        f'<span class="{badge_class}">{complexity.upper()}</span> '
                        f'<span style="background:#ede9fe;color:#5b21b6;padding:2px 10px;'
                        f'border-radius:20px;font-size:0.78rem;font-weight:600;">'
                        f"{platform}</span>",
                        unsafe_allow_html=True,
                    )
                    st.metric("Hours Saved/Week", f"{hours_saved:.1f}h")
                    st.metric("ROI Score", f"{roi}/10")

                    apps = opp.get("required_apps", [])
                    if apps:
                        st.markdown(f"**Required apps:** {', '.join(apps)}")

                steps = opp.get("implementation_steps", [])
                if steps:
                    st.markdown("**Implementation Steps:**")
                    for step in steps:
                        st.markdown(f"  {step}")
    else:
        st.info("No automation opportunities generated.")

    # ── Roadmap ──────────────────────────────────────────────────
    st.markdown(
        '<div class="section-header">🗺️ Automation Roadmap</div>',
        unsafe_allow_html=True,
    )
    roadmap = report.get("automation_roadmap", [])
    phase_classes = ["phase-1", "phase-2", "phase-3"]

    if roadmap:
        cols = st.columns(min(len(roadmap), 3))
        for i, phase in enumerate(roadmap[:3]):
            with cols[i]:
                phase_automations = phase.get("automations", [])
                automations_html = "".join(
                    f"<li style='margin:4px 0;font-size:0.85rem;color:#374151;'>{a}</li>"
                    for a in phase_automations
                )
                st.markdown(
                    f'<div class="phase-card {phase_classes[i]}">'
                    f'<h4 style="margin:0 0 8px;color:#1e293b;">{phase.get("phase", "")}</h4>'
                    f'<p style="color:#64748b;font-size:0.82rem;margin:0 0 8px;">⏱ {phase.get("timeline", "")}</p>'
                    f'<ul style="padding-left:16px;margin:8px 0;">{automations_html}</ul>'
                    f'<p style="font-weight:600;color:#4f46e5;margin:8px 0 4px;">'
                    f'~{phase.get("estimated_total_hours_saved_per_week", 0):.0f}h saved/week</p>'
                    f'<p style="color:#64748b;font-size:0.82rem;margin:0;">{phase.get("rationale", "")}</p>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.info("No roadmap generated.")

    # ── Make.com Blueprints ──────────────────────────────────────
    blueprints_data = report.get("make_blueprints", [])
    if blueprints_data:
        st.markdown(
            '<div class="section-header">🔵 Make.com Blueprints</div>',
            unsafe_allow_html=True,
        )
        for bp in blueprints_data:
            with st.expander(f"📘 {bp.get('name', 'Blueprint')}"):
                # Connection summary
                connections = bp.get("connections_required", [])
                if connections:
                    st.markdown("**Required Connections:**")
                    conn_cols = st.columns(min(len(connections), 4))
                    for j, conn in enumerate(connections):
                        with conn_cols[j % 4]:
                            st.markdown(
                                f"<div style='background:#eff6ff;padding:8px 12px;"
                                f"border-radius:8px;text-align:center;font-size:0.82rem;"
                                f"color:#1e40af;font-weight:600;'>"
                                f"🔗 {conn.get('app', 'App')}</div>",
                                unsafe_allow_html=True,
                            )

                # Implementation guide
                guide = bp.get("implementation_guide", [])
                if guide:
                    st.markdown("**Setup Guide:**")
                    for step in guide:
                        st.markdown(f"  {step}")

                # Raw JSON
                with st.expander("📄 View Raw Blueprint JSON"):
                    st.json(bp.get("scenario", {}))

    # ── Download Section ─────────────────────────────────────────
    st.divider()
    st.markdown("### 📥 Download Report")

    col_dl1, col_dl2, _ = st.columns([2, 2, 3])

    with col_dl1:
        st.download_button(
            label="⬇️ Download Full Report (JSON)",
            data=json.dumps(report, indent=2, default=str),
            file_name=f"automation_audit_{report.get('report_id', 'report')[:8]}.json",
            mime="application/json",
            use_container_width=True,
        )

    with col_dl2:
        # Create a simple text summary
        summary_text = _build_text_summary(report)
        st.download_button(
            label="⬇️ Download Summary (TXT)",
            data=summary_text,
            file_name=f"automation_summary_{report.get('report_id', 'report')[:8]}.txt",
            mime="text/plain",
            use_container_width=True,
        )


def _build_text_summary(report: Dict) -> str:
    """Build a human-readable text summary of the report."""
    lines = [
        "=" * 60,
        "AI AUTOMATION AUDIT REPORT",
        "=" * 60,
        "",
        f"Report ID: {report.get('report_id', 'N/A')}",
        f"Generated: {report.get('generated_at', 'N/A')}",
        f"Company Context: {report.get('company_context', 'N/A')}",
        "",
        "SUMMARY",
        "-" * 40,
        report.get("workflow_summary", ""),
        "",
        f"Total Automations Identified: {report.get('total_automations_identified', 0)}",
        f"Estimated Hours Saved Per Week: {report.get('total_estimated_hours_saved_per_week', 0):.1f}h",
        "",
        "PAIN POINTS",
        "-" * 40,
    ]

    for pp in report.get("identified_pain_points", []):
        lines.append(f"\n• {pp.get('title', '')}")
        lines.append(f"  {pp.get('description', '')}")
        lines.append(
            f"  Frequency: {pp.get('frequency', '')} | "
            f"Hours Wasted: {pp.get('estimated_hours_wasted_per_week', 0):.1f}h/week | "
            f"Potential: {pp.get('automation_potential_score', 0)}/10"
        )

    lines += ["", "AUTOMATION OPPORTUNITIES", "-" * 40]

    for i, opp in enumerate(report.get("automation_opportunities", []), 1):
        lines.append(f"\n{i}. {opp.get('title', '')}")
        lines.append(f"   Description: {opp.get('description', '')}")
        lines.append(f"   Trigger: {opp.get('trigger', '')}")
        lines.append(f"   Actions:")
        for action in opp.get("actions", []):
            lines.append(f"     - {action}")
        lines.append(
            f"   Saves: {opp.get('estimated_time_saved_hours_per_week', 0):.1f}h/week | "
            f"Complexity: {opp.get('complexity', '')} | "
            f"Platform: {opp.get('platform', '')}"
        )

    lines += ["", "ROADMAP", "-" * 40]
    for phase in report.get("automation_roadmap", []):
        lines.append(f"\n{phase.get('phase', '')}")
        lines.append(f"Timeline: {phase.get('timeline', '')}")
        lines.append(
            f"Total Savings: ~{phase.get('estimated_total_hours_saved_per_week', 0):.0f}h/week"
        )
        for a in phase.get("automations", []):
            lines.append(f"  - {a}")

    lines += ["", "=" * 60, "Generated by AI Automation Audit Agent", "=" * 60]

    return "\n".join(lines)



# ─────────────────────────────────────────────────────────────────────────────
# Main content
# ─────────────────────────────────────────────────────────────────────────────

# Page tabs
tab_analyze, tab_reports, tab_demo = st.tabs(
    ["🔍 New Analysis", "📋 Saved Reports", "🎬 Demo"]
)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1: New Analysis
# ─────────────────────────────────────────────────────────────────────────────

with tab_analyze:
    st.markdown('<div class="section-header">📤 Upload Workflow Documents</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_files = st.file_uploader(
            "Drag & drop your workflow documents",
            accept_multiple_files=True,
            type=["pdf", "txt", "docx", "csv", "md", "html"],
            help="Accepts SOPs, Loom transcripts, Notion exports, workflow descriptions, CSV logs",
        )

        company_context = st.text_area(
            "Company Context (optional but recommended)",
            placeholder=(
                "Example: We're a 20-person B2B SaaS company. "
                "We use HubSpot CRM, Slack, Google Sheets, and Gmail. "
                "Our sales team manually updates CRM after every call. "
                "New client onboarding takes 8 manual steps..."
            ),
            height=120,
        )

    with col2:
        st.markdown(
            """
            **Supported file types:**
            - 📄 PDF — SOPs, manuals
            - 📝 TXT/MD — Process docs
            - 📊 CSV — Operational logs
            - 📋 DOCX — Word documents
            - 🌐 HTML — Notion exports
            
            **Tips for better results:**
            - Include tool names (Slack, HubSpot)
            - Describe current manual steps
            - Mention team sizes
            - Include frequency info
            """
        )

    # Analyze button
    analyze_btn = st.button(
        "🔍 Run Automation Audit",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if not uploaded_files:
        st.info("👆 Upload at least one document to begin the analysis.")

    if analyze_btn and uploaded_files:
        with st.spinner("🤖 AI Automation Audit in progress..."):
            # Progress bar
            progress = st.progress(0)
            status_text = st.empty()

            status_text.text("📤 Uploading and parsing documents...")
            progress.progress(10)

            # Prepare multipart form data
            files_data = []
            for f in uploaded_files:
                files_data.append(
                    ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                )

            data = {
                "company_context": company_context,
                "platforms": ",".join(target_platforms),
                "reset_store": str(reset_store).lower(),
            }

            status_text.text("🔍 Detecting automation signals...")
            progress.progress(30)
            time.sleep(0.5)

            status_text.text("🧠 LLM workflow analysis running...")
            progress.progress(50)

            try:
                response = requests.post(
                    f"{api_url}/analyze",
                    files=files_data,
                    data=data,
                    timeout=120,
                )
                progress.progress(80)

                if response.status_code == 200:
                    status_text.text("📝 Building automation blueprints...")
                    progress.progress(95)
                    time.sleep(0.3)

                    report = response.json()
                    progress.progress(100)
                    status_text.text("✅ Analysis complete!")
                    time.sleep(0.5)
                    progress.empty()
                    status_text.empty()

                    # Store in session state
                    st.session_state["current_report"] = report
                    st.session_state["show_report"] = True

                else:
                    progress.empty()
                    status_text.empty()
                    st.error(
                        f"Analysis failed (HTTP {response.status_code}): "
                        f"{response.json().get('detail', 'Unknown error')}"
                    )

            except requests.exceptions.ConnectionError:
                progress.empty()
                status_text.empty()
                st.error("Cannot connect to API. Make sure `python main.py` is running.")

            except requests.exceptions.Timeout:
                progress.empty()
                status_text.empty()
                st.error("Analysis timed out. Try with fewer/smaller documents.")

            except Exception as e:
                progress.empty()
                status_text.empty()
                st.error(f"Unexpected error: {str(e)}")

    # Render report if available
    if st.session_state.get("show_report") and st.session_state.get("current_report"):
        _render_report(st.session_state["current_report"])


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2: Saved Reports
# ─────────────────────────────────────────────────────────────────────────────

with tab_reports:
    st.markdown('<div class="section-header">📋 Saved Reports</div>', unsafe_allow_html=True)

    col_refresh, _ = st.columns([1, 5])
    with col_refresh:
        if st.button("🔄 Refresh"):
            st.rerun()

    try:
        resp = requests.get(f"{api_url}/reports", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            reports = data.get("reports", [])

            if not reports:
                st.info("No saved reports yet. Run an analysis to generate your first report.")
            else:
                st.caption(f"{len(reports)} report(s) found")

                for r in reports:
                    with st.expander(
                        f"📊 {r['report_id'][:12]}... | "
                        f"{r.get('total_automations', 0)} automations | "
                        f"{r.get('total_hours_saved', 0):.1f}h/week saved | "
                        f"{r.get('generated_at', '')[:10]}"
                    ):
                        col_view, col_del = st.columns([4, 1])
                        with col_view:
                            if st.button("📖 View Full Report", key=f"view_{r['report_id']}"):
                                resp2 = requests.get(
                                    f"{api_url}/reports/{r['report_id']}", timeout=10
                                )
                                if resp2.status_code == 200:
                                    st.session_state["current_report"] = resp2.json()
                                    st.session_state["show_report"] = True

                        with col_del:
                            if st.button("🗑️ Delete", key=f"del_{r['report_id']}"):
                                requests.delete(
                                    f"{api_url}/reports/{r['report_id']}", timeout=5
                                )
                                st.rerun()

        else:
            st.error("Could not fetch reports from API.")
    except Exception as e:
        st.warning(f"Reports unavailable: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3: Demo
# ─────────────────────────────────────────────────────────────────────────────

with tab_demo:
    st.markdown('<div class="section-header">🎬 Demo Analysis</div>', unsafe_allow_html=True)

    st.markdown(
        """
        Run a demo analysis using the built-in **AcmeCorp sample SOP**.
        
        This example demonstrates:
        - Lead capture workflow analysis
        - Sales process automation opportunities
        - Client onboarding automation
        - Make.com blueprint generation
        
        No file upload needed — just click the button below.
        """
    )

    if st.button("🚀 Run Demo Analysis", type="primary", use_container_width=True):
        with st.spinner("Running demo analysis..."):
            try:
                resp = requests.get(f"{api_url}/demo", timeout=120)
                if resp.status_code == 200:
                    report = resp.json()
                    st.session_state["current_report"] = report
                    st.session_state["show_report"] = True
                    st.success("Demo analysis complete! See results below.")
                    _render_report(report)
                else:
                    st.error(f"Demo failed: {resp.json().get('detail', 'Unknown error')}")
            except Exception as e:
                st.error(f"Demo error: {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
# Report Rendering Function
# ─────────────────────────────────────────────────────────────────────────────