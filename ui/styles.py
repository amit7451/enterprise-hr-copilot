"""Apple-inspired minimal design system for Enterprise HR Copilot."""
from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import streamlit as st

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"

APPLE_CSS = """
<style>
/* ---- Typography & Base Canvas ---- */
:root {
    --apple-bg: #FBFBFD;
    --apple-surface: #FFFFFF;
    --apple-surface-alt: #F5F5F7;
    --apple-ink: #1D1D1F;
    --apple-ink-secondary: #6E6E73;
    --apple-ink-tertiary: #86868B;
    --apple-blue: #0071E3;
    --apple-blue-hover: #0077ED;
    --apple-border: rgba(0, 0, 0, 0.08);
    --apple-border-strong: rgba(0, 0, 0, 0.14);
    --apple-shadow-sm: 0 2px 10px rgba(0, 0, 0, 0.03);
    --apple-shadow-md: 0 10px 30px rgba(0, 0, 0, 0.05);
    --apple-radius-lg: 20px;
    --apple-radius-md: 14px;
    --apple-radius-pill: 980px;
}

html, body, [class*="css"], .stApp {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
                 "Helvetica Neue", Arial, sans-serif !important;
    color: var(--apple-ink);
    background-color: var(--apple-bg);
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

/* Hide Streamlit chrome clutter while keeping sidebar toggle accessible */
#MainMenu, footer, [data-testid="stDecoration"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: rgba(251, 251, 253, 0.72) !important;
    backdrop-filter: saturate(180%) blur(20px);
    -webkit-backdrop-filter: saturate(180%) blur(20px);
    border-bottom: 1px solid rgba(0, 0, 0, 0.04);
}

/* Spacious, centered website-style main container */
.block-container {
    max-width: 1080px !important;
    padding-top: 2.5rem !important;
    padding-bottom: 4rem !important;
}

/* ---- Headings ---- */
h1, h2, h3, [data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {
    font-weight: 600 !important;
    letter-spacing: -0.028em !important;
    color: var(--apple-ink) !important;
}

h1, [data-testid="stHeading"] h1 {
    font-size: 2.25rem !important;
    line-height: 1.12 !important;
    margin-bottom: 0.25rem !important;
}

h2, h3, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {
    font-size: 1.35rem !important;
    line-height: 1.25 !important;
    letter-spacing: -0.02em !important;
}

[data-testid="stCaptionContainer"] p {
    color: var(--apple-ink-secondary) !important;
    font-size: 0.92rem !important;
    line-height: 1.45 !important;
}

/* ---- Sidebar (Frosted Navigation Rail) ---- */
section[data-testid="stSidebar"] {
    background-color: var(--apple-surface-alt) !important;
    border-right: 1px solid var(--apple-border) !important;
}

section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

/* Pill navigation for sidebar radio */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 4px;
    margin: 0.75rem 0 1.25rem 0;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border-radius: 10px;
    padding: 0.55rem 0.85rem !important;
    margin: 0 !important;
    transition: background-color 0.16s ease, box-shadow 0.16s ease;
    border: 1px solid transparent;
    cursor: pointer;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255, 255, 255, 0.7);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: var(--apple-surface) !important;
    border: 1px solid var(--apple-border) !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    color: var(--apple-ink) !important;
}

/* ---- Cards, Forms & Containers ---- */
[data-testid="stForm"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
    background: var(--apple-surface);
    border: 1px solid var(--apple-border) !important;
    border-radius: var(--apple-radius-lg) !important;
    padding: 1.25rem 1.4rem !important;
    box-shadow: var(--apple-shadow-sm);
    transition: box-shadow 0.2s ease, border-color 0.2s ease;
}

[data-testid="stForm"] {
    padding: 1.75rem 1.75rem 1.5rem 1.75rem !important;
    box-shadow: var(--apple-shadow-md);
}

/* ---- Bento Metrics ---- */
[data-testid="stMetric"] {
    background: var(--apple-surface);
    border: 1px solid var(--apple-border);
    border-radius: var(--apple-radius-lg);
    padding: 1.15rem 1.3rem !important;
    box-shadow: var(--apple-shadow-sm);
}

[data-testid="stMetricLabel"] p {
    color: var(--apple-ink-secondary) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    letter-spacing: -0.01em;
}

[data-testid="stMetricValue"] {
    color: var(--apple-ink) !important;
    font-size: 2rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.03em !important;
}

/* ---- Inputs & Selectboxes ---- */
[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] > div > div {
    background-color: var(--apple-bg) !important;
    border: 1px solid var(--apple-border-strong) !important;
    border-radius: 12px !important;
    font-size: 0.95rem !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

[data-testid="stTextInput"] input:focus {
    border-color: var(--apple-blue) !important;
    box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.16) !important;
    background-color: var(--apple-surface) !important;
}

/* ---- Buttons ---- */
.stButton > button,
[data-testid="stFormSubmitButton"] > button {
    border-radius: var(--apple-radius-pill) !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    letter-spacing: -0.01em !important;
    padding: 0.52rem 1.15rem !important;
    border: 1px solid var(--apple-border-strong) !important;
    background-color: var(--apple-surface) !important;
    color: var(--apple-ink) !important;
    transition: all 0.16s ease !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
}

.stButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background-color: var(--apple-surface-alt) !important;
    border-color: rgba(0, 0, 0, 0.22) !important;
    transform: translateY(-0.5px);
}

.stButton > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button[kind="primary"] {
    background-color: var(--apple-blue) !important;
    border-color: var(--apple-blue) !important;
    color: #FFFFFF !important;
    box-shadow: 0 2px 8px rgba(0, 113, 227, 0.25);
}

.stButton > button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
    background-color: var(--apple-blue-hover) !important;
    border-color: var(--apple-blue-hover) !important;
}

section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    border-radius: 10px !important;
    justify-content: flex-start;
    padding: 0.48rem 0.85rem !important;
}

/* ---- Chat Bubbles & Input ---- */
[data-testid="stChatMessage"] {
    background: var(--apple-surface) !important;
    border: 1px solid var(--apple-border) !important;
    border-radius: 18px !important;
    padding: 1rem 1.2rem !important;
    margin-bottom: 0.75rem !important;
    box-shadow: var(--apple-shadow-sm);
}

[data-testid="stChatInput"] {
    border-radius: 22px !important;
    border: 1px solid var(--apple-border-strong) !important;
    background: var(--apple-surface) !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05) !important;
}

/* ---- Dataframes & Expanders ---- */
[data-testid="stDataFrame"],
[data-testid="stExpander"] {
    background: var(--apple-surface);
    border: 1px solid var(--apple-border) !important;
    border-radius: var(--apple-radius-md) !important;
    overflow: hidden;
    box-shadow: var(--apple-shadow-sm);
}

[data-testid="stFileUploader"] section {
    background: var(--apple-surface) !important;
    border: 1.5px dashed rgba(0, 0, 0, 0.16) !important;
    border-radius: 16px !important;
}

/* ---- Alerts ---- */
[data-testid="stAlert"] {
    border-radius: 14px !important;
    border: 1px solid var(--apple-border) !important;
}

/* ---- Custom HTML Components ---- */
.apple-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--apple-blue);
    margin-bottom: 0.35rem;
}

.apple-hero-sub {
    font-size: 1.05rem;
    color: var(--apple-ink-secondary);
    line-height: 1.5;
    margin-bottom: 1.5rem;
}

.apple-profile-card {
    display: flex;
    align-items: center;
    gap: 11px;
    background: var(--apple-surface);
    border: 1px solid var(--apple-border);
    border-radius: 14px;
    padding: 10px 12px;
    margin-bottom: 1rem;
    box-shadow: var(--apple-shadow-sm);
}

.apple-avatar {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: linear-gradient(135deg, #0071E3 0%, #34AADC 100%);
    color: #FFFFFF;
    font-weight: 600;
    font-size: 0.85rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    letter-spacing: 0.02em;
}

.apple-profile-name {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--apple-ink);
    line-height: 1.25;
}

.apple-profile-meta {
    font-size: 0.76rem;
    color: var(--apple-ink-secondary);
}

.apple-balance-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin: 0.4rem 0 0.35rem 0;
}

.apple-balance-item {
    background: var(--apple-surface);
    border: 1px solid var(--apple-border);
    border-radius: 12px;
    padding: 9px 11px;
}

.apple-balance-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.82rem;
    margin-bottom: 5px;
}

.apple-balance-type {
    font-weight: 600;
    color: var(--apple-ink);
}

.apple-balance-nums {
    color: var(--apple-ink-secondary);
    font-variant-numeric: tabular-nums;
}

.apple-balance-bar {
    width: 100%;
    height: 4px;
    background: #E8E8ED;
    border-radius: 999px;
    overflow: hidden;
}

.apple-balance-fill {
    height: 100%;
    background: var(--apple-blue);
    border-radius: 999px;
}

.apple-section-head {
    margin: 0.25rem 0 1rem 0;
}

.apple-section-title {
    font-size: 1.3rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--apple-ink);
    margin: 0;
}

.apple-section-desc {
    font-size: 0.9rem;
    color: var(--apple-ink-secondary);
    margin-top: 2px;
}

.apple-badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 980px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: -0.01em;
}

.apple-badge-pending { background: #FFF4E5; color: #9A5B00; }
.apple-badge-approved, .apple-badge-resolved, .apple-badge-completed { background: #E7F7EE; color: #166534; }
.apple-badge-rejected { background: #FDECEC; color: #B42318; }
.apple-badge-open, .apple-badge-in-progress, .apple-badge-confirmed-policy { background: #EAF2FF; color: #005BB5; }
.apple-badge-closed, .apple-badge-suggested, .apple-badge-web-fallback { background: #F0F0F5; color: #52525B; }

.apple-logo-wrap {
    display: flex;
    align-items: center;
    margin-bottom: 0.75rem;
}

.apple-logo-wrap.centered {
    justify-content: center;
    margin-bottom: 0.9rem;
}

.apple-logo-img {
    height: auto;
    display: block;
    mix-blend-mode: multiply;
}
</style>
"""


@lru_cache(maxsize=1)
def _logo_data_uri() -> str | None:
    if not LOGO_PATH.is_file():
        return None
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_logo(width: int = 124, centered: bool = False) -> None:
    """Render the HRPilot brand logo seamlessly over light surfaces."""
    uri = _logo_data_uri()
    if not uri:
        return
    cls = "apple-logo-wrap centered" if centered else "apple-logo-wrap"
    st.markdown(
        f'<div class="{cls}"><img class="apple-logo-img" src="{uri}" alt="HRPilot" style="width:{width}px;" /></div>',
        unsafe_allow_html=True,
    )


def inject_apple_styles() -> None:
    """Inject the Apple-minimal CSS design system once per render."""
    st.markdown(APPLE_CSS, unsafe_allow_html=True)


def render_profile_card(full_name: str, role_label: str, employee_id: str) -> None:
    """Render a minimal user profile badge in the sidebar."""
    parts = [p for p in full_name.strip().split() if p]
    initials = "".join(p[0].upper() for p in parts[:2]) or "U"
    card_html = (
        '<div class="apple-profile-card">'
        f'<div class="apple-avatar">{html.escape(initials)}</div>'
        "<div>"
        f'<div class="apple-profile-name">{html.escape(full_name)}</div>'
        f'<div class="apple-profile-meta">{html.escape(role_label)} · {html.escape(employee_id)}</div>'
        "</div>"
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_balance_cards(balances: list[dict]) -> None:
    """Render compact Apple-style leave balance progress cards in the sidebar."""
    items = []
    for b in balances:
        total = float(b.get("total") or 0)
        avail = float(b.get("available") or 0)
        pct = max(0.0, min(100.0, (avail / total * 100.0) if total > 0 else 0.0))
        items.append(
            '<div class="apple-balance-item">'
            '<div class="apple-balance-row">'
            f'<span class="apple-balance-type">{html.escape(str(b["leave_type"]))}</span>'
            f'<span class="apple-balance-nums">{avail:g} / {total:g} days</span>'
            "</div>"
            '<div class="apple-balance-bar">'
            f'<div class="apple-balance-fill" style="width:{pct:.0f}%"></div>'
            "</div>"
            "</div>"
        )
    st.markdown(f'<div class="apple-balance-list">{"".join(items)}</div>', unsafe_allow_html=True)


def status_badge(status: str) -> str:
    """Return an HTML status pill for cards."""
    slug = status.strip().lower().replace(" ", "-")
    return f'<span class="apple-badge apple-badge-{html.escape(slug)}">{html.escape(status)}</span>'
