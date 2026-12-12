"""Enterprise HR Copilot - Streamlit entry point.   Run with:  streamlit run app.py"""
from pathlib import Path

import streamlit as st

_LOGO = Path(__file__).resolve().parent / "ui" / "assets" / "logo.png"
st.set_page_config(
    page_title="Enterprise HR Copilot",
    page_icon=str(_LOGO) if _LOGO.is_file() else "✦",
    layout="wide",
)

from database.constants import ROLE_HR_ADMIN  # noqa: E402
from ui.admin import render_admin  # noqa: E402
from ui.components import show_flash  # noqa: E402
from ui.employee import render_employee  # noqa: E402
from ui.login import render_login  # noqa: E402
from ui.services import get_services  # noqa: E402
from ui.styles import inject_apple_styles  # noqa: E402

inject_apple_styles()
services = get_services()

if "user" not in st.session_state:
    render_login()
elif st.session_state["user"]["role"] == ROLE_HR_ADMIN:
    render_admin(services)
else:
    show_flash()
    render_employee(services)
