"""HR Admin interface: dashboard, documents, leave requests, tickets, assistant."""
from __future__ import annotations

import streamlit as st

from authentication.permissions import PermissionDenied
from database.constants import ACCESS_ALL, ACCESS_HR_ONLY, LEAVE_STATUSES, TICKET_STATUSES
from rag.ingestion import IngestionError, ingest_document
from tools import admin_tools
from tools.validation import ValidationError
from ui.chat import render_chat
from ui.components import flash, pretty_status_rows, reset_conversation, show_flash, sign_out
from ui.services import Services, load_sample_documents
from ui.styles import render_logo, render_profile_card, status_badge

PAGES = ("Dashboard", "Policy Documents", "Leave Requests", "HR Tickets", "HR Assistant")
ACCESS_LABELS = {ACCESS_ALL: "All employees", ACCESS_HR_ONLY: "HR only"}


def _sidebar(user: dict) -> str:
    with st.sidebar:
        render_logo(width=116, centered=False)
        render_profile_card(user["full_name"], "HR Admin", user["employee_id"])
        page = st.radio("Navigate", PAGES, label_visibility="collapsed")
        st.divider()
        if st.button("New conversation"):
            reset_conversation()
            st.rerun()
        if st.button("Sign out"):
            sign_out()
    return page


def _dashboard(services: Services, user: dict) -> None:
    st.markdown(
        '<div class="apple-section-head">'
        '<div class="apple-section-title">Overview</div>'
        '<div class="apple-section-desc">Live headcount, pending approvals, tickets, and indexed policies.</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    counts = admin_tools.dashboard_counts(user)
    cols = st.columns(4)
    cols[0].metric("Total employees", counts["employees"])
    cols[1].metric("Pending leave requests", counts["pending_leaves"])
    cols[2].metric("Total HR tickets", counts["tickets"])
    cols[3].metric("Uploaded HR documents", services.store.count_documents())

    st.markdown(
        '<div class="apple-section-head" style="margin-top:1.75rem;">'
        '<div class="apple-section-title">Awaiting your decision</div>'
        '<div class="apple-section-desc">Leave requests currently pending review.</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    pending = admin_tools.list_all_leave_requests(user, "Pending")
    if pending:
        st.dataframe(
            pretty_status_rows(pending, {"ref": "Request", "full_name": "Employee", "leave_type": "Type",
                                         "start_date": "From", "end_date": "To", "days": "Days"}),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.success("No pending leave requests.")

    st.markdown(
        '<div class="apple-section-head" style="margin-top:1.75rem;">'
        '<div class="apple-section-title">Employee leave balances</div>'
        '<div class="apple-section-desc">Remaining working days across all employees (pending requests are reserved).</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    balances = admin_tools.list_all_leave_balances(user)
    if balances:
        st.dataframe(
            pretty_status_rows(
                balances,
                {
                    "full_name": "Employee",
                    "employee_id": "ID",
                    "leave_type": "Type",
                    "total_days": "Total",
                    "used_days": "Used",
                    "pending_days": "Pending",
                    "available_days": "Available",
                },
            ),
            hide_index=True,
            use_container_width=True,
        )


def _documents(services: Services) -> None:
    st.markdown(
        '<div class="apple-section-head">'
        '<div class="apple-section-title">Policy documents</div>'
        '<div class="apple-section-desc">Manage the knowledge base used for grounded policy answers.</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    settings = services.settings
    if services.kb_error:
        st.warning(services.kb_error)

    docs = services.store.list_documents()
    if docs:
        st.dataframe(
            [{"Document": d["source"], "Visible to": ACCESS_LABELS.get(d["access_level"], d["access_level"]),
              "Pages": d["pages"] or "-", "Chunks": d["chunks"]} for d in docs],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No documents are indexed yet. Upload a policy below, or load the bundled samples.")
        if st.button("Load bundled sample documents"):
            try:
                with st.spinner("Indexing sample documents..."):
                    count = load_sample_documents(services.store, settings)
                flash(f"Indexed {count} sample documents.")
            except Exception as exc:
                flash(f"Could not index the sample documents: {exc}", "error")
            st.rerun()

    st.markdown(
        '<div class="apple-section-head" style="margin-top:1.75rem;">'
        '<div class="apple-section-title">Upload new documents</div>'
        '<div class="apple-section-desc">Re-uploading a file with the same name replaces the earlier version.</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        uploader_key = f"uploader_{st.session_state.get('uploader_n', 0)}"
        files = st.file_uploader("PDF or TXT policy files", type=["pdf", "txt"], accept_multiple_files=True, key=uploader_key)
        access = st.selectbox("Who may retrieve these documents?", list(ACCESS_LABELS), format_func=ACCESS_LABELS.get)

        if st.button("Index documents", type="primary", disabled=not files):
            ok = 0
            with st.spinner("Extracting, embedding and storing..."):
                for uploaded in files:
                    try:
                        result = ingest_document(
                            services.store, uploaded.name, uploaded.getvalue(), access,
                            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap,
                            max_bytes=settings.max_upload_mb * 1024 * 1024,
                        )
                        ok += 1
                        note = f" ({result.chunks_skipped} suspicious chunk(s) skipped)" if result.chunks_skipped else ""
                        flash(f"Indexed {result.source}: {result.chunks_indexed} chunks{note}")
                    except IngestionError as exc:
                        flash(f"{uploaded.name}: {exc}", "error")
                    except Exception as exc:
                        flash(f"{uploaded.name}: unexpected error ({type(exc).__name__}). Check the logs.", "error")
            if ok:
                st.session_state["uploader_n"] = st.session_state.get("uploader_n", 0) + 1
            st.rerun()


def _leave_requests(user: dict) -> None:
    st.markdown(
        '<div class="apple-section-head">'
        '<div class="apple-section-title">Leave requests</div>'
        '<div class="apple-section-desc">Review employee requests and approve or reject leave.</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    choice = st.selectbox("Show", ["Pending", *[s for s in LEAVE_STATUSES if s != "Pending"], "All"])
    rows = admin_tools.list_all_leave_requests(user, None if choice == "All" else choice)
    if not rows:
        st.info(f"No {choice.lower()} leave requests.")
    for row in rows:
        with st.container(border=True):
            left, right = st.columns([4, 2])
            left.markdown(
                f"**{row['ref']}** · {row['full_name']} ({row['employee_id']}) · {row['leave_type']} · "
                f"{row['start_date']} → {row['end_date']} · {row['days']:g} day(s)"
            )
            left.caption(f"Reason: {row['reason']}")
            right.markdown(status_badge(row["status"]), unsafe_allow_html=True)
            if row["status"] == "Pending":
                approve_col, reject_col = right.columns(2)
                for label, decision, column, btn_type in (
                    ("Approve", "Approved", approve_col, "primary"),
                    ("Reject", "Rejected", reject_col, "secondary"),
                ):
                    if column.button(label, key=f"{decision}_{row['id']}", type=btn_type, use_container_width=True):
                        try:
                            flash(admin_tools.decide_leave_request(user, row["id"], decision))
                        except (ValidationError, PermissionDenied) as exc:
                            flash(str(exc), "error")
                        st.rerun()
            elif row.get("decided_by"):
                right.caption(f"Decided by {row['decided_by']}")


def _tickets(user: dict) -> None:
    st.markdown(
        '<div class="apple-section-head">'
        '<div class="apple-section-title">HR tickets</div>'
        '<div class="apple-section-desc">Update ticket statuses as issues are triaged and resolved.</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    choice = st.selectbox("Show", ["All", *TICKET_STATUSES])
    rows = admin_tools.list_all_tickets(user, None if choice == "All" else choice)
    if not rows:
        st.info("No tickets found.")
    for row in rows:
        with st.container(border=True):
            left, right = st.columns([4, 2])
            left.markdown(f"**{row['ref']}** · {row['full_name']} ({row['employee_id']}) · {row['category']}")
            left.write(row["description"])
            left.caption(f"Created {row['created_at']} UTC · Updated {row['updated_at']} UTC")
            right.markdown(status_badge(row["status"]), unsafe_allow_html=True)
            new_status = right.selectbox(
                "Status", TICKET_STATUSES, index=TICKET_STATUSES.index(row["status"]), key=f"status_{row['id']}"
            )
            if right.button("Update status", key=f"update_{row['id']}", disabled=new_status == row["status"], use_container_width=True):
                try:
                    flash(admin_tools.set_ticket_status(user, row["id"], new_status))
                except (ValidationError, PermissionDenied) as exc:
                    flash(str(exc), "error")
                st.rerun()


def render_admin(services: Services) -> None:
    user = st.session_state["user"]
    page = _sidebar(user)
    st.markdown('<div class="apple-eyebrow">Administration</div>', unsafe_allow_html=True)
    st.title("HR Copilot · Admin")
    show_flash()
    try:
        if page == "Dashboard":
            _dashboard(services, user)
        elif page == "Policy Documents":
            _documents(services)
        elif page == "Leave Requests":
            _leave_requests(user)
        elif page == "HR Tickets":
            _tickets(user)
        else:
            render_chat(services, user)
    except PermissionDenied as exc:
        st.error(str(exc))
