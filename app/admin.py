"""Developer Moderation Dashboard (Phase 7.2).

Dedicated developer application for reviewing user-submitted food label corrections.
Provides:
- Passkey authentication against environment secret (ADMIN_PASSWORD).
- Metrics tracking pending, approved, rejected, and expired submissions.
- Review cards displaying submitted images, AI predictions, and user corrections.
- Single-click approval that moves images to the curated dataset and records to the approved manifest.
- Double-confirmed rejection that permanently deletes the image while retaining metadata.
- Automated cleanup of expired pending submissions (> 60 days).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Optional

# Ensure project root is in sys.path for direct module execution
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from PIL import Image
import streamlit as st

from config.config import (
    FEEDBACK_APPROVED_DIR,
    FEEDBACK_APPROVED_IMAGES_DIR,
    FEEDBACK_APPROVED_MANIFEST,
    FEEDBACK_PENDING_DIR,
    FEEDBACK_PENDING_IMAGES_DIR,
    FEEDBACK_PENDING_REGISTRY,
    PENDING_SUBMISSION_MAX_AGE_DAYS,
    PROJECT_NAME,
)
from feedback.manager import (
    approve_submission,
    cleanup_expired_pending_submissions,
    get_submission_counts,
    get_submissions_by_status,
    reject_submission,
    verify_admin_password,
)


def render_developer_login() -> bool:
    """Render password prompt in sidebar and return authentication state."""
    st.sidebar.header("Developer Access")
    admin_pass = st.sidebar.text_input(
        "Enter Developer Passkey",
        type="password",
        help="Access key stored outside source code (env: ADMIN_PASSWORD).",
        key="admin_pass_input",
    )

    if not admin_pass:
        st.warning("🔒 Authentication required. Please enter the developer passkey in the sidebar.")
        return False

    if not verify_admin_password(admin_pass):
        st.error("❌ Invalid developer passkey. Access denied.")
        return False

    st.sidebar.success("🔓 Authenticated as Developer")
    return True


def render_metrics_header() -> None:
    """Display summary counts across all submission statuses."""
    counts = get_submission_counts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pending Review", counts["pending"])
    c2.metric("Curated & Approved", counts["approved"])
    c3.metric("Rejected (Deleted)", counts["rejected"])
    c4.metric("Expired (>60d)", counts.get("expired", 0))


def render_pending_submissions_tab() -> None:
    """Render queue of pending submissions awaiting review."""
    pending_items = get_submissions_by_status(status="pending")

    if not pending_items:
        st.info("No pending feedback submissions to review. All caught up!")
        return

    st.markdown(f"### Pending Submissions ({len(pending_items)})")

    for item in pending_items:
        sub_id = item["submission_id"]
        pred_cname = item["predicted_canonical_class"]
        pred_conf = item["predicted_confidence"] * 100.0
        user_cname = item["user_canonical_class"]
        timestamp = item.get("submission_timestamp", "N/A")

        with st.expander(
            f"Submission `{sub_id}` — User: {user_cname.replace('_', ' ').title()} (AI: {pred_cname.replace('_', ' ').title()})",
            expanded=True,
        ):
            col_img, col_meta = st.columns([1, 1])

            with col_img:
                img_path = FEEDBACK_PENDING_IMAGES_DIR / item["image_filename"]
                if img_path.exists():
                    try:
                        img = Image.open(img_path)
                        st.image(
                            img,
                            caption=f"Filename: {item['image_filename']}",
                            use_container_width=True,
                        )
                    except Exception as e:
                        st.error(f"Failed to display image: {e}")
                else:
                    st.warning("⚠️ Image file is missing from pending storage.")

            with col_meta:
                st.markdown(f"**Submission ID:** `{sub_id}`")
                st.markdown(f"**Timestamp:** {timestamp}")
                st.markdown(f"**Original AI Prediction:** `{pred_cname}` ({pred_conf:.1f}% confidence)")
                st.markdown(f"**User-Confirmed Label:** **`{user_cname}`**")
                st.markdown(f"**Anonymous Session:** `{item.get('client_session_id', 'N/A')}`")

                d_outcome = item.get("dinov2_outcome")
                d_sim = item.get("dinov2_similarity")
                if d_outcome:
                    sim_str = f" (Score: {d_sim:.4f})" if d_sim is not None else ""
                    st.markdown(f"**DINOv2 Verifier Outcome:** `{d_outcome}`{sim_str}")

                notes_key = f"notes_{sub_id}"
                review_notes = st.text_input(
                    "Review Notes (optional):",
                    key=notes_key,
                    placeholder="e.g. Verified chapati, crisp edges, correct label",
                )

                is_ref_eligible = st.checkbox(
                    "Mark as DINOv2 Reference Eligible",
                    value=False,
                    key=f"elig_{sub_id}",
                    help="Default is False. Check ONLY if this image is verified as a canonical reference exemplar.",
                )

                # Moderation buttons
                btn_col1, btn_col2 = st.columns(2)

                approve_btn = btn_col1.button(
                    "✅ Approve & Curate",
                    key=f"btn_approve_{sub_id}",
                    help="Moves image to curated training pool and appends to approved manifest.",
                )
                if approve_btn:
                    res = approve_submission(
                        sub_id,
                        review_notes=review_notes,
                        is_reference_eligible=is_ref_eligible,
                    )
                    if res["success"]:
                        st.success(res["message"])
                        st.rerun()
                    else:
                        st.error(res["message"])

                reject_btn = btn_col2.button(
                    "❌ Reject",
                    key=f"btn_reject_init_{sub_id}",
                    help="Requires confirmation before permanently deleting image.",
                )
                if reject_btn:
                    st.session_state[f"confirm_reject_{sub_id}"] = True

                # Double confirmation for rejection
                if st.session_state.get(f"confirm_reject_{sub_id}"):
                    st.error("⚠️ **Are you sure you want to reject and permanently delete this image?**")
                    st.caption("The image file will be permanently deleted. Metadata will be preserved with status 'rejected'.")

                    conf_col1, conf_col2 = st.columns(2)
                    if conf_col1.button("Yes, Permanently Delete", key=f"btn_reject_confirm_{sub_id}"):
                        res = reject_submission(
                            sub_id,
                            confirm_delete=True,
                            review_notes=review_notes,
                        )
                        st.session_state.pop(f"confirm_reject_{sub_id}", None)
                        if res["success"]:
                            st.info(res["message"])
                            st.rerun()
                        else:
                            st.error(res["message"])

                    if conf_col2.button("Cancel", key=f"btn_reject_cancel_{sub_id}"):
                        st.session_state.pop(f"confirm_reject_{sub_id}", None)
                        st.rerun()


def render_approved_manifest_tab() -> None:
    """Render curated dataset manifest and storage details."""
    st.markdown("### Approved & Curated Dataset Pool")
    st.info(
        "ℹ️ Images in this curated pool have been verified and approved by developers. "
        "They remain completely isolated from production training manifests and model weights."
    )

    if not FEEDBACK_APPROVED_MANIFEST.exists():
        st.caption("No approved images recorded in manifest yet.")
        return

    try:
        df = pd.read_csv(FEEDBACK_APPROVED_MANIFEST)
        if df.empty:
            st.caption("Approved manifest is empty.")
        else:
            st.dataframe(df, use_container_width=True)
            st.caption(f"Total curated images: {len(df)}")
    except Exception as e:
        st.error(f"Failed to read approved manifest: {e}")


def render_rejected_submissions_tab() -> None:
    """Render log of rejected submissions where images were permanently deleted."""
    st.markdown("### Rejected Submissions History")
    rejected = get_submissions_by_status(status="rejected")

    if not rejected:
        st.caption("No rejected submissions recorded.")
        return

    table_data = []
    for r in rejected:
        table_data.append({
            "Submission ID": r.get("submission_id"),
            "AI Prediction": r.get("predicted_canonical_class"),
            "User Label": r.get("user_canonical_class"),
            "Submitted At": r.get("submission_timestamp"),
            "Reviewed At": r.get("reviewed_at"),
            "Notes": r.get("review_notes", ""),
            "Image Deleted": "Yes" if r.get("image_deleted") else "No",
        })

    st.dataframe(pd.DataFrame(table_data), use_container_width=True)


def main() -> None:
    """Main execution function for Developer Moderation Dashboard."""
    st.set_page_config(
        page_title="Developer Moderation — FoodReg",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ Developer Moderation & Curated Data Dashboard")
    st.subheader(f"{PROJECT_NAME} — Feedback Review")

    # Developer authentication
    if not render_developer_login():
        st.stop()

    # Sidebar Maintenance Tools
    st.sidebar.divider()
    st.sidebar.markdown("### 🧹 Maintenance Tools")
    if st.sidebar.button(f"Clean Up Expired Submissions (>{PENDING_SUBMISSION_MAX_AGE_DAYS}d)"):
        clean_res = cleanup_expired_pending_submissions(max_age_days=PENDING_SUBMISSION_MAX_AGE_DAYS)
        st.sidebar.info(clean_res["message"])
        st.rerun()

    # Metrics
    render_metrics_header()
    st.divider()

    # Tabs
    tab1, tab2, tab3 = st.tabs([
        "📥 Pending Review",
        "✅ Curated Approved Manifest",
        "❌ Rejected History",
    ])

    with tab1:
        render_pending_submissions_tab()

    with tab2:
        render_approved_manifest_tab()

    with tab3:
        render_rejected_submissions_tab()


if __name__ == "__main__":
    main()

