"""Feedback management and developer moderation foundation (Phase 7.2).

Provides:
- User-consented feedback submission storage with EXIF stripping and duplicate prevention.
- Temporary pending feedback queue isolation.
- Developer moderation operations (Approve with curated dataset movement, Reject with double-confirmation permanent deletion).
- 60-day automatic pending submission cleanup.
- Developer authentication check against external secrets.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

from PIL import Image

from config.config import (
    FEEDBACK_APPROVED_DIR,
    FEEDBACK_APPROVED_IMAGES_DIR,
    FEEDBACK_APPROVED_MANIFEST,
    FEEDBACK_DIR,
    FEEDBACK_PENDING_DIR,
    FEEDBACK_PENDING_IMAGES_DIR,
    FEEDBACK_PENDING_REGISTRY,
    MAX_FEEDBACK_IMAGE_DIMENSION,
    MAX_FEEDBACK_IMAGE_SIZE_BYTES,
    PENDING_SUBMISSION_MAX_AGE_DAYS,
    PROJECT_ROOT,
)

APPROVED_MANIFEST_COLUMNS = [
    "submission_id",
    "image_filename",
    "approved_image_path",
    "user_canonical_class",
    "predicted_canonical_class",
    "predicted_confidence",
    "image_sha256",
    "submitted_at",
    "approved_at",
    "review_notes",
    "is_reference_eligible",
]


def verify_admin_password(password: str) -> bool:
    """Verify developer moderation password against environment secret.

    Parameters
    ----------
    password : str
        Candidate password entered by the developer.

    Returns
    -------
    bool
        True if password matches, False otherwise.
    """
    if not isinstance(password, str) or not password:
        return False
    expected = os.environ.get("ADMIN_PASSWORD", "")
    if not expected:
        return False
    return hmac.compare_digest(password.encode("utf-8"), expected.encode("utf-8"))


def strip_exif_and_normalize_image(
    image_input: Union[Image.Image, bytes, io.BytesIO],
) -> Tuple[Image.Image, bytes, str]:
    """Validate image, strip all EXIF metadata, enforce dimension/size caps, and compute SHA-256.

    Parameters
    ----------
    image_input : Union[Image.Image, bytes, io.BytesIO]
        Input image object or raw bytes.

    Returns
    -------
    Tuple[Image.Image, bytes, str]
        Cleaned PIL Image, stripped JPEG bytes, and hex SHA-256 hash.
    """
    if isinstance(image_input, bytes):
        img = Image.open(io.BytesIO(image_input))
    elif isinstance(image_input, io.BytesIO):
        img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input).__name__}")

    # Convert to RGB mode and discard all metadata/EXIF dictionaries
    if img.mode != "RGB":
        rgb_img = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            rgb_img.paste(rgba, mask=rgba.split()[3])
        else:
            rgb_img.paste(img.convert("RGB"))
        img = rgb_img
    else:
        clean_img = Image.new("RGB", img.size)
        clean_img.paste(img)
        img = clean_img

    # Enforce dimension bounds while preserving aspect ratio
    if max(img.size) > MAX_FEEDBACK_IMAGE_DIMENSION:
        img.thumbnail(
            (MAX_FEEDBACK_IMAGE_DIMENSION, MAX_FEEDBACK_IMAGE_DIMENSION),
            Image.Resampling.LANCZOS,
        )

    # Encode to clean JPEG bytes without EXIF
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    clean_bytes = buf.getvalue()

    if len(clean_bytes) > MAX_FEEDBACK_IMAGE_SIZE_BYTES:
        raise ValueError(
            f"Image file size ({len(clean_bytes)} bytes) exceeds maximum limit of "
            f"{MAX_FEEDBACK_IMAGE_SIZE_BYTES} bytes."
        )

    sha256_hash = hashlib.sha256(clean_bytes).hexdigest()
    return img, clean_bytes, sha256_hash


def load_pending_registry(
    registry_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Load the pending submissions registry JSON file.

    Parameters
    ----------
    registry_path : Optional[Path]
        Custom path to registry file (default: config.FEEDBACK_PENDING_REGISTRY).

    Returns
    -------
    List[Dict[str, Any]]
        List of all recorded submissions.
    """
    path = Path(registry_path) if registry_path is not None else FEEDBACK_PENDING_REGISTRY
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_pending_registry(
    submissions: List[Dict[str, Any]],
    registry_path: Optional[Path] = None,
) -> None:
    """Save the submissions list to the registry JSON file atomically.

    Parameters
    ----------
    submissions : List[Dict[str, Any]]
        List of submission records to persist.
    registry_path : Optional[Path]
        Custom path to registry file (default: config.FEEDBACK_PENDING_REGISTRY).
    """
    path = Path(registry_path) if registry_path is not None else FEEDBACK_PENDING_REGISTRY
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(submissions, f, indent=2)
    temp_path.replace(path)


def submit_feedback(
    image_input: Union[Image.Image, bytes, io.BytesIO],
    predicted_canonical_class: str,
    predicted_confidence: float,
    user_canonical_class: str,
    client_session_id: Optional[str] = None,
    consent_given: bool = False,
    dinov2_similarity: Optional[float] = None,
    dinov2_outcome: Optional[str] = None,
    registry_path: Optional[Path] = None,
    images_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Submit a corrected food image for developer review with consent verification.

    Parameters
    ----------
    image_input : Union[Image.Image, bytes, io.BytesIO]
        The food image being submitted.
    predicted_canonical_class : str
        The original AI-predicted class.
    predicted_confidence : float
        The original AI prediction confidence (0.0 to 1.0).
    user_canonical_class : str
        The user-confirmed correct class.
    client_session_id : Optional[str]
        Anonymous session identifier (no personal data).
    consent_given : bool
        Whether the user explicitly consented to feedback submission.
    dinov2_similarity : Optional[float]
        Optional second-stage DINOv2 cosine similarity score.
    dinov2_outcome : Optional[str]
        Optional second-stage DINOv2 verification outcome.
    registry_path : Optional[Path]
        Custom path for pending registry JSON.
    images_dir : Optional[Path]
        Custom directory for pending images.

    Returns
    -------
    Dict[str, Any]
        Submission result dictionary containing success status, message, and metadata.
    """
    if not consent_given:
        return {
            "success": False,
            "status": "no_consent",
            "message": "Feedback submission requires explicit user consent.",
        }

    # Normalize image and strip EXIF
    try:
        clean_img, clean_bytes, img_hash = strip_exif_and_normalize_image(image_input)
    except Exception as e:
        return {
            "success": False,
            "status": "invalid_image",
            "message": f"Image validation failed: {e}",
        }

    # Check for duplicate submissions
    reg_path = Path(registry_path) if registry_path is not None else FEEDBACK_PENDING_REGISTRY
    submissions = load_pending_registry(reg_path)

    for item in submissions:
        if (
            item.get("status") == "pending"
            and item.get("image_sha256") == img_hash
            and item.get("user_canonical_class") == user_canonical_class
        ):
            return {
                "success": False,
                "status": "duplicate",
                "submission_id": item.get("submission_id"),
                "message": "Feedback for this image and food label has already been submitted.",
            }

    # Generate unique submission identifier and internal filename
    sub_id = f"sub_{uuid.uuid4().hex[:12]}"
    filename = f"{sub_id}.jpg"

    # Save clean image file
    target_img_dir = (
        Path(images_dir) if images_dir is not None else FEEDBACK_PENDING_IMAGES_DIR
    )
    target_img_dir.mkdir(parents=True, exist_ok=True)
    img_dest = target_img_dir / filename

    with open(img_dest, "wb") as f:
        f.write(clean_bytes)

    session_id = client_session_id or f"anon_{uuid.uuid4().hex[:8]}"

    record = {
        "submission_id": sub_id,
        "image_filename": filename,
        "image_sha256": img_hash,
        "predicted_canonical_class": predicted_canonical_class,
        "predicted_confidence": float(round(predicted_confidence, 4)),
        "user_canonical_class": user_canonical_class,
        "submission_timestamp": datetime.now().isoformat(),
        "status": "pending",
        "client_session_id": session_id,
        "reviewed_at": None,
        "review_decision": None,
        "review_notes": "",
        "dinov2_similarity": (
            float(round(dinov2_similarity, 4)) if dinov2_similarity is not None else None
        ),
        "dinov2_outcome": dinov2_outcome,
    }

    submissions.append(record)
    save_pending_registry(submissions, reg_path)

    return {
        "success": True,
        "status": "pending",
        "submission_id": sub_id,
        "message": "Feedback submitted successfully. Thank you for helping improve AI food recognition!",
        "record": record,
    }


def get_submission_counts(
    registry_path: Optional[Path] = None,
) -> Dict[str, int]:
    """Retrieve submission counts broken down by status."""
    submissions = load_pending_registry(registry_path)
    counts = {"pending": 0, "approved": 0, "rejected": 0, "expired": 0, "total": len(submissions)}
    for s in submissions:
        status = s.get("status", "unknown")
        if status in counts:
            counts[status] += 1
        else:
            counts[status] = 1
    return counts


def get_submissions_by_status(
    status: Optional[str] = "pending",
    registry_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieve submissions matching the specified status, or all if status is None."""
    submissions = load_pending_registry(registry_path)
    if status is None:
        return submissions
    return [s for s in submissions if s.get("status") == status]


def approve_submission(
    submission_id: str,
    review_notes: str = "",
    is_reference_eligible: bool = False,
    registry_path: Optional[Path] = None,
    pending_images_dir: Optional[Path] = None,
    approved_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Approve a pending submission and move the image to curated dataset storage.

    Parameters
    ----------
    submission_id : str
        ID of the submission to approve.
    review_notes : str
        Optional developer review comments.
    is_reference_eligible : bool
        Whether this image is vetted and eligible to serve as a reference exemplar.
        Defaults to False.
    registry_path : Optional[Path]
        Custom registry path.
    pending_images_dir : Optional[Path]
        Custom pending images directory.
    approved_dir : Optional[Path]
        Custom approved directory (images stored under <approved_dir>/images/<class>/).
    manifest_path : Optional[Path]
        Custom approved manifest CSV path.

    Returns
    -------
    Dict[str, Any]
        Approval result dictionary.
    """
    reg_path = Path(registry_path) if registry_path is not None else FEEDBACK_PENDING_REGISTRY
    submissions = load_pending_registry(reg_path)

    target_idx = None
    for idx, s in enumerate(submissions):
        if s.get("submission_id") == submission_id:
            target_idx = idx
            break

    if target_idx is None:
        return {"success": False, "message": f"Submission '{submission_id}' not found."}

    record = submissions[target_idx]
    if record.get("status") != "pending":
        return {
            "success": False,
            "message": f"Submission status is '{record.get('status')}'. Only pending submissions can be approved.",
        }

    # Resolve pending image path
    p_img_dir = (
        Path(pending_images_dir) if pending_images_dir is not None else FEEDBACK_PENDING_IMAGES_DIR
    )
    src_img_path = p_img_dir / record["image_filename"]
    if not src_img_path.exists():
        return {
            "success": False,
            "message": f"Pending image file not found at {src_img_path}.",
        }

    # Destination in curated directory: <approved_images_dir>/<user_canonical_class>/<filename>
    app_base = Path(approved_dir) if approved_dir is not None else FEEDBACK_APPROVED_DIR
    dest_dir = app_base / "images" / record["user_canonical_class"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_img_path = dest_dir / record["image_filename"]

    # Move image from pending to curated storage
    shutil.move(str(src_img_path), str(dest_img_path))

    # Update metadata
    approval_ts = datetime.now().isoformat()
    record["status"] = "approved"
    record["reviewed_at"] = approval_ts
    record["review_decision"] = "approved"
    record["review_notes"] = review_notes.strip()
    record["is_reference_eligible"] = bool(is_reference_eligible)
    try:
        record["approved_image_path"] = str(dest_img_path.relative_to(PROJECT_ROOT))
    except ValueError:
        record["approved_image_path"] = str(dest_img_path)

    submissions[target_idx] = record
    save_pending_registry(submissions, reg_path)

    # Append to approved manifest CSV
    m_path = Path(manifest_path) if manifest_path is not None else FEEDBACK_APPROVED_MANIFEST
    m_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = m_path.exists()
    with open(m_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=APPROVED_MANIFEST_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "submission_id": record["submission_id"],
            "image_filename": record["image_filename"],
            "approved_image_path": record["approved_image_path"],
            "user_canonical_class": record["user_canonical_class"],
            "predicted_canonical_class": record["predicted_canonical_class"],
            "predicted_confidence": record["predicted_confidence"],
            "image_sha256": record["image_sha256"],
            "submitted_at": record["submission_timestamp"],
            "approved_at": approval_ts,
            "review_notes": record["review_notes"],
            "is_reference_eligible": bool(is_reference_eligible),
        })

    return {
        "success": True,
        "message": f"Submission {submission_id} approved and moved to curated dataset.",
        "record": record,
    }


def load_reference_eligible_records(
    manifest_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieve all approved records that are explicitly marked reference-eligible.

    Guarantees:
    - Excludes test artifacts (review notes with '[TEST_ARTIFACT]').
    - Requires is_reference_eligible == True.
    - Never includes unvetted or rejected images.
    """
    m_path = Path(manifest_path) if manifest_path is not None else FEEDBACK_APPROVED_MANIFEST
    if not m_path.exists():
        return []

    eligible: List[Dict[str, Any]] = []
    with open(m_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            is_elig = str(row.get("is_reference_eligible", "")).strip().lower() in ("true", "1", "yes")
            is_test = "[test_artifact]" in str(row.get("review_notes", "")).lower()
            if is_elig and not is_test:
                eligible.append(row)
    return eligible


def reject_submission(
    submission_id: str,
    confirm_delete: bool = False,
    review_notes: str = "",
    registry_path: Optional[Path] = None,
    pending_images_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Reject a pending submission with double-confirmation and delete the image file.

    Parameters
    ----------
    submission_id : str
        ID of submission to reject.
    confirm_delete : bool
        Must be True to execute rejection and delete image file.
    review_notes : str
        Optional review notes explaining rejection reason.
    registry_path : Optional[Path]
        Custom registry path.
    pending_images_dir : Optional[Path]
        Custom pending images directory.

    Returns
    -------
    Dict[str, Any]
        Rejection result dictionary.
    """
    if not confirm_delete:
        return {
            "success": False,
            "requires_confirmation": True,
            "message": "Are you sure you want to reject and permanently delete this image?",
        }

    reg_path = Path(registry_path) if registry_path is not None else FEEDBACK_PENDING_REGISTRY
    submissions = load_pending_registry(reg_path)

    target_idx = None
    for idx, s in enumerate(submissions):
        if s.get("submission_id") == submission_id:
            target_idx = idx
            break

    if target_idx is None:
        return {"success": False, "message": f"Submission '{submission_id}' not found."}

    record = submissions[target_idx]
    if record.get("status") != "pending":
        return {
            "success": False,
            "message": f"Submission status is '{record.get('status')}'. Only pending submissions can be rejected.",
        }

    # Delete pending image file
    p_img_dir = (
        Path(pending_images_dir) if pending_images_dir is not None else FEEDBACK_PENDING_IMAGES_DIR
    )
    src_img_path = p_img_dir / record["image_filename"]
    if src_img_path.exists():
        src_img_path.unlink()

    # Update metadata while retaining record
    rejection_ts = datetime.now().isoformat()
    record["status"] = "rejected"
    record["reviewed_at"] = rejection_ts
    record["review_decision"] = "rejected"
    record["review_notes"] = review_notes.strip()
    record["image_deleted"] = True

    submissions[target_idx] = record
    save_pending_registry(submissions, reg_path)

    return {
        "success": True,
        "message": f"Submission {submission_id} rejected and image permanently deleted.",
        "record": record,
    }


def cleanup_expired_pending_submissions(
    max_age_days: int = PENDING_SUBMISSION_MAX_AGE_DAYS,
    registry_path: Optional[Path] = None,
    pending_images_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Clean up pending submissions older than the specified retention window.

    Deletes pending image files and updates status to 'expired'. Retains metadata.

    Parameters
    ----------
    max_age_days : int
        Maximum retention threshold in days (default: 60).
    registry_path : Optional[Path]
        Custom registry path.
    pending_images_dir : Optional[Path]
        Custom pending images directory.

    Returns
    -------
    Dict[str, Any]
        Cleanup summary dictionary with count of expired items.
    """
    reg_path = Path(registry_path) if registry_path is not None else FEEDBACK_PENDING_REGISTRY
    submissions = load_pending_registry(reg_path)

    p_img_dir = (
        Path(pending_images_dir) if pending_images_dir is not None else FEEDBACK_PENDING_IMAGES_DIR
    )

    now = datetime.now()
    cleaned_count = 0

    for record in submissions:
        if record.get("status") == "pending":
            ts_str = record.get("submission_timestamp")
            if ts_str:
                try:
                    ts = datetime.fromisoformat(ts_str)
                    age_days = (now - ts).total_seconds() / 86400.0
                    if age_days > max_age_days:
                        # Expire submission and delete image
                        src_img_path = p_img_dir / record.get("image_filename", "")
                        if src_img_path.exists():
                            src_img_path.unlink()
                        record["status"] = "expired"
                        record["expired_at"] = now.isoformat()
                        record["image_deleted"] = True
                        cleaned_count += 1
                except Exception:
                    continue

    if cleaned_count > 0:
        save_pending_registry(submissions, reg_path)

    return {
        "success": True,
        "cleaned_count": cleaned_count,
        "message": f"Cleaned up {cleaned_count} expired pending submission(s) older than {max_age_days} days.",
    }

