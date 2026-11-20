"""Meal recording and daily nutrition tracking foundation.

Provides persistence and aggregation of meal nutrition records without external database dependencies.
Reuses the Phase 6 Step 1 nutrition calculator (nutrition.calculator) for all nutrient scaling.
"""

from __future__ import annotations

import csv
import math
import uuid
from datetime import date as dt_date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from config.config import MEAL_LOG_PATH
from nutrition.calculator import calculate_nutrition

SUPPORTED_MEAL_CATEGORIES = {"breakfast", "lunch", "dinner", "snacks"}

MEAL_LOG_COLUMNS = [
    "record_id",
    "date",
    "timestamp",
    "meal_category",
    "food_id",
    "food_name",
    "canonical_name",
    "quantity_g",
    "calories_kcal",
    "protein_g",
    "carbs_g",
    "fat_g",
    "fiber_g",
]


def _ensure_meal_log_header(target_path: Path) -> None:
    """Ensure meal log has the meal_category column in its header without data loss."""
    if not target_path.exists() or target_path.stat().st_size == 0:
        return
    try:
        with open(target_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
        if header and "meal_category" not in header:
            with open(target_path, "r", encoding="utf-8") as f:
                dict_reader = csv.DictReader(f)
                rows = list(dict_reader)
            tmp_path = target_path.with_suffix(f".tmp_upgrade_{uuid.uuid4().hex[:6]}")
            with open(tmp_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=MEAL_LOG_COLUMNS)
                writer.writeheader()
                for r in rows:
                    if "meal_category" not in r:
                        r["meal_category"] = "uncategorized"
                    writer.writerow(r)
            tmp_path.replace(target_path)
    except Exception:
        pass


def _format_date(date_val: Optional[Union[str, dt_date, datetime]]) -> str:
    """Normalize input date to YYYY-MM-DD string format."""
    if date_val is None:
        return datetime.now().strftime("%Y-%m-%d")
    if isinstance(date_val, (dt_date, datetime)):
        return date_val.strftime("%Y-%m-%d")
    if isinstance(date_val, str):
        date_str = date_val.strip()
        # Validate format
        try:
            parsed = datetime.strptime(date_str, "%Y-%m-%d")
            return parsed.strftime("%Y-%m-%d")
        except ValueError as err:
            raise ValueError(
                f"Invalid date format '{date_val}'. Expected YYYY-MM-DD."
            ) from err
    raise TypeError(f"Unsupported date type: {type(date_val).__name__}")


def _format_timestamp(ts_val: Optional[Union[str, datetime]]) -> str:
    """Normalize timestamp to YYYY-MM-DD HH:MM:SS string format."""
    if ts_val is None:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(ts_val, datetime):
        return ts_val.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(ts_val, str):
        ts_str = ts_val.strip()
        # Accept either YYYY-MM-DD HH:MM:SS or ISO format
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                parsed = datetime.strptime(ts_str, fmt)
                return parsed.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
        raise ValueError(
            f"Invalid timestamp format '{ts_val}'. Expected YYYY-MM-DD HH:MM:SS."
        )
    raise TypeError(f"Unsupported timestamp type: {type(ts_val).__name__}")


def add_meal_record(
    food_identifier: str,
    quantity_g: Union[int, float],
    date: Optional[Union[str, dt_date, datetime]] = None,
    timestamp: Optional[Union[str, datetime]] = None,
    meal_category: Optional[str] = None,
    log_path: Optional[Path] = None,
    custom_nutrition: Optional[Dict[str, float]] = None,
    custom_food_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculate scaled nutrition via Phase 6 Step 1 calculator and record the meal.

    Supports custom nutrient values and manual custom food entries (Step 5).

    Parameters
    ----------
    food_identifier : str
        Food canonical name (e.g. 'biryani') or food ID (e.g. 'FOOD_001'), or 'custom'.
    quantity_g : Union[int, float]
        Non-negative quantity in grams.
    date : Optional[Union[str, dt_date, datetime]]
        Calendar date for the record (default: current date in YYYY-MM-DD).
    timestamp : Optional[Union[str, datetime]]
        Timestamp for the record (default: current time in YYYY-MM-DD HH:MM:SS).
    meal_category : Optional[str]
        Meal category: 'breakfast', 'lunch', 'dinner', 'snacks', or 'uncategorized'.
    log_path : Optional[Path]
        Optional custom CSV meal log path (default: config.MEAL_LOG_PATH).
    custom_nutrition : Optional[Dict[str, float]]
        Optional user-edited or custom nutrition dictionary containing
        'calories' (or 'calories_kcal'), 'protein_g', 'carbs_g', 'fat_g', 'fiber_g'.
    custom_food_name : Optional[str]
        Optional display name for unlisted/custom food items (e.g. 'Jalebi').

    Returns
    -------
    Dict[str, Any]
        Result dictionary containing status, success flag, and the persisted meal record.
    """
    if quantity_g is None or not isinstance(quantity_g, (int, float)) or quantity_g <= 0:
        return {
            "success": False,
            "status": "invalid_quantity",
            "message": f"Quantity must be a positive number of grams, got '{quantity_g}'.",
            "food_name": custom_food_name or food_identifier,
            "canonical_name": (custom_food_name or food_identifier).lower().replace(" ", "_"),
            "quantity_g": quantity_g,
            "record": None,
        }

    # Handle custom nutrition and unlisted custom foods
    if custom_nutrition is not None:
        req_nutrients = ["protein_g", "carbs_g", "fat_g", "fiber_g"]
        has_cals = "calories" in custom_nutrition or "calories_kcal" in custom_nutrition
        if not has_cals or not all(k in custom_nutrition for k in req_nutrients):
            return {
                "success": False,
                "status": "invalid_nutrition",
                "message": "Custom nutrition must specify calories, protein_g, carbs_g, fat_g, and fiber_g.",
                "record": None,
            }

        cals_val = custom_nutrition.get("calories", custom_nutrition.get("calories_kcal"))
        p_val = custom_nutrition.get("protein_g")
        c_val = custom_nutrition.get("carbs_g")
        f_val = custom_nutrition.get("fat_g")
        fib_val = custom_nutrition.get("fiber_g")

        for k, v in [("calories", cals_val), ("protein_g", p_val), ("carbs_g", c_val), ("fat_g", f_val), ("fiber_g", fib_val)]:
            if v is None or not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v) or v < 0:
                return {
                    "success": False,
                    "status": "invalid_nutrition",
                    "message": f"Nutrient '{k}' cannot be negative, empty, or invalid (got {v}).",
                    "record": None,
                }

        # Check if food is in database for metadata
        food_id = "CUSTOM"
        food_name = custom_food_name.strip() if custom_food_name and custom_food_name.strip() else food_identifier.replace("_", " ").title()
        canonical_name = food_name.lower().replace(" ", "_")

        try:
            db_nutr = calculate_nutrition(food_identifier, quantity_g)
            if db_nutr.get("is_available"):
                food_id = db_nutr["food_id"]
                if not custom_food_name:
                    food_name = db_nutr["food_name"]
                    canonical_name = db_nutr["canonical_name"]
        except Exception:
            pass

        calories_kcal = float(cals_val)
        protein_g = float(p_val)
        carbs_g = float(c_val)
        fat_g = float(f_val)
        fiber_g = float(fib_val)

    else:
        # Standard database nutrition flow
        try:
            nutrition = calculate_nutrition(food_identifier, quantity_g)
        except Exception as e:
            return {
                "success": False,
                "status": "unresolved",
                "message": f"Authoritative nutrition data is unavailable for '{food_identifier}'. Record was not created.",
                "food_name": custom_food_name or food_identifier,
                "canonical_name": (custom_food_name or food_identifier).lower().replace(" ", "_"),
                "quantity_g": float(quantity_g),
                "record": None,
            }

        # 2. Reject unresolved foods without creating a corrupt/fabricated persistent record
        if not nutrition["is_available"] or nutrition["nutrition_status"] == "unresolved":
            return {
                "success": False,
                "status": "unresolved",
                "message": nutrition.get(
                    "message",
                    f"Authoritative nutrition data is unavailable for '{food_identifier}'. Record was not created.",
                ),
                "food_name": nutrition.get("food_name"),
                "canonical_name": nutrition.get("canonical_name"),
                "quantity_g": float(quantity_g),
                "record": None,
            }

        food_id = nutrition["food_id"]
        food_name = nutrition["food_name"]
        canonical_name = nutrition["canonical_name"]
        calories_kcal = float(nutrition["calories"])
        protein_g = float(nutrition["protein_g"])
        carbs_g = float(nutrition["carbs_g"])
        fat_g = float(nutrition["fat_g"])
        fiber_g = float(nutrition["fiber_g"])

    # 3. Build Meal Record
    date_str = _format_date(date)
    ts_str = _format_timestamp(timestamp)
    record_id = f"meal_{uuid.uuid4().hex[:12]}"

    norm_cat = (meal_category or "uncategorized").strip().lower()
    if norm_cat not in SUPPORTED_MEAL_CATEGORIES:
        norm_cat = "uncategorized"

    record: Dict[str, Any] = {
        "record_id": record_id,
        "date": date_str,
        "timestamp": ts_str,
        "meal_category": norm_cat,
        "food_id": food_id,
        "food_name": food_name,
        "canonical_name": canonical_name,
        "quantity_g": float(quantity_g),
        "calories_kcal": round(float(calories_kcal), 2),
        "protein_g": round(float(protein_g), 2),
        "carbs_g": round(float(carbs_g), 2),
        "fat_g": round(float(fat_g), 2),
        "fiber_g": round(float(fiber_g), 2),
    }

    # 4. Append to CSV Meal Log (creates file with header if missing)
    target_path = Path(log_path) if log_path is not None else MEAL_LOG_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    _ensure_meal_log_header(target_path)
    file_exists = target_path.exists() and target_path.stat().st_size > 0

    with open(target_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MEAL_LOG_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)

    return {
        "success": True,
        "status": "recorded",
        "message": f"Successfully recorded {record['quantity_g']}g of '{record['food_name']}'.",
        "record": record,
    }


def get_all_meal_records(log_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Retrieve all recorded meals from the persistent log.

    Parameters
    ----------
    log_path : Optional[Path]
        Optional custom CSV meal log path (default: config.MEAL_LOG_PATH).

    Returns
    -------
    List[Dict[str, Any]]
        List of parsed meal record dictionaries with numeric types converted to float.
    """
    target_path = Path(log_path) if log_path is not None else MEAL_LOG_PATH

    if not target_path.exists():
        return []

    records: List[Dict[str, Any]] = []

    with open(target_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or row.get("record_id") in ("record_id", None, ""):
                continue
            parsed = {
                "record_id": row["record_id"],
                "date": row["date"],
                "timestamp": row["timestamp"],
                "meal_category": (row.get("meal_category") or "uncategorized").strip().lower(),
                "food_id": row["food_id"],
                "food_name": row["food_name"],
                "canonical_name": row.get("canonical_name", ""),
                "quantity_g": float(row["quantity_g"]),
                "calories_kcal": float(row["calories_kcal"]),
                "protein_g": float(row["protein_g"]),
                "carbs_g": float(row["carbs_g"]),
                "fat_g": float(row["fat_g"]),
                "fiber_g": float(row["fiber_g"]),
            }
            records.append(parsed)

    return records


def get_meal_records_for_date(
    date: Union[str, dt_date, datetime],
    log_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieve meal records for a specific calendar date (YYYY-MM-DD).

    Parameters
    ----------
    date : Union[str, dt_date, datetime]
        Calendar date to query.
    log_path : Optional[Path]
        Optional custom CSV meal log path.

    Returns
    -------
    List[Dict[str, Any]]
        List of meal records recorded on the specified date.
    """
    target_date = _format_date(date)
    all_records = get_all_meal_records(log_path=log_path)
    return [r for r in all_records if r["date"] == target_date]


def get_daily_nutrition_summary(
    date: Union[str, dt_date, datetime],
    log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Calculate aggregate nutrition totals from actual recorded meals for a selected date.

    Parameters
    ----------
    date : Union[str, dt_date, datetime]
        Target calendar date.
    log_path : Optional[Path]
        Optional custom CSV meal log path.

    Returns
    -------
    Dict[str, Any]
        Dictionary with date, meal count, summed calories, protein, carbs, fat, fiber,
        and the list of individual meal records.
    """
    target_date = _format_date(date)
    meals = get_meal_records_for_date(target_date, log_path=log_path)

    category_calories = {
        "breakfast": round(sum(m["calories_kcal"] for m in meals if m.get("meal_category") == "breakfast"), 2),
        "lunch": round(sum(m["calories_kcal"] for m in meals if m.get("meal_category") == "lunch"), 2),
        "dinner": round(sum(m["calories_kcal"] for m in meals if m.get("meal_category") == "dinner"), 2),
        "snacks": round(sum(m["calories_kcal"] for m in meals if m.get("meal_category") == "snacks"), 2),
    }

    if not meals:
        return {
            "date": target_date,
            "meal_count": 0,
            "total_calories": 0.0,
            "total_protein_g": 0.0,
            "total_carbs_g": 0.0,
            "total_fat_g": 0.0,
            "total_fiber_g": 0.0,
            "category_calories": category_calories,
            "meals": [],
        }

    total_calories = round(sum(m["calories_kcal"] for m in meals), 2)
    total_protein = round(sum(m["protein_g"] for m in meals), 2)
    total_carbs = round(sum(m["carbs_g"] for m in meals), 2)
    total_fat = round(sum(m["fat_g"] for m in meals), 2)
    total_fiber = round(sum(m["fiber_g"] for m in meals), 2)

    return {
        "date": target_date,
        "meal_count": len(meals),
        "total_calories": total_calories,
        "total_protein_g": total_protein,
        "total_carbs_g": total_carbs,
        "total_fat_g": total_fat,
        "total_fiber_g": total_fiber,
        "category_calories": category_calories,
        "meals": meals,
    }


def delete_meal_record(
    record_id: str,
    log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Delete an individual meal record from the persistent CSV log by record ID.

    Preserves all other records and rewrites the log file atomically.

    Parameters
    ----------
    record_id : str
        The unique meal record identifier (e.g., 'meal_a1b2c3d4e5f6').
    log_path : Optional[Path]
        Optional custom CSV meal log path (default: config.MEAL_LOG_PATH).

    Returns
    -------
    Dict[str, Any]
        Dictionary containing status, success flag, message, and the deleted record.
    """
    if not isinstance(record_id, str) or not record_id.strip():
        return {
            "success": False,
            "status": "invalid_id",
            "message": "Record ID must be a non-empty string.",
            "record": None,
        }

    target_id = record_id.strip()
    target_path = Path(log_path) if log_path is not None else MEAL_LOG_PATH

    if not target_path.exists():
        return {
            "success": False,
            "status": "not_found",
            "message": f"Meal record '{target_id}' not found.",
            "record": None,
        }

    # Read all rows and locate the target record
    remaining_rows: List[Dict[str, str]] = []
    deleted_row: Optional[Dict[str, str]] = None

    with open(target_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or row.get("record_id") in ("record_id", None, ""):
                continue
            if row.get("record_id") == target_id and deleted_row is None:
                deleted_row = row
            else:
                remaining_rows.append(row)

    if deleted_row is None:
        return {
            "success": False,
            "status": "not_found",
            "message": f"Meal record '{target_id}' not found.",
            "record": None,
        }

    # Format parsed deleted record dictionary with numeric conversions
    deleted_record = {
        "record_id": deleted_row["record_id"],
        "date": deleted_row["date"],
        "timestamp": deleted_row["timestamp"],
        "meal_category": (deleted_row.get("meal_category") or "uncategorized").strip().lower(),
        "food_id": deleted_row["food_id"],
        "food_name": deleted_row["food_name"],
        "canonical_name": deleted_row.get("canonical_name", ""),
        "quantity_g": float(deleted_row["quantity_g"]),
        "calories_kcal": float(deleted_row["calories_kcal"]),
        "protein_g": float(deleted_row["protein_g"]),
        "carbs_g": float(deleted_row["carbs_g"]),
        "fat_g": float(deleted_row["fat_g"]),
        "fiber_g": float(deleted_row["fiber_g"]),
    }

    # Atomically write remaining rows to a temporary file, then replace target file
    tmp_path = target_path.with_suffix(f".tmp_{uuid.uuid4().hex[:8]}")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MEAL_LOG_COLUMNS)
        writer.writeheader()
        for row in remaining_rows:
            if "meal_category" not in row:
                row["meal_category"] = "uncategorized"
            writer.writerow(row)

    tmp_path.replace(target_path)

    return {
        "success": True,
        "status": "deleted",
        "message": f"Successfully deleted meal record '{target_id}'.",
        "record": deleted_record,
    }


def delete_meal_records(
    record_ids: List[str],
    log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Delete multiple meal records from the persistent CSV log by their record IDs.

    Preserves all other records and rewrites the log file atomically.

    Parameters
    ----------
    record_ids : List[str]
        List of unique meal record identifiers to delete.
    log_path : Optional[Path]
        Optional custom CSV meal log path (default: config.MEAL_LOG_PATH).

    Returns
    -------
    Dict[str, Any]
        Dictionary containing status, success flag, deleted count, and deleted records.
    """
    if not record_ids:
        return {
            "success": False,
            "status": "empty_list",
            "message": "No record IDs provided for deletion.",
            "deleted_count": 0,
            "deleted_records": [],
        }

    target_ids = {r.strip() for r in record_ids if isinstance(r, str) and r.strip()}
    if not target_ids:
        return {
            "success": False,
            "status": "invalid_ids",
            "message": "All provided record IDs were invalid.",
            "deleted_count": 0,
            "deleted_records": [],
        }

    target_path = Path(log_path) if log_path is not None else MEAL_LOG_PATH

    if not target_path.exists():
        return {
            "success": False,
            "status": "not_found",
            "message": "Meal log file not found.",
            "deleted_count": 0,
            "deleted_records": [],
        }

    remaining_rows: List[Dict[str, str]] = []
    deleted_rows: List[Dict[str, str]] = []

    with open(target_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or row.get("record_id") in ("record_id", None, ""):
                continue
            if row.get("record_id") in target_ids:
                deleted_rows.append(row)
            else:
                remaining_rows.append(row)

    if not deleted_rows:
        return {
            "success": False,
            "status": "not_found",
            "message": "None of the specified meal records were found.",
            "deleted_count": 0,
            "deleted_records": [],
        }

    deleted_records = [
        {
            "record_id": d["record_id"],
            "date": d["date"],
            "timestamp": d["timestamp"],
            "meal_category": (d.get("meal_category") or "uncategorized").strip().lower(),
            "food_id": d["food_id"],
            "food_name": d["food_name"],
            "canonical_name": d.get("canonical_name", ""),
            "quantity_g": float(d["quantity_g"]),
            "calories_kcal": float(d["calories_kcal"]),
            "protein_g": float(d["protein_g"]),
            "carbs_g": float(d["carbs_g"]),
            "fat_g": float(d["fat_g"]),
            "fiber_g": float(d["fiber_g"]),
        }
        for d in deleted_rows
    ]

    tmp_path = target_path.with_suffix(f".tmp_{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MEAL_LOG_COLUMNS)
            writer.writeheader()
            for row in remaining_rows:
                if "meal_category" not in row:
                    row["meal_category"] = "uncategorized"
                writer.writerow(row)
        tmp_path.replace(target_path)
    except Exception as e:
        if tmp_path.exists():
            tmp_path.unlink()
        return {
            "success": False,
            "status": "write_error",
            "message": f"Failed to rewrite meal log: {e}",
            "deleted_count": 0,
            "deleted_records": [],
        }

    return {
        "success": True,
        "status": "deleted",
        "message": f"Successfully deleted {len(deleted_records)} meal record(s).",
        "deleted_count": len(deleted_records),
        "deleted_records": deleted_records,
    }


def get_available_dates(log_path: Optional[Path] = None) -> List[str]:
    """Retrieve unique calendar dates present in the meal log, sorted descending.

    Parameters
    ----------
    log_path : Optional[Path]
        Optional custom CSV meal log path.

    Returns
    -------
    List[str]
        List of unique date strings in YYYY-MM-DD format, newest first.
    """
    records = get_all_meal_records(log_path=log_path)
    dates = {r["date"] for r in records}
    return sorted(list(dates), reverse=True)


def get_historical_nutrition_summary(
    log_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Aggregate daily nutrition totals across all available dates sorted chronologically.

    Parameters
    ----------
    log_path : Optional[Path]
        Optional custom CSV meal log path.

    Returns
    -------
    List[Dict[str, Any]]
        List of daily summary dictionaries sorted chronologically ascending.
    """
    records = get_all_meal_records(log_path=log_path)
    if not records:
        return []

    # Group records by date
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault(r["date"], []).append(r)

    summaries: List[Dict[str, Any]] = []
    for d in sorted(grouped.keys()):
        day_meals = grouped[d]
        summaries.append({
            "date": d,
            "meal_count": len(day_meals),
            "total_calories": round(sum(m["calories_kcal"] for m in day_meals), 2),
            "total_protein_g": round(sum(m["protein_g"] for m in day_meals), 2),
            "total_carbs_g": round(sum(m["carbs_g"] for m in day_meals), 2),
            "total_fat_g": round(sum(m["fat_g"] for m in day_meals), 2),
            "total_fiber_g": round(sum(m["fiber_g"] for m in day_meals), 2),
        })

    return summaries


