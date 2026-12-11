from __future__ import annotations

import json
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import pandas as pd


@dataclass
class DatasetResult:
    frame: pd.DataFrame
    documents: list[dict[str, Any]]
    stats: dict[str, Any]


def _read_frame(contents: bytes, filename: str) -> pd.DataFrame:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "csv":
        return pd.read_csv(BytesIO(contents), skip_blank_lines=False)
    if suffix == "json":
        payload = json.loads(contents.decode("utf-8-sig"))
        if isinstance(payload, dict):
            for key in ("records", "data", "items"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
            else:
                payload = [payload]
        if not isinstance(payload, list) or not all(
            isinstance(record, dict) for record in payload
        ):
            raise ValueError("JSON must contain an object or a list of objects.")
        return pd.json_normalize(payload)
    raise ValueError("Unsupported file format. Upload a CSV or JSON file.")


def load_dataset(contents: bytes, filename: str) -> DatasetResult:
    """Parse tabular data, remove empty/duplicate rows, and retain source row IDs."""
    frame = _read_frame(contents, filename)
    if frame.empty or len(frame.columns) == 0:
        raise ValueError("The uploaded file contains no records or columns.")

    frame.columns = [str(column).strip() for column in frame.columns]
    if any(not column for column in frame.columns):
        raise ValueError("Every dataset column must have a name.")
    if len(set(frame.columns)) != len(frame.columns):
        raise ValueError("Column names must be unique.")

    frame = frame.replace(r"^\s*$", pd.NA, regex=True).reset_index(drop=True)
    source_prefix = "row" if filename.lower().endswith(".csv") else "record"
    first_source_number = 2 if source_prefix == "row" else 1
    source_ids = [
        f"{source_prefix}-{index + first_source_number}" for index in range(len(frame))
    ]

    missing_by_column = {
        str(column): int(count)
        for column, count in frame.isna().sum().items()
        if int(count) > 0
    }
    empty_rows = frame.isna().all(axis=1)
    empty_count = int(empty_rows.sum())
    frame = frame.loc[~empty_rows].copy()
    source_ids = [
        source_id for source_id, is_empty in zip(source_ids, empty_rows) if not is_empty
    ]

    duplicate_rows = frame.astype("string").fillna("").duplicated(keep="first")
    duplicate_count = int(duplicate_rows.sum())
    frame = frame.loc[~duplicate_rows].copy().reset_index(drop=True)
    source_ids = [
        source_id
        for source_id, is_duplicate in zip(source_ids, duplicate_rows)
        if not is_duplicate
    ]

    documents: list[dict[str, Any]] = []
    preview = frame.copy()
    preview.insert(0, "Source", source_ids)
    for source_id, (_, row) in zip(source_ids, frame.iterrows()):
        record = {
            str(column): _display_value(value)
            for column, value in row.items()
            if not _is_missing(value)
        }
        text = "\n".join(f"{key}: {value}" for key, value in record.items())
        if text.strip():
            documents.append(
                {"source_id": source_id, "text": text, "record": record}
            )

    return DatasetResult(
        frame=preview,
        documents=documents,
        stats={
            "records_read": len(source_ids) + empty_count + duplicate_count,
            "valid_records": len(documents),
            "empty_records": empty_count,
            "duplicate_records": duplicate_count,
            "missing_by_column": missing_by_column,
        },
    )


def _display_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if hasattr(value, "item"):
        return value.item()
    return value


def _is_missing(value: Any) -> bool:
    if value is None or isinstance(value, (dict, list, tuple)):
        return value is None
    missing = pd.isna(value)
    return bool(missing)
