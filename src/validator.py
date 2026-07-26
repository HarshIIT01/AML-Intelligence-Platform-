"""
validator.py — Dataset validation, run BEFORE graph construction.

Catches data-quality problems that would otherwise silently corrupt the
transaction graph or skew risk scoring: missing values, duplicate rows,
negative amounts, invalid/unparseable timestamps, invalid account IDs,
and null sender/receiver accounts.

Usage (typically inside app.py right after `pd.read_csv` and before
`load_aml_data` / graph construction):

    from src.validator import DatasetValidator

    report = DatasetValidator().validate(df_raw)
    if not report.is_valid:
        show_warning(report.summary())
    df_clean = report.cleaned_df   # safe to pass into load_aml_data
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from src.utils import get_logger

logger = get_logger(__name__)

# Columns that identify an account/ID field across supported dataset formats.
IBM_ID_COLUMNS = ["Account", "Account.1", "From Bank", "To Bank"]
SAML_ID_COLUMNS = ["Sender_account", "Receiver_account"]
IBM_AMOUNT_COLUMNS = ["Amount Paid", "Amount Received"]
SAML_AMOUNT_COLUMNS = ["Amount"]
IBM_TIMESTAMP_COLUMNS = ["Timestamp"]
SAML_TIMESTAMP_COLUMNS = ["Date"]


@dataclass
class ValidationIssue:
    check: str
    severity: str  # "ERROR" | "WARNING"
    column: Optional[str]
    count: int
    detail: str


@dataclass
class ValidationReport:
    total_rows: int
    issues: List[ValidationIssue] = field(default_factory=list)
    rows_dropped: int = 0
    cleaned_df: Optional[pd.DataFrame] = None

    @property
    def is_valid(self) -> bool:
        return not any(i.severity == "ERROR" for i in self.issues)

    @property
    def has_warnings(self) -> bool:
        return any(i.severity == "WARNING" for i in self.issues)

    def summary(self) -> str:
        if not self.issues:
            return f"✅ Dataset validation passed — {self.total_rows:,} rows, no issues found."
        lines = [f"Dataset validation report — {self.total_rows:,} rows scanned:"]
        for issue in self.issues:
            icon = "❌" if issue.severity == "ERROR" else "⚠️"
            lines.append(f"  {icon} [{issue.check}] {issue.detail}")
        if self.rows_dropped:
            lines.append(f"\n{self.rows_dropped:,} rows removed during auto-cleaning.")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "is_valid": self.is_valid,
            "rows_dropped": self.rows_dropped,
            "issues": [
                {
                    "check": i.check,
                    "severity": i.severity,
                    "column": i.column,
                    "count": i.count,
                    "detail": i.detail,
                }
                for i in self.issues
            ],
        }


class DatasetValidator:
    """Validates a raw AML transactions DataFrame before graph construction."""

    def __init__(self, auto_clean: bool = True):
        self.auto_clean = auto_clean

    def _detect_columns(self, df: pd.DataFrame):
        if "Sender_account" in df.columns and "Receiver_account" in df.columns:
            return SAML_ID_COLUMNS, SAML_AMOUNT_COLUMNS, SAML_TIMESTAMP_COLUMNS
        return IBM_ID_COLUMNS, IBM_AMOUNT_COLUMNS, IBM_TIMESTAMP_COLUMNS

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        total_rows = len(df)
        issues: List[ValidationIssue] = []
        working = df.copy()
        rows_dropped = 0

        id_cols, amount_cols, ts_cols = self._detect_columns(df)
        id_cols = [c for c in id_cols if c in df.columns]
        amount_cols = [c for c in amount_cols if c in df.columns]
        ts_cols = [c for c in ts_cols if c in df.columns]

        # ── Missing values ───────────────────────────────────────────────
        for col in df.columns:
            n_missing = int(df[col].isna().sum())
            if n_missing > 0:
                severity = "ERROR" if col in id_cols + amount_cols else "WARNING"
                issues.append(ValidationIssue(
                    check="missing_values", severity=severity, column=col,
                    count=n_missing,
                    detail=f"Column '{col}' has {n_missing:,} missing values "
                           f"({100 * n_missing / max(1, total_rows):.2f}%).",
                ))

        # ── Duplicate rows ───────────────────────────────────────────────
        n_dupes = int(df.duplicated().sum())
        if n_dupes > 0:
            issues.append(ValidationIssue(
                check="duplicates", severity="WARNING", column=None,
                count=n_dupes,
                detail=f"{n_dupes:,} fully duplicated rows detected.",
            ))
            if self.auto_clean:
                before = len(working)
                working = working.drop_duplicates()
                rows_dropped += before - len(working)

        # ── Negative amounts ─────────────────────────────────────────────
        for col in amount_cols:
            numeric = pd.to_numeric(df[col], errors="coerce")
            n_negative = int((numeric < 0).sum())
            if n_negative > 0:
                issues.append(ValidationIssue(
                    check="negative_amounts", severity="ERROR", column=col,
                    count=n_negative,
                    detail=f"Column '{col}' has {n_negative:,} negative transaction amounts.",
                ))
                if self.auto_clean and col in working.columns:
                    working_numeric = pd.to_numeric(working[col], errors="coerce")
                    before = len(working)
                    working = working[~(working_numeric < 0)]
                    rows_dropped += before - len(working)

        # ── Non-numeric / unparseable amounts ────────────────────────────
        for col in amount_cols:
            numeric = pd.to_numeric(df[col], errors="coerce")
            n_bad = int(numeric.isna().sum() - df[col].isna().sum())
            if n_bad > 0:
                issues.append(ValidationIssue(
                    check="invalid_amounts", severity="ERROR", column=col,
                    count=n_bad,
                    detail=f"Column '{col}' has {n_bad:,} non-numeric amount values.",
                ))

        # ── Invalid timestamps ───────────────────────────────────────────
        for col in ts_cols:
            parsed = pd.to_datetime(df[col], errors="coerce")
            n_bad = int(parsed.isna().sum() - df[col].isna().sum())
            if n_bad > 0:
                issues.append(ValidationIssue(
                    check="invalid_timestamps", severity="WARNING", column=col,
                    count=n_bad,
                    detail=f"Column '{col}' has {n_bad:,} unparseable timestamp values.",
                ))

        # ── Null / empty account IDs ─────────────────────────────────────
        for col in id_cols:
            blank = df[col].astype(str).str.strip().isin(["", "nan", "None", "null", "NaN"])
            n_blank = int(blank.sum())
            if n_blank > 0:
                issues.append(ValidationIssue(
                    check="null_accounts", severity="ERROR", column=col,
                    count=n_blank,
                    detail=f"Column '{col}' has {n_blank:,} null/empty account identifiers.",
                ))
                if self.auto_clean and col in working.columns:
                    working_blank = working[col].astype(str).str.strip().isin(["", "nan", "None", "null", "NaN"])
                    before = len(working)
                    working = working[~working_blank]
                    rows_dropped += before - len(working)

        # ── Invalid ID formats (e.g. whitespace-only or clearly malformed) ─
        for col in id_cols:
            malformed = df[col].astype(str).str.contains(r"^\s*$|[\x00-\x1f]", regex=True, na=False)
            n_malformed = int(malformed.sum())
            if n_malformed > 0:
                issues.append(ValidationIssue(
                    check="invalid_id_format", severity="WARNING", column=col,
                    count=n_malformed,
                    detail=f"Column '{col}' has {n_malformed:,} malformed identifier values "
                           f"(control characters or whitespace-only).",
                ))

        report = ValidationReport(
            total_rows=total_rows,
            issues=issues,
            rows_dropped=rows_dropped,
            cleaned_df=working.reset_index(drop=True),
        )

        if report.is_valid:
            logger.info("Dataset validation passed: %d rows, %d issues (warnings only).",
                        total_rows, len(issues))
        else:
            logger.error("Dataset validation FAILED: %d error-level issues found.",
                         sum(1 for i in issues if i.severity == "ERROR"))

        return report
