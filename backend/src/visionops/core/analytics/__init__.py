"""Embedded DuckDB + PyArrow live analytics, overlay, run-diff, and Brain quality scoring engine (Stage 2)."""

from visionops.core.analytics.duckdb_engine import (
    CatalogAnalyticsEngine,
    compile_nl_to_sql_where,
    validate_readonly_sql_where,
)

__all__ = [
    "CatalogAnalyticsEngine",
    "compile_nl_to_sql_where",
    "validate_readonly_sql_where",
]
