"""Alertes, pack de faits, redaction verifiee et mise en forme."""

from .alerts import Alert, build_alerts
from .facts import FactPack, build_fact_pack
from .llm import Brief, write_brief
from .numeric import (
    VerificationReport,
    collect_numbers,
    extract_numbers,
    format_fr,
    tolerance,
    verify_numbers,
)
from .render import render_html, render_markdown

__all__ = [
    "Alert",
    "Brief",
    "FactPack",
    "VerificationReport",
    "build_alerts",
    "build_fact_pack",
    "collect_numbers",
    "extract_numbers",
    "format_fr",
    "render_html",
    "render_markdown",
    "tolerance",
    "verify_numbers",
    "write_brief",
]
