"""Reporting layer: results bundle, figures, paper templates (spec section 7).

This package RENDERS numbers already computed by discover/validate/estimate; it adds no
inference code.
"""

from natex.report.bundle import BUNDLE_SCHEMA, ResultsBundle
from natex.report.paper import BANNER, PaperResult, render_paper
from natex.report.research_brief import research_brief

__all__ = [
    "BANNER",
    "BUNDLE_SCHEMA",
    "PaperResult",
    "ResultsBundle",
    "render_paper",
    "research_brief",
]
