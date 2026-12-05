from __future__ import annotations

import math


def egp(value, decimals: int = 0) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"EGP {value:,.{decimals}f}"


def egp_short(value) -> str:
    """12,500,000 -> 'EGP 12.5M' for compact cards."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    a = abs(value)
    if a >= 1_000_000_000:
        return f"EGP {value / 1_000_000_000:.2f}B"
    if a >= 1_000_000:
        return f"EGP {value / 1_000_000:.2f}M"
    if a >= 1_000:
        return f"EGP {value / 1_000:.0f}K"
    return f"EGP {value:,.0f}"


def num(value, decimals: int = 0) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:,.{decimals}f}"
