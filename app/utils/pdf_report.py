"""Valuation report PDF built entirely in the frontend (reportlab). No backend endpoint is involved."""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

GREEN = colors.HexColor("#0F3D2E")
GREEN_L = colors.HexColor("#1F6B4F")
GOLD = colors.HexColor("#C9A24B")
GOLD_L = colors.HexColor("#E6D3A3")
CREAM = colors.HexColor("#FAF7F0")
MUTED = colors.HexColor("#6B7A73")

_FONT_CANDIDATES = [  # (regular, bold)
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
]
_ARABIC_FONT = None


def _register_fonts() -> tuple[str, str]:
    """Register a Unicode TTF family (needed for m², ×, — and Arabic). Falls back to Helvetica."""
    for reg, bold in _FONT_CANDIDATES:
        if Path(reg).exists() and Path(bold).exists():
            try:
                pdfmetrics.registerFont(TTFont("AqarUnicode", reg))
                pdfmetrics.registerFont(TTFont("AqarUnicode-Bold", bold))
                return "AqarUnicode", "AqarUnicode-Bold"
            except Exception:
                continue
    return "Helvetica", "Helvetica-Bold"


FONT, FONT_B = _register_fonts()
_UNICODE_OK = FONT != "Helvetica"


def _ts(cmds):
    return TableStyle([("FONTNAME", (0, 0), (-1, -1), FONT)] + list(cmds))


def _arabic_font() -> str | None:
    return FONT if _UNICODE_OK else None


def _shape_arabic(text: str) -> str | None:
    """Return shaped, visually-ordered Arabic or None when optional libs are missing."""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
    except ImportError:
        return None
    return get_display(arabic_reshaper.reshape(text))


def _u(text: str) -> str:
    """Replace characters Helvetica cannot draw when no Unicode font is available."""
    if _UNICODE_OK:
        return text
    return text.replace("m²", "m2").replace("R²", "R2").replace("×", "x").replace("—", "-").replace("–", "-").replace("·", "|")


def _egp(v) -> str:
    return "—" if v is None else f"EGP {v:,.0f}"


def _range_drawing(lo: float, pred: float, hi: float, width: float = 170 * mm) -> Drawing:
    h = 46
    d = Drawing(width, h)
    pad = 30
    span = max(hi - lo, 1)
    x = lambda v: pad + (v - lo) / span * (width - 2 * pad)
    d.add(Rect(pad, 18, width - 2 * pad, 10, fillColor=GOLD_L, strokeColor=None))
    d.add(Line(x(pred), 12, x(pred), 34, strokeColor=GREEN, strokeWidth=2))
    d.add(Circle(x(pred), 23, 5, fillColor=GREEN, strokeColor=colors.white))
    d.add(String(pad, 4, f"Min {_egp(lo)}", fontName=FONT, fontSize=8, fillColor=MUTED, textAnchor="start"))
    d.add(String(width - pad, 4, f"Max {_egp(hi)}", fontName=FONT, fontSize=8, fillColor=MUTED, textAnchor="end"))
    d.add(String(x(pred), 36, f"Estimate {_egp(pred)}", fontName=FONT, fontSize=8, fillColor=GREEN, textAnchor="middle"))
    return d


def build_report(*, inputs: dict, result: dict, model_meta: dict | None = None, benchmark: dict | None = None,
                 client_name: str = "", reference: str = "", generated_at: datetime | None = None) -> bytes:
    """Create the PDF and return its bytes.

    inputs  - the exact payload sent to POST /predict
    result  - the JSON returned by POST /predict
    model_meta - the JSON returned by GET /metadata (optional; used for model info and accuracy figures)
    benchmark  - a row (dict) from compound_benchmarks_egp_per_sqm.csv, or None
    """
    generated_at = generated_at or datetime.now()
    model_meta = model_meta or {}
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm,
                            title="AqarVision Property Valuation Report", author="AqarVision")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontName=FONT_B, textColor=colors.white, fontSize=22, leading=26, alignment=0)
    sub = ParagraphStyle("sub", parent=ss["Normal"], fontName=FONT, textColor=GOLD_L, fontSize=10)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName=FONT_B, textColor=GREEN, fontSize=13, spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("body", parent=ss["Normal"], fontName=FONT, fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=ss["Normal"], fontName=FONT, fontSize=8, leading=11, textColor=MUTED)

    story = []
    head_rows = [[Paragraph("AqarVision", h1)], [Paragraph("Property Valuation Report", sub)]]
    ar_font, ar_text = _arabic_font(), _shape_arabic("تقرير تقييم عقاري")
    if ar_font and ar_text:
        head_rows.append([Paragraph(ar_text, ParagraphStyle("ar", parent=sub, fontName=ar_font, fontSize=11))])
    head = Table(head_rows, colWidths=[170 * mm])
    head.setStyle(_ts([("BACKGROUND", (0, 0), (-1, -1), GREEN), ("LEFTPADDING", (0, 0), (-1, -1), 14),
                              ("TOPPADDING", (0, 0), (-1, 0), 14), ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
                              ("LINEBELOW", (0, -1), (-1, -1), 3, GOLD)]))
    story += [head, Spacer(1, 8)]

    meta_rows = [["Generated", generated_at.strftime("%Y-%m-%d %H:%M")]]
    if client_name:
        meta_rows.append(["Prepared for", client_name])
    if reference:
        meta_rows.append(["Reference", reference])
    mt = Table(meta_rows, colWidths=[35 * mm, 135 * mm])
    mt.setStyle(_ts([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), MUTED),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 2)]))
    story += [mt]

    # --- headline numbers
    pred = result["predicted_price_egp"]
    lo = result["price_range_egp"]["min_egp"]
    hi = result["price_range_egp"]["max_egp"]
    story.append(Paragraph("Valuation summary", h2))
    summary = Table([
        ["Predicted price", _egp(pred)],
        ["Estimated range", f"{_egp(lo)}  –  {_egp(hi)}"],
        ["Price per m²", _egp(result["price_per_sqm_egp"])],
        ["Model", str(result.get("model_used") or "—")],
    ], colWidths=[50 * mm, 120 * mm])
    summary.setStyle(_ts([
        ("BACKGROUND", (0, 0), (-1, -1), CREAM), ("BOX", (0, 0), (-1, -1), 0.6, GOLD),
        ("FONTNAME", (1, 0), (1, 0), FONT_B), ("FONTSIZE", (1, 0), (1, 0), 15),
        ("TEXTCOLOR", (1, 0), (1, 0), GREEN), ("FONTSIZE", (0, 0), (0, -1), 9),
        ("TEXTCOLOR", (0, 0), (0, -1), MUTED), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [summary, Spacer(1, 6), _range_drawing(lo, pred, hi)]

    # --- property information
    yn = lambda v: "Yes" if v else "No"
    rows = [
        ("Property type", inputs["type"]), ("Governorate", inputs["governorate"]), ("City", inputs["city"]),
        ("District", inputs["district"]), ("Compound", inputs["compound"]),
        ("Area", f"{inputs['size_sqm']:,.0f} m²"), ("Bedrooms", inputs["bedrooms_num"]),
        ("Bathrooms", inputs["bathrooms_num"]), ("Maid room", yn(inputs["has_maid_room"])),
        ("Finishing", inputs["finishing"]), ("Pool", yn(inputs["has_pool"])),
        ("Garden", yn(inputs["has_garden"])), ("Sea view", yn(inputs["sea_view"])),
        ("Payment method", inputs["payment_method"]),
    ]
    half = (len(rows) + 1) // 2
    grid = [[a[0], str(a[1]), (b[0] if b else ""), (str(b[1]) if b else "")]
            for a, b in zip(rows[:half], rows[half:] + [None] * (half - len(rows[half:])))]
    story.append(Paragraph("Property information", h2))
    pt = Table(grid, colWidths=[30 * mm, 55 * mm, 30 * mm, 55 * mm])
    pt.setStyle(_ts([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), MUTED),
                            ("TEXTCOLOR", (2, 0), (2, -1), MUTED), ("LINEBELOW", (0, 0), (-1, -1), 0.25, GOLD_L),
                            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story.append(pt)

    # --- model info
    story.append(Paragraph("Model information", h2))
    mrows = [["Model", str(result.get("model_used") or model_meta.get("best_model") or "—")]]
    if "test_r2_score" in model_meta:
        mrows.append(["Hold-out test R²", f"{model_meta['test_r2_score']:.4f}"])
    if "test_mape_percent" in model_meta:
        mrows.append(["Hold-out test MAPE", f"{model_meta['test_mape_percent']:.2f}%"])
    if "test_medae_egp" in model_meta:
        mrows.append(["Hold-out median absolute error", _egp(model_meta["test_medae_egp"])])
    if "range_ratio_low" in model_meta and "range_ratio_high" in model_meta:
        mrows.append(["Range multipliers (80% empirical interval)",
                      f"×{model_meta['range_ratio_low']} to ×{model_meta['range_ratio_high']}"])
    mt2 = Table(mrows, colWidths=[75 * mm, 95 * mm])
    mt2.setStyle(_ts([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), MUTED),
                             ("LINEBELOW", (0, 0), (-1, -1), 0.25, GOLD_L)]))
    story.append(mt2)

    # --- benchmark
    story.append(Paragraph("Market benchmark", h2))
    if benchmark:
        med = benchmark.get("medianPricePerSqmEgp")
        brows = [["Compound", str(benchmark.get("compoundName"))],
                 ["Developer", str(benchmark.get("developerName") if benchmark.get("developerName") == benchmark.get("developerName") else "—")],
                 ["Listings behind benchmark", f"{int(benchmark['listingCount'])}"],
                 ["Median price per m²", _egp(med)],
                 ["Average price per m²", _egp(benchmark.get("avgPricePerSqmEgp"))],
                 ["Model estimate per m²", _egp(result["price_per_sqm_egp"])]]
        if med:
            brows.append(["Estimate vs. benchmark median", f"{(result['price_per_sqm_egp'] / med - 1):+.1%}"])
        bt = Table(brows, colWidths=[75 * mm, 95 * mm])
        bt.setStyle(_ts([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), MUTED),
                                ("LINEBELOW", (0, 0), (-1, -1), 0.25, GOLD_L)]))
        story.append(bt)
        story.append(Paragraph("Source: compound_benchmarks_egp_per_sqm.csv (project dataset).", small))
    else:
        story.append(Paragraph("No benchmark row in the project dataset matches this compound, so no benchmark "
                               "comparison is shown.", body))

    # --- disclaimer
    story.append(Paragraph("Disclaimer", h2))
    mape = model_meta.get("test_mape_percent")
    acc = f" On the model's hold-out test set the mean absolute percentage error was {mape:.1f}%." if mape else ""
    story.append(Paragraph(
        "This report is an automated statistical estimate produced by a machine-learning model trained on "
        "listing data. It is not a formal appraisal, valuation certificate or financial advice, and it does not "
        "account for the physical condition, legal status, exact location or negotiation context of the property."
        f"{acc} The price range reflects typical model error, not a guaranteed bound. Obtain a licensed "
        "valuation before making any financial decision.", body))

    def _footer(canvas, d):
        canvas.saveState()
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(20 * mm, 10 * mm, _u("AqarVision — AI Real Estate Valuation & Advisory · Estimates only"))
        canvas.drawRightString(190 * mm, 10 * mm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
