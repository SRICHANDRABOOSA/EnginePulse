"""
Diagnostic Report Generator

Generates a PDF diagnostic report for a single engine based on:
    - Predicted and actual RUL
    - Anomaly score
    - Top SHAP feature contributions
    - Status label (healthy / warning / critical)

Layout follows German DIN business document conventions:
    - Date format: DD.MM.YYYY
    - Two-column metadata header (like a formal letter)
    - Numbered sections (1., 2., 3.)
    - Document reference number in footer
    - Clean sans-serif typography, structured table layout

Used by both:
    - dashboard/app.py  -> st.download_button() lets user download on demand
    - api/main.py       -> auto-generates when /predict/report is called
"""

from fpdf import FPDF
from datetime import date
import pandas as pd


# ── Colour palette ────────────────────────────────────────────────────────────
STATUS_COLOURS = {
    "healthy":  (22,  163, 74),
    "warning":  (217, 119, 6),
    "critical": (220, 38,  38),
}

STATUS_LABELS = {
    "healthy":  "HEALTHY",
    "warning":  "MAINTENANCE SOON",
    "critical": "CRITICAL RISK",
}

RECOMMENDED_ACTIONS = {
    "healthy": (
        "Engine is operating within normal parameters. "
        "Continue standard maintenance schedule. "
        "Monitor anomaly score trend for early signs of degradation."
    ),
    "warning": (
        "Engine is showing early signs of degradation. "
        "Schedule a maintenance inspection within the next maintenance window. "
        "Increase monitoring frequency and watch for further anomaly score decline."
    ),
    "critical": (
        "Engine requires immediate attention. "
        "Predicted remaining useful life is below the critical threshold of 20 cycles. "
        "Do not wait for the next scheduled maintenance window. "
        "Schedule inspection as soon as possible to avoid unplanned failure."
    ),
}


# ── PDF class ─────────────────────────────────────────────────────────────────

class DiagnosticReport(FPDF):
    """
    Subclasses FPDF to add a DIN-style header and footer on every page.

    FPDF calls header() and footer() automatically on each new page.
    _doc_ref is set before add_page() so the footer can reference it.
    """

    def __init__(self, doc_ref: str = ""):
        super().__init__()
        self._doc_ref = doc_ref

    def header(self):
        # Left: organisation name (bold, large)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(30, 30, 30)
        self.cell(130, 7, "Industrial Engine Monitor", ln=False)

        # Right: document type (smaller, grey)
        self.set_font("Helvetica", "", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 7, "Diagnostic Report", align="R", ln=True)

        # Full-width rule -- dark, matches section header colour
        self.set_draw_color(55, 65, 81)
        self.set_line_width(0.6)
        self.line(10, self.get_y(), 200, self.get_y())
        self.set_line_width(0.2)  # reset to default
        self.ln(5)

    def footer(self):
        self.set_y(-14)
        self.set_draw_color(200, 200, 200)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(1)
        self.set_font("Helvetica", "", 7.5)
        self.set_text_color(150, 150, 150)
        # Left: document reference
        self.cell(95, 5, f"Ref.: {self._doc_ref}", ln=False)
        # Right: page number
        self.cell(0, 5, f"Seite {self.page_no()}", align="R", ln=True)


# ── Main function ─────────────────────────────────────────────────────────────

def generate_report(
    engine_id: int,
    predicted_rul: float,
    actual_rul: float,
    anomaly_score: float,
    shap_df: pd.DataFrame,
    status: str,
) -> bytes:
    """
    Build the PDF and return it as raw bytes.

    Parameters
    ----------
    engine_id     : int        Engine unit number
    predicted_rul : float      Model's RUL prediction
    actual_rul    : float      True RUL from the NASA answer key (-1 if not available)
    anomaly_score : float      Isolation Forest decision function score
    shap_df       : DataFrame  Must have columns: 'Feature', 'SHAP Value'
    status        : str        One of: 'healthy', 'warning', 'critical'

    Returns
    -------
    bytes  Raw PDF content -- write to disk or serve directly over HTTP
    """

    today = date.today()
    today_str = today.strftime("%d.%m.%Y")           # German date format: DD.MM.YYYY
    doc_ref = f"ENG-{engine_id:03d}-{today.strftime('%Y%m%d')}"  # e.g. ENG-001-20260406

    colour = STATUS_COLOURS.get(status, (100, 100, 100))
    status_label = STATUS_LABELS.get(status, status.upper())
    error = abs(predicted_rul - actual_rul) if actual_rul >= 0 else None

    pdf = DiagnosticReport(doc_ref=doc_ref)
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=18)

    # ── DIN metadata block ────────────────────────────────────────────────────
    # Two-column layout: left column = field labels, right = values
    # This is the standard German Geschaftsbrief (business letter) metadata block

    meta_left = [
        ("Document Ref.:", doc_ref),
        ("Date:",          today_str),
        ("Engine ID:",     f"Unit {engine_id:03d}"),
        ("Classification:", status_label),
    ]

    pdf.set_font("Helvetica", "", 9)
    for label, value in meta_left:
        pdf.set_text_color(100, 100, 100)
        pdf.cell(40, 6, label, ln=False)
        pdf.set_text_color(30, 30, 30)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(0, 6, value, ln=True)
        pdf.set_font("Helvetica", "", 9)

    pdf.ln(5)

    # ── Status banner ─────────────────────────────────────────────────────────
    pdf.set_fill_color(*colour)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 11, f"   STATUS:  {status_label}", fill=True, ln=True)
    pdf.ln(7)

    # ── Section 1: Key Metrics ────────────────────────────────────────────────
    _section_header(pdf, "1.   Key Metrics")

    rows = [
        ("Predicted RUL",    f"{predicted_rul:.0f} cycles"),
        ("Actual RUL",       f"{actual_rul:.0f} cycles" if actual_rul >= 0 else "N/A (not available via API)"),
        ("Prediction Error", f"{error:.1f} cycles" if error is not None else "N/A"),
        ("Anomaly Score",    f"{anomaly_score:.4f}"),
        ("Report Generated", today_str),
    ]

    # Two-column table for metrics -- clean DIN style, no outer border
    pdf.set_font("Helvetica", "", 10)
    for label, value in rows:
        # Alternating light grey row background
        pdf.set_fill_color(248, 249, 250)
        pdf.set_text_color(70, 70, 70)
        pdf.cell(70, 7, f"  {label}", fill=True, border="LTB")
        pdf.set_text_color(20, 20, 20)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 7, f"  {value}", fill=True, border="RTB", ln=True)
        pdf.set_font("Helvetica", "", 10)
        # 1px white gap between rows so they visually separate
        pdf.set_fill_color(255, 255, 255)
        pdf.cell(0, 0.5, "", fill=True, ln=True)

    pdf.ln(7)

    # ── Section 2: Assessment ─────────────────────────────────────────────────
    _section_header(pdf, "2.   Assessment")

    if status == "healthy":
        assessment = (
            f"Engine {engine_id:03d} is operating within normal parameters. "
            f"The predicted remaining useful life of {predicted_rul:.0f} cycles is above the "
            f"warning threshold of 50 cycles. The anomaly score of {anomaly_score:.4f} confirms "
            f"that sensor readings are consistent with healthy engine behaviour."
        )
    elif status == "warning":
        assessment = (
            f"Engine {engine_id:03d} is showing early signs of degradation. "
            f"The predicted remaining useful life of {predicted_rul:.0f} cycles is approaching "
            f"the critical threshold of 20 cycles. The anomaly score of {anomaly_score:.4f} "
            f"indicates that sensor readings have begun to deviate from the healthy baseline. "
            f"Preventive action is recommended."
        )
    else:
        assessment = (
            f"Engine {engine_id:03d} requires immediate attention. "
            f"The predicted remaining useful life of {predicted_rul:.0f} cycles is below the "
            f"critical threshold of 20 cycles. The anomaly score of {anomaly_score:.4f} "
            f"indicates that sensor readings have deviated significantly from healthy engine "
            f"behaviour. Continued operation without inspection poses a risk of unplanned failure."
        )

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40, 40, 40)
    # Slight left indent for body text -- standard in DIN documents
    pdf.set_x(14)
    pdf.multi_cell(186, 6, assessment)
    pdf.ln(7)

    # ── Section 3: SHAP Analysis ──────────────────────────────────────────────
    _section_header(pdf, "3.   Top Contributing Factors  (SHAP Analysis)")

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.set_x(14)
    pdf.cell(0, 5,
        "SHAP values quantify how much each feature pushed the RUL prediction "
        "above (+) or below (-) the model baseline.",
        ln=True)
    pdf.ln(3)

    # Table header row
    col_w = [90, 38, 52]   # widths for Feature, SHAP Value, Direction
    pdf.set_fill_color(55, 65, 81)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(col_w[0], 7, "  Feature",     fill=True, border=0)
    pdf.cell(col_w[1], 7, "SHAP Value",    fill=True, border=0, align="C")
    pdf.cell(col_w[2], 7, "Direction",     fill=True, border=0, align="C")
    pdf.ln()

    # Top 8 features sorted by absolute SHAP value
    top = shap_df.reindex(
        shap_df["SHAP Value"].abs().sort_values(ascending=False).index
    ).head(8)

    pdf.set_font("Helvetica", "", 9)
    for i, (_, row) in enumerate(top.iterrows()):
        val = row["SHAP Value"]
        direction = "Increases RUL" if val > 0 else "Decreases RUL"
        dir_colour = (22, 163, 74) if val > 0 else (220, 38, 38)
        # Alternating row background
        bg = (248, 249, 250) if i % 2 == 0 else (255, 255, 255)

        pdf.set_fill_color(*bg)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(col_w[0], 6.5, f"  {row['Feature']}", fill=True, border="LB")
        pdf.cell(col_w[1], 6.5, f"{val:+.4f}",         fill=True, border="B",  align="C")
        pdf.set_text_color(*dir_colour)
        pdf.cell(col_w[2], 6.5, direction,              fill=True, border="RB", align="C")
        pdf.set_text_color(40, 40, 40)
        pdf.ln()

    pdf.ln(7)

    # ── Section 4: Recommended Action ────────────────────────────────────────
    _section_header(pdf, "4.   Recommended Action")

    # Pastel version of status colour for the action box background
    pastel = tuple(min(c + 185, 255) for c in colour)
    action = RECOMMENDED_ACTIONS.get(status, "Review engine data manually.")
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(40, 40, 40)

    # Split action text into lines so we can draw each row as two cells side by side:
    # a narrow coloured strip (4mm) + the text cell. This avoids the accent line
    # overflow bug where line() spans two pages when text wraps to a new page.
    pdf.set_fill_color(*colour)
    accent_w = 4
    text_w = 186

    # multi_cell does not return lines, so we measure manually
    # Use a temp FPDF to get wrapped lines, then draw row by row
    lines = _wrap_text(pdf, action, text_w - 4, font="Helvetica", style="B", size=10)
    row_h = 7
    for line in lines:
        pdf.set_fill_color(*colour)
        pdf.cell(accent_w, row_h, "", fill=True, ln=False)
        pdf.set_fill_color(*pastel)
        pdf.cell(text_w, row_h, f"  {line}", fill=True, ln=True)

    pdf.ln(4)

    # ── Return as bytes ───────────────────────────────────────────────────────
    return bytes(pdf.output(dest="S"))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _wrap_text(pdf: FPDF, text: str, width: float, font: str, style: str, size: float) -> list:
    """
    Returns a list of lines that fit within `width` mm using the given font settings.
    fpdf's multi_cell handles wrapping internally but doesn't expose the lines.
    We replicate it here by measuring word-by-word so we can draw each line manually.
    """
    pdf.set_font(font, style, size)
    words = text.split()
    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if pdf.get_string_width(candidate) <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _section_header(pdf: FPDF, title: str):
    """
    DIN-style section header: dark background, white text, full width.
    Section numbers are part of the title string passed in (e.g. '1.   Key Metrics').
    """
    pdf.set_fill_color(55, 65, 81)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 8, f"  {title}", fill=True, ln=True)
    pdf.ln(4)