"""CSV + PDF research-report generation."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak


def _table(df: pd.DataFrame, max_rows=25, float_fmt="{:.3f}"):
    df = df.head(max_rows).copy()
    data = [list(map(str, df.columns))] + [[float_fmt.format(v) if isinstance(v, float) else str(v) for v in r] for r in df.to_numpy()]
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#264653")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), 7), ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f4")])]))
    return t


def build_pdf(path: str, title: str, sections: list[dict]):
    """sections: [{"heading": str, "text": str, "table": DataFrame|None, "image": path|None}, ...]"""
    st = getSampleStyleSheet()
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm)
    story = [Paragraph(title, st["Title"]), Spacer(1, 0.3 * cm)]
    for s in sections:
        story.append(Paragraph(s["heading"], st["Heading2"]))
        if s.get("text"):
            for para in str(s["text"]).split("\n\n"):
                story += [Paragraph(para.replace("\n", "<br/>"), st["BodyText"]), Spacer(1, 0.15 * cm)]
        if s.get("table") is not None and len(s["table"]):
            story += [_table(s["table"]), Spacer(1, 0.2 * cm)]
        if s.get("image") and Path(s["image"]).exists():
            story += [Image(s["image"], width=15 * cm, height=15 * cm * 0.6, kind="proportional"), Spacer(1, 0.3 * cm)]
    doc.build(story)
    return path


def export_tables(tables: dict[str, pd.DataFrame], outdir: str):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(Path(outdir) / f"{name}.csv", index=False)
