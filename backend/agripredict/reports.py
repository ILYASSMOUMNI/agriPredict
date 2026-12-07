from io import BytesIO
from xml.sax.saxutils import escape

from PIL import Image as PillowImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .guidance import advice_for
from .schemas import AnalysisDetail

GREEN = colors.HexColor("#20523C")
TEXT = colors.HexColor("#1B2D25")
MUTED = colors.HexColor("#4E6256")
BG = colors.HexColor("#F3F6EE")
STATUS = {"pending": "À vérifier", "monitor": "À surveiller", "resolved": "Clôturée"}


def analysis_report(detail: AnalysisDetail, photo: bytes | None) -> bytes:
    result = detail.diagnosis
    destination = BytesIO()
    doc = SimpleDocTemplate(
        destination, pagesize=A4, rightMargin=48, leftMargin=48,
        topMargin=62, bottomMargin=58, title="AgriPredict - Rapport d’analyse",
        author="AgriPredict",
    )
    heading = ParagraphStyle("heading", fontName="Helvetica-Bold", fontSize=24, leading=27, textColor=TEXT)
    title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=GREEN)
    body = ParagraphStyle("body", fontSize=10, leading=15, textColor=TEXT, splitLongWords=True)
    muted = ParagraphStyle("muted", parent=body, textColor=MUTED, alignment=TA_LEFT)

    def paragraph(text, style=body):
        return Paragraph(escape(text).replace("\n", "<br/>"), style)

    score = "—"
    if result.confidence is not None:
        score = f"{result.confidence * 100:.2f} %".replace(".", ",")
        if result.confidence < 1 and score == "100,00 %":
            score = "> 99,99 %"
    result_type = "Simulation" if result.model.mode == "demo" else "Analyse incertaine" if result.uncertain else "Prédiction"
    rows = [
        ("Parcelle", result.plot or "Non renseignée"),
        ("Date (UTC)", result.created_at.strftime("%d/%m/%Y à %H:%M")),
        ("Statut de suivi", STATUS[detail.review.status]),
        ("Type de résultat", result_type),
        ("Score du modèle", score),
        ("Modèle", result.model.name or "—"),
        ("Version", result.model.version or "—"),
        ("Fichier", result.filename),
    ]
    table = Table([[paragraph(key, muted), paragraph(value)] for key, value in rows], colWidths=[125, doc.width - 125])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 11),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story = [
        paragraph("Rapport d’analyse foliaire", heading), Spacer(1, 10),
        paragraph(result.label, title), Spacer(1, 14), table, Spacer(1, 16),
    ]
    if photo:
        image = BytesIO(photo)
        with PillowImage.open(image) as source:
            width, height = source.size
        image.seek(0)
        ratio = min(doc.width / width, 155 / height)
        story += [Image(image, width * ratio, height * ratio, hAlign="LEFT"), Spacer(1, 12)]
    advice = detail.guidance or advice_for(result.class_id, uncertain=result.uncertain)
    story += [
        paragraph("Notes de suivi", title), Spacer(1, 6),
        paragraph(detail.review.note or "Aucune note saisie."),
        Spacer(1, 14),
        paragraph(f"Plan d’action agronomique ({advice.urgency_label})", title), Spacer(1, 6),
        paragraph(advice.summary), Spacer(1, 6),
        paragraph("Actions immédiates : " + " · ".join(advice.immediate_actions)), Spacer(1, 4),
        paragraph("Traitements biologiques / préventifs : " + " · ".join(advice.biological_treatments)),
    ]
    if detail.feedback:
        verdict = (
            "Prédiction confirmée par l’expert"
            if detail.feedback.is_correct
            else f"Corrigée par l’expert → {detail.feedback.true_label}"
        )
        story += [
            Spacer(1, 12),
            paragraph("Validation expert (Human-in-the-Loop)", title), Spacer(1, 4),
            paragraph(verdict + (f" · {detail.feedback.comment}" if detail.feedback.comment else "")),
        ]

    def page_furniture(canvas, document):
        canvas.setFillColor(GREEN)
        canvas.setFont("Helvetica-Bold", 12)
        canvas.drawString(48, A4[1] - 37, "AgriPredict")
        canvas.setStrokeColor(colors.HexColor("#D8E1D5"))
        canvas.line(48, 46, A4[0] - 48, 46)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(48, 32, f"Analyse {result.id[:8]} - tomate")
        canvas.drawRightString(A4[0] - 48, 32, f"Page {document.page}")

    doc.build(story, onFirstPage=page_furniture, onLaterPages=page_furniture)
    return destination.getvalue()
