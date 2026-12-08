"""
TRAFFIX AI: E-Challan Notice Generator.
Creates official, legally formatted PDF citations and JSON data records under
The Motor Vehicles (Amendment) Act, 2019 (Sections 129, 194D, 128, 194C).
Includes embedded photographic evidence crops and scannable Parivahan payment QR code.
"""

import os
import io
import json
import cv2
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.barcode.qr import QrCodeWidget


def create_qr_drawing(payment_url: str, size: float = 65.0) -> Drawing:
    """Create a scaled ReportLab Drawing containing a scannable 2D QR code."""
    qr_code = QrCodeWidget(payment_url)
    bounds = qr_code.getBounds()
    w = bounds[2] - bounds[0]
    h = bounds[3] - bounds[1]
    d = Drawing(size, size, transform=[size / w, 0, 0, size / h, 0, 0])
    d.add(qr_code)
    return d


def bgr_to_rl_image(bgr_img, target_w=2.0*inch, target_h=1.4*inch):
    """Safely convert OpenCV BGR numpy array to ReportLab Flowable Image."""
    if bgr_img is None or not hasattr(bgr_img, 'size') or bgr_img.size == 0:
        return None
    try:
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        is_success, buffer = cv2.imencode(".jpg", rgb_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not is_success:
            return None
        img_io = io.BytesIO(buffer.tobytes())
        rl_img = RLImage(img_io, width=target_w, height=target_h)
        return rl_img
    except Exception:
        return None


def generate_challan_pdf(challan_info: dict, evidence_scene_bgr=None, evidence_head_bgr=None, evidence_plate_bgr=None) -> bytes:
    """
    Generate an official E-Challan PDF notice as bytes.
    Features:
    - Official Ministry & Traffic Police header
    - Bounding telemetry & vehicle registration details
    - Itemized statutory violation schedule (Sec 129 / 194D)
    - Forensic evidence matrix (Full Scene Context, Violator Head, Number Plate)
    - Dynamic Parivahan portal payment QR Code
    """
    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'TitleStyle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=19,
        alignment=1,  # Center
        textColor=colors.HexColor('#0f172a')
    )
    subtitle_style = ParagraphStyle(
        'SubtitleStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        alignment=1,
        textColor=colors.HexColor('#475569')
    )
    badge_style = ParagraphStyle(
        'BadgeStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        alignment=1,
        textColor=colors.HexColor('#dc2626')
    )
    cell_label = ParagraphStyle(
        'CellLabel',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=12,
        textColor=colors.HexColor('#1e293b')
    )
    cell_val = ParagraphStyle(
        'CellVal',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12,
        textColor=colors.HexColor('#334155')
    )
    legal_notice_style = ParagraphStyle(
        'LegalStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#475569')
    )

    story = []

    # 1. Header
    story.append(Paragraph("MINISTRY OF ROAD TRANSPORT & HIGHWAYS • GOVERNMENT OF INDIA", subtitle_style))
    story.append(Paragraph("TRAFFIC MANAGEMENT DIVISION • AUTOMATED E-CHALLAN SENTINEL", title_style))
    story.append(Paragraph("STATUTORY NOTICE OF TRAFFIC VIOLATION (FORM VII - MV ACT 2019)", badge_style))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#dc2626'), spaceBefore=2, spaceAfter=8))

    # 2. Meta Table with QR Code
    challan_id = challan_info.get("challan_id", "CH-2026-000000")
    timestamp = challan_info.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    veh_num = challan_info.get("vehicle_number", "UNKNOWN")
    jurisdiction = challan_info.get("state_jurisdiction", "Traffic Management Division")
    total_fine = challan_info.get("total_fine", 1000)

    payment_url = f"https://echallan.parivahan.gov.in/payment?id={challan_id}&veh={veh_num.replace(' ', '')}"
    qr_drawing = create_qr_drawing(payment_url, size=65.0)

    read_score = challan_info.get("readability_score")
    read_str = f" • Readability: {read_score:.1f}%" if read_score is not None else ""

    meta_data = [
        [
            Paragraph("Challan Citation No:", cell_label), Paragraph(f"<b>{challan_id}</b>", cell_val),
            Paragraph("Issue Date & Time:", cell_label), Paragraph(timestamp, cell_val),
            qr_drawing
        ],
        [
            Paragraph("Vehicle Reg. Number:", cell_label), Paragraph(f"<b><font color='#dc2626' size=10>{veh_num}</font></b>", cell_val),
            Paragraph("RTO Jurisdiction:", cell_label), Paragraph(jurisdiction, cell_val),
            Paragraph("<font size=7 color='#64748b'>Scan to Pay UPI / Parivahan</font>", legal_notice_style)
        ],
        [
            Paragraph("Enforcement Node:", cell_label), Paragraph("TRAFFIX Sentinel Node #04 (Optical Edge)", cell_val),
            Paragraph("Detection Algorithm:", cell_label), Paragraph(f"YOLOv8 + OCR{read_str}", cell_val),
            Paragraph(f"<font size=7 color='#dc2626'><b>₹ {total_fine:,} DUE</b></font>", cell_label)
        ]
    ]

    meta_table = Table(meta_data, colWidths=[1.3*inch, 2.0*inch, 1.3*inch, 1.8*inch, 1.0*inch])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#cbd5e1')),
        ('INNERGRID', (0, 0), (-2, -1), 0.5, colors.HexColor('#e2e8f0')),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('SPAN', (4, 0), (4, 0)),
        ('ALIGN', (4, 0), (4, -1), 'CENTER'),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # 3. Violation Details Table
    story.append(Paragraph("<b>VIOLATION DETAILS & STATUTORY PROVISIONS</b>", cell_label))
    story.append(Spacer(1, 4))

    viol_rows = [
        [
            Paragraph("<b>Violation Description</b>", cell_label),
            Paragraph("<b>Applicable Section / Statute</b>", cell_label),
            Paragraph("<b>Statutory Penalty</b>", cell_label)
        ]
    ]

    for v in challan_info.get("violations", []):
        viol_rows.append([
            Paragraph(f"<b>{v.get('title')}</b><br/><font size=7 color='#64748b'>{v.get('license_action', '')}</font>", cell_val),
            Paragraph(v.get('statute', 'MV Act 2019'), cell_val),
            Paragraph(f"<b>₹ {v.get('penalty_amount', 1000):,.2f}</b>", cell_val),
        ])

    viol_rows.append([
        Paragraph("<b>TOTAL COMPOUNDING FINE AMOUNT</b>", cell_label),
        Paragraph("<i>Payable within 60 days of citation issuance</i>", legal_notice_style),
        Paragraph(f"<b><font size=11 color='#dc2626'>₹ {total_fine:,.2f}</font></b>", cell_label),
    ])

    viol_table = Table(viol_rows, colWidths=[3.2*inch, 2.8*inch, 1.4*inch])
    viol_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f1f5f9')),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#fef2f2')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#cbd5e1')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('ALIGN', (2, 0), (2, -1), 'RIGHT'),
    ]))
    story.append(viol_table)
    story.append(Spacer(1, 10))

    # 4. Photographic Evidence Section
    story.append(Paragraph("<b>FORENSIC SENSOR & OPTICAL EVIDENCE RECORD</b>", cell_label))
    story.append(Spacer(1, 4))

    # Default to crops from challan_info if not directly passed
    if evidence_head_bgr is None and "head_crop" in challan_info:
        evidence_head_bgr = challan_info["head_crop"]
    if evidence_plate_bgr is None and "plate_crop" in challan_info:
        evidence_plate_bgr = challan_info["plate_crop"]

    rl_scene = bgr_to_rl_image(evidence_scene_bgr, target_w=3.2*inch, target_h=1.55*inch)
    rl_head = bgr_to_rl_image(evidence_head_bgr, target_w=1.7*inch, target_h=1.55*inch)
    rl_plate = bgr_to_rl_image(evidence_plate_bgr, target_w=2.0*inch, target_h=1.0*inch)

    row_headers = [
        Paragraph("<b>Scene Camera Context</b>", legal_notice_style),
        Paragraph("<b>Violator Crop (No Helmet)</b>", legal_notice_style),
        Paragraph(f"<b>Registration Plate Crop{f' (Readability {read_score:.1f}%)' if read_score is not None else ''}</b>", legal_notice_style)
    ]

    row_images = [
        rl_scene if rl_scene else Paragraph("Context Frame Cached", cell_val),
        rl_head if rl_head else Paragraph("Violator Crop Available", cell_val),
        rl_plate if rl_plate else Paragraph("Plate Image Available", cell_val)
    ]

    ev_table = Table([row_headers, row_images], colWidths=[3.4*inch, 1.8*inch, 2.2*inch])
    ev_table.setStyle(TableStyle([
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#cbd5e1')),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f8fafc')),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(ev_table)
    story.append(Spacer(1, 10))

    # 5. Statutory Legal Notice & Instructions
    notice_text = (
        "<b>STATUTORY LEGAL NOTICE:</b> In exercise of the powers conferred by Section 129 read with Section 194D "
        "of The Motor Vehicles (Amendment) Act 2019, any person riding a motorcycle without protective headgear conforming "
        "to Bureau of Indian Standards (BIS) specifications is liable to pay a compounding fine of INR 1,000/- and shall be disqualified "
        "from holding a driving license for a period of three months. This notice is issued under Section 133 of the MV Act. "
        "Payment must be remitted within 60 days via echallan.parivahan.gov.in or authorized Virtual Courts. "
        "Non-compliance will result in summons under Section 174 IPC."
    )
    story.append(Paragraph(notice_text, legal_notice_style))
    story.append(Spacer(1, 10))

    # 6. Official Digital Signature Block
    sig_data = [
        [
            Paragraph("Digitally Verified by: <b>TRAFFIX Sentinel Automated Vision Node</b>", legal_notice_style),
            Paragraph("Competent Authority:<br/><b>Superintendent of Police (Traffic Enforcement)</b>", cell_val)
        ]
    ]
    sig_table = Table(sig_data, colWidths=[4.4*inch, 3.0*inch])
    sig_table.setStyle(TableStyle([
        ('ALIGN', (1, 0), (1, 0), 'RIGHT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(sig_table)

    doc.build(story)
    return pdf_buffer.getvalue()
