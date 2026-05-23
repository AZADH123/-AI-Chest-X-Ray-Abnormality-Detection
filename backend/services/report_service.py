"""
backend/services/report_service.py
────────────────────────────────────
Generate structured JSON detection reports and optional PDF exports.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger

from backend.models.schemas import DetectionItem, DetectionReport

REPORTS_DIR = Path("outputs/reports")

# Severity risk messaging
SEVERITY_MESSAGES = {
    "high":    "High-confidence finding. Radiologist review strongly recommended.",
    "medium":  "Moderate-confidence finding. Follow-up imaging may be warranted.",
    "low":     "Low-confidence finding. May require clinical correlation.",
    "unknown": "Finding detected. Confidence undetermined.",
}

CLASS_RISK_MAP = {
    "Nodule/Mass":        "⚠ Potential lung mass — priority review",
    "Pneumothorax":       "🚨 Possible pneumothorax — urgent review",
    "Cardiomegaly":       "⚠ Cardiomegaly suspected",
    "Consolidation":      "ℹ Consolidation detected — possible infection/pneumonia",
    "Pleural effusion":   "ℹ Pleural effusion noted",
    "Pleural thickening": "ℹ Pleural thickening detected",
    "Pulmonary fibrosis": "ℹ Fibrotic changes noted",
    "Lung Opacity":       "ℹ Opacity detected",
    "Infiltration":       "ℹ Infiltrative pattern noted",
    "Atelectasis":        "ℹ Atelectasis detected",
    "No finding":         "✅ No significant findings",
}


class ReportService:
    """Generate structured detection reports from inference results."""

    def __init__(self, reports_dir: str | Path = REPORTS_DIR):
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def create_report(
        self,
        file_id: str,
        filename: str,
        detections: list[DetectionItem],
        inference_ms: float = 0.0,
        demo_mode: bool = False,
    ) -> DetectionReport:
        """
        Create a structured DetectionReport.

        Args:
            file_id:      Unique file identifier.
            filename:     Original filename.
            detections:   List of DetectionItem.
            inference_ms: Inference time.
            demo_mode:    Whether results are from demo mode.

        Returns:
            DetectionReport instance.
        """
        timestamp = datetime.now(timezone.utc).isoformat()

        # ── Build summary text ────────────────────────────────────────────
        summary = self._build_summary(detections, demo_mode)

        # ── Build metrics dict ────────────────────────────────────────────
        metrics = {
            "total_detections": len(detections),
            "high_confidence":  sum(1 for d in detections if d.severity == "high"),
            "medium_confidence": sum(1 for d in detections if d.severity == "medium"),
            "low_confidence":   sum(1 for d in detections if d.severity == "low"),
            "inference_time_ms": round(inference_ms, 2),
            "demo_mode":        demo_mode,
            "classes_detected": list({d.class_name for d in detections}),
        }

        report = DetectionReport(
            file_id        = file_id,
            filename       = filename,
            timestamp      = timestamp,
            detections     = detections,
            num_detections = len(detections),
            summary        = summary,
            metrics        = metrics,
        )

        # ── Save to JSON ──────────────────────────────────────────────────
        self._save_json(report, file_id)

        return report

    def _build_summary(self, detections: list[DetectionItem], demo_mode: bool) -> str:
        if demo_mode:
            prefix = "[DEMO MODE — not a real analysis] "
        else:
            prefix = ""

        if not detections:
            return f"{prefix}No abnormalities detected. The X-ray appears within normal limits based on AI screening."

        # Group by class
        by_class: dict[str, list] = {}
        for d in detections:
            by_class.setdefault(d.class_name, []).append(d.confidence)

        lines = [
            f"{prefix}AI screening detected {len(detections)} finding(s) across "
            f"{len(by_class)} class(es):\n"
        ]

        for cls_name, confs in sorted(by_class.items(), key=lambda x: -max(x[1])):
            avg_conf = sum(confs) / len(confs)
            risk_note = CLASS_RISK_MAP.get(cls_name, "ℹ Finding noted")
            lines.append(f"  • {cls_name} ({len(confs)}x, avg conf {avg_conf:.0%}): {risk_note}")

        lines.append(
            "\n⚕ DISCLAIMER: This is an AI-assisted screening tool intended for "
            "educational and research purposes only. It is NOT a substitute for "
            "professional radiological evaluation. Please consult a qualified radiologist."
        )

        return "\n".join(lines)

    def _save_json(self, report: DetectionReport, file_id: str) -> None:
        """Save report as JSON to the reports directory."""
        out_path = self.reports_dir / f"{file_id}_report.json"
        report_dict = report.model_dump()
        # Convert DetectionItem objects
        report_dict["detections"] = [
            {
                "class_id":   d.class_id,
                "class_name": d.class_name,
                "confidence": round(d.confidence, 4),
                "severity":   d.severity,
                "bbox": {
                    "x1": round(d.bbox.x1, 1),
                    "y1": round(d.bbox.y1, 1),
                    "x2": round(d.bbox.x2, 1),
                    "y2": round(d.bbox.y2, 1),
                },
            }
            for d in report.detections
        ]
        with open(out_path, "w") as f:
            json.dump(report_dict, f, indent=2, default=str)
        logger.debug(f"Report saved: {out_path}")

    def get_report(self, file_id: str) -> Optional[dict]:
        """Load a previously saved report by file_id."""
        report_path = self.reports_dir / f"{file_id}_report.json"
        if not report_path.exists():
            return None
        with open(report_path) as f:
            return json.load(f)

    def generate_pdf(self, file_id: str, annotated_image_path: Optional[Path] = None) -> Optional[Path]:
        """
        Generate a PDF report (requires reportlab).
        Returns path to PDF or None if reportlab not available.
        """
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
            )
            from reportlab.lib.styles import getSampleStyleSheet
        except ImportError:
            logger.warning("reportlab not installed. PDF generation unavailable.")
            return None

        report_data = self.get_report(file_id)
        if not report_data:
            logger.error(f"No report found for file_id: {file_id}")
            return None

        pdf_path = self.reports_dir / f"{file_id}_report.pdf"
        doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
        styles = getSampleStyleSheet()
        story = []

        # Title
        story.append(Paragraph("AI Chest X-Ray Screening Report", styles["Title"]))
        story.append(Spacer(1, 12))

        # Meta
        story.append(Paragraph(f"File: {report_data.get('filename', 'Unknown')}", styles["Normal"]))
        story.append(Paragraph(f"Date: {report_data.get('timestamp', '')}", styles["Normal"]))
        story.append(Spacer(1, 12))

        # Summary
        story.append(Paragraph("Summary", styles["Heading2"]))
        story.append(Paragraph(report_data.get("summary", ""), styles["Normal"]))
        story.append(Spacer(1, 12))

        # Detections table
        detections = report_data.get("detections", [])
        if detections:
            story.append(Paragraph("Detected Findings", styles["Heading2"]))
            data = [["Class", "Confidence", "Severity", "Bounding Box"]]
            for d in detections:
                bbox = d["bbox"]
                data.append([
                    d["class_name"],
                    f"{d['confidence']:.1%}",
                    d["severity"].upper(),
                    f"({bbox['x1']:.0f},{bbox['y1']:.0f}) → ({bbox['x2']:.0f},{bbox['y2']:.0f})",
                ])
            table = Table(data, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
                ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
                ("GRID",       (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE",   (0, 0), (-1, -1), 9),
            ]))
            story.append(table)

        # Disclaimer
        story.append(Spacer(1, 20))
        story.append(Paragraph(
            "DISCLAIMER: This report is generated by an AI-assisted screening system "
            "for educational and research purposes only. It is not intended to replace "
            "professional medical diagnosis. Always consult a qualified radiologist.",
            styles["Italic"],
        ))

        doc.build(story)
        logger.info(f"PDF report saved: {pdf_path}")
        return pdf_path
