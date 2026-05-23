"""
backend/api/routes/report.py
──────────────────────────────
GET /api/report/{file_id} — Retrieve structured detection report.
GET /api/report/{file_id}/pdf — Download PDF report.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from backend.core.dependencies import get_report_service
from backend.models.schemas import DetectionReport
from backend.services.report_service import ReportService

router = APIRouter()


@router.get("/report/{file_id}", response_model=DetectionReport, summary="Get detection report (JSON)")
async def get_report(
    file_id: str,
    report_service: ReportService = Depends(get_report_service),
):
    """
    Retrieve the structured JSON detection report for a given file_id.
    The report is automatically created when /predict is called.
    """
    report_data = report_service.get_report(file_id)
    if report_data is None:
        raise HTTPException(
            status_code=404,
            detail=f"No report found for file_id: {file_id}. Run /predict first.",
        )
    return report_data


@router.get("/report/{file_id}/pdf", summary="Download PDF report")
async def get_pdf_report(
    file_id: str,
    report_service: ReportService = Depends(get_report_service),
):
    """
    Generate and download a PDF version of the detection report.
    Requires reportlab: pip install reportlab
    """
    pdf_path = report_service.generate_pdf(file_id)
    if pdf_path is None:
        raise HTTPException(
            status_code=501,
            detail="PDF generation unavailable. Install reportlab: pip install reportlab",
        )
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF report not found.")

    return FileResponse(
        path         = str(pdf_path),
        media_type   = "application/pdf",
        filename     = f"xray_report_{file_id[:8]}.pdf",
    )
