"""
api/routes.py

FastAPI route definitions for the Automation Audit Agent API.

Endpoints:
  POST /analyze         — Upload docs and run full audit
  GET  /reports         — List all saved reports
  GET  /reports/{id}    — Get a specific report
  DELETE /reports/{id}  — Delete a report
  POST /reset           — Clear the vector store
  GET  /health          — Health check
"""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel

from agents.automation_detector import AutomationDetector
from agents.blueprint_generator import BlueprintGenerator
from agents.workflow_analyzer import WorkflowAnalysis, WorkflowAnalyzer
from config import settings
from ingestion.document_loader import DocumentLoader
from ingestion.embedding_pipeline import EmbeddingPipeline

router = APIRouter()

# ─────────────────────────────────────────────────────────────────────────────
# Singletons (initialized once per process)
# ─────────────────────────────────────────────────────────────────────────────

_loader = DocumentLoader()
_pipeline = EmbeddingPipeline()
_analyzer = WorkflowAnalyzer(vector_store=_pipeline.vector_store)
_detector = AutomationDetector()
_blueprint_gen = BlueprintGenerator()

# Ensure reports directory exists
os.makedirs(settings.reports_dir, exist_ok=True)
os.makedirs(settings.uploads_dir, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Response models
# ─────────────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str
    vector_store_doc_count: int
    model: str


class AnalyzeResponse(BaseModel):
    report_id: str
    status: str
    message: str
    files_processed: int
    chunks_embedded: int


class ReportSummary(BaseModel):
    report_id: str
    generated_at: str
    company_context: str
    total_automations: int
    total_hours_saved_per_week: float
    file_path: str


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check API health and vector store status."""
    return HealthResponse(
        status="ok",
        version=settings.api_version,
        timestamp=datetime.utcnow().isoformat() + "Z",
        vector_store_doc_count=_pipeline.get_document_count(),
        model=settings.openai_model,
    )


@router.post("/analyze", tags=["Analysis"])
async def analyze_workflows(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(..., description="SOP, transcript, CSV, or Notion export files"),
    company_context: str = Form(
        default="",
        description="Free-text context about the company, team, and tools used",
    ),
    platforms: str = Form(
        default="make.com,zapier",
        description="Comma-separated target platforms: make.com,zapier,n8n,native",
    ),
    reset_store: bool = Form(
        default=False,
        description="If true, clears existing documents before ingesting",
    ),
):
    """
    Upload workflow documents and run the full AI automation audit.

    Accepts: PDF, DOCX, TXT, MD, CSV, HTML files
    Returns: Structured JSON report with pain points, opportunities, and blueprints.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    # Optionally reset the vector store
    if reset_store:
        _pipeline.reset()
        logger.info("Vector store reset before new analysis.")

    # Step 1: Ingest documents
    total_chunks = 0
    processed_files = 0
    all_documents = []

    for upload_file in files:
        try:
            content = await upload_file.read()
            filename = upload_file.filename or "unknown_file"
            logger.info(f"Processing: {filename} ({len(content)} bytes)")

            # Load document
            docs = _loader.load_bytes(content, filename, upload_file.content_type)
            all_documents.extend(docs)

            # Embed into vector store
            chunks = _pipeline.embed_documents(docs)
            total_chunks += chunks
            processed_files += 1

            logger.info(f"Embedded {chunks} chunks from {filename}")

        except Exception as e:
            logger.error(f"Failed to process {upload_file.filename}: {e}")
            raise HTTPException(
                status_code=422,
                detail=f"Failed to process '{upload_file.filename}': {str(e)}",
            )

    if processed_files == 0:
        raise HTTPException(status_code=422, detail="No files were successfully processed.")

    # Step 2: Pre-analysis detection scan
    logger.info("Running automation signal detection...")
    detection_report = _detector.detect(all_documents)
    readiness_score = _detector.score_automation_readiness(detection_report)

    # Step 3: LLM workflow analysis
    logger.info("Running LLM workflow analysis...")
    target_platforms = [p.strip() for p in platforms.split(",")]

    try:
        analysis: WorkflowAnalysis = _analyzer.analyze(
            company_context=company_context,
            target_platforms=target_platforms,
        )
    except Exception as e:
        logger.error(f"LLM analysis failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"LLM analysis failed: {str(e)}. Check your OPENAI_API_KEY.",
        )

    # Step 4: Generate Make.com blueprints
    if settings.enable_blueprint_generation:
        blueprints = _blueprint_gen.generate_all(analysis.automation_opportunities)
        analysis.make_blueprints = blueprints

    # Step 5: Attach detection metadata to report
    full_report = {
        **analysis.model_dump(),
        "detection_signals": detection_report.to_summary_dict(),
        "automation_readiness": readiness_score,
        "files_analyzed": [f.filename for f in files],
        "chunks_embedded": total_chunks,
    }

    # Step 6: Persist report
    report_path = _save_report(analysis.report_id, full_report)
    logger.info(f"Report saved: {report_path}")

    return JSONResponse(content=full_report)


@router.get("/reports", tags=["Reports"])
async def list_reports():
    """List all saved analysis reports."""
    reports_dir = Path(settings.reports_dir)
    reports = []

    for report_file in sorted(reports_dir.glob("*.json"), reverse=True):
        try:
            with open(report_file) as f:
                data = json.load(f)
            reports.append(
                {
                    "report_id": data.get("report_id", report_file.stem),
                    "generated_at": data.get("generated_at", ""),
                    "company_context": data.get("company_context", "")[:100],
                    "total_automations": data.get("total_automations_identified", 0),
                    "total_hours_saved": data.get("total_estimated_hours_saved_per_week", 0),
                    "file": report_file.name,
                }
            )
        except Exception as e:
            logger.warning(f"Could not read report {report_file.name}: {e}")

    return {"reports": reports, "total": len(reports)}


@router.get("/reports/{report_id}", tags=["Reports"])
async def get_report(report_id: str):
    """Retrieve a specific analysis report by ID."""
    report_path = Path(settings.reports_dir) / f"{report_id}.json"

    if not report_path.exists():
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found.")

    with open(report_path) as f:
        data = json.load(f)

    return JSONResponse(content=data)


@router.delete("/reports/{report_id}", tags=["Reports"])
async def delete_report(report_id: str):
    """Delete a specific report."""
    report_path = Path(settings.reports_dir) / f"{report_id}.json"

    if not report_path.exists():
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found.")

    os.remove(report_path)
    return {"status": "deleted", "report_id": report_id}


@router.post("/reset", tags=["System"])
async def reset_vector_store():
    """Clear all documents from the vector store."""
    try:
        _pipeline.reset()
        return {
            "status": "ok",
            "message": "Vector store cleared successfully.",
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reset failed: {str(e)}")


@router.get("/demo", tags=["Demo"])
async def run_demo():
    """
    Run a demo analysis using the built-in sample SOP.
    Does not require file upload — useful for quick testing.
    """
    sample_path = Path("examples/sample_sop.txt")
    if not sample_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Sample SOP not found. Run from the project root directory.",
        )

    with open(sample_path, "rb") as f:
        content = f.read()

    docs = _loader.load_bytes(content, "sample_sop.txt", "text/plain")
    _pipeline.reset()
    _pipeline.embed_documents(docs)

    analysis = _analyzer.analyze(
        company_context=(
            "AcmeCorp is a 15-person B2B SaaS company. We use HubSpot, Slack, "
            "Google Sheets, Gmail, and Notion. Our sales and onboarding processes "
            "involve significant manual effort."
        )
    )

    if settings.enable_blueprint_generation:
        analysis.make_blueprints = _blueprint_gen.generate_all(
            analysis.automation_opportunities
        )

    return JSONResponse(content=analysis.model_dump())


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def _save_report(report_id: str, report_data: dict) -> str:
    """Save report JSON to disk and return the file path."""
    path = Path(settings.reports_dir) / f"{report_id}.json"
    with open(path, "w") as f:
        json.dump(report_data, f, indent=2, default=str)
    return str(path)
