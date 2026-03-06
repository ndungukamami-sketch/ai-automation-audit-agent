"""
main.py — FastAPI application entry point.

Starts the AI Automation Audit Agent API server.

Usage:
    python main.py
    # or
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from loguru import logger

from api.routes import router
from config import settings


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────

logger.remove()
logger.add(
    sys.stderr,
    level=settings.log_level,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
)

if settings.log_file:
    logger.add(
        settings.log_file,
        level=settings.log_level,
        rotation="10 MB",
        retention="7 days",
    )


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI application
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.api_title,
    description=(
        "AI-powered workflow analysis and automation opportunity detection. "
        "Upload SOPs, transcripts, and operational documents to generate "
        "automation blueprints for Make.com, Zapier, Airtable, and more."
    ),
    version=settings.api_version,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=[
        {"name": "Analysis", "description": "Document upload and workflow analysis"},
        {"name": "Reports", "description": "Saved report management"},
        {"name": "System", "description": "Health check and system management"},
        {"name": "Demo", "description": "Demo endpoints for quick testing"},
    ],
)

# CORS middleware — allow Streamlit UI to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins + ["*"],  # Tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(router, prefix="")


# ─────────────────────────────────────────────────────────────────────────────
# Root endpoint — simple landing page
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>AI Automation Audit Agent</title>
        <style>
            body { font-family: -apple-system, sans-serif; max-width: 700px; margin: 60px auto; padding: 0 20px; }
            h1 { color: #1a1a2e; }
            .badge { display: inline-block; padding: 4px 10px; background: #e8f5e9; border-radius: 12px; font-size: 13px; color: #2e7d32; margin: 4px; }
            a { color: #1565c0; text-decoration: none; }
            a:hover { text-decoration: underline; }
            .card { background: #f8f9fa; padding: 16px; border-radius: 8px; margin: 12px 0; }
        </style>
    </head>
    <body>
        <h1>🤖 AI Automation Audit Agent</h1>
        <p>Intelligent workflow analysis and automation opportunity detection.</p>

        <div class="card">
            <strong>Quick Links</strong><br><br>
            <a href="/docs">📘 API Documentation (Swagger)</a><br>
            <a href="/redoc">📗 API Documentation (ReDoc)</a><br>
            <a href="/health">💚 Health Check</a><br>
            <a href="/demo">🎬 Run Demo Analysis</a><br>
            <a href="/reports">📋 List Reports</a>
        </div>

        <div class="card">
            <strong>Supported File Types</strong><br><br>
            <span class="badge">PDF</span>
            <span class="badge">DOCX</span>
            <span class="badge">TXT</span>
            <span class="badge">Markdown</span>
            <span class="badge">CSV</span>
            <span class="badge">HTML (Notion)</span>
        </div>

        <div class="card">
            <strong>Quick Start</strong>
            <pre style="background:#fff; padding:10px; border-radius:4px; font-size:13px;">
curl -X POST http://localhost:8000/analyze \\
  -F "files=@your_sop.pdf" \\
  -F "company_context=15-person SaaS company using HubSpot and Slack"
            </pre>
        </div>

        <p style="color:#888; font-size:13px;">
            Version """ + settings.api_version + """ | 
            <a href="https://github.com/yourusername/ai-automation-audit-agent">GitHub</a>
        </p>
    </body>
    </html>
    """


# ─────────────────────────────────────────────────────────────────────────────
# Startup / Shutdown events
# ─────────────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """Initialize directories and log startup info."""
    os.makedirs(settings.reports_dir, exist_ok=True)
    os.makedirs(settings.uploads_dir, exist_ok=True)
    os.makedirs(settings.chroma_persist_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("🤖 AI Automation Audit Agent starting up")
    logger.info(f"   Model:      {settings.openai_model}")
    logger.info(f"   Embeddings: {settings.embedding_model}")
    logger.info(f"   Vector DB:  {settings.chroma_persist_dir}")
    logger.info(f"   Reports:    {settings.reports_dir}")
    logger.info(f"   API Docs:   http://{settings.api_host}:{settings.api_port}/docs")
    logger.info("=" * 60)

    if not settings.openai_api_key:
        logger.warning(
            "⚠️  OPENAI_API_KEY is not set. "
            "Set it in your .env file or environment variables. "
            "For Ollama, set OPENAI_BASE_URL=http://localhost:11434/v1"
        )


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("AI Automation Audit Agent shutting down.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level=settings.log_level.lower(),
    )
