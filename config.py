"""
config.py — Centralized configuration using pydantic-settings.
All settings are loaded from environment variables or .env file.
"""

from functools import lru_cache
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM Configuration ─────────────────────────────────────────
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_model: str = Field(default="gpt-4o", description="LLM model name")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="LLM base URL (override for Ollama, LM Studio, etc.)",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model",
    )
    llm_temperature: float = Field(default=0.2, description="LLM temperature")
    llm_max_tokens: int = Field(default=4096, description="Max tokens per LLM call")

    # ── Vector Database ────────────────────────────────────────────
    chroma_persist_dir: str = Field(
        default="./chroma_db", description="ChromaDB persistence directory"
    )
    chroma_collection_name: str = Field(
        default="workflow_docs", description="ChromaDB collection name"
    )

    # ── Ingestion Settings ─────────────────────────────────────────
    chunk_size: int = Field(default=1000, description="Text chunk size (tokens)")
    chunk_overlap: int = Field(default=200, description="Chunk overlap (tokens)")
    max_retrieval_docs: int = Field(
        default=8, description="Max docs to retrieve per query"
    )
    supported_extensions: List[str] = Field(
        default=[".txt", ".pdf", ".docx", ".csv", ".md", ".html"],
        description="Supported file extensions",
    )

    # ── API Settings ───────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_secret_key: str = Field(
        default="dev-secret-change-in-production",
        description="API secret key",
    )
    api_title: str = Field(default="AI Automation Audit Agent", description="API title")
    api_version: str = Field(default="1.0.0", description="API version")
    cors_origins: List[str] = Field(
        default=["http://localhost:8501", "http://127.0.0.1:8501"],
        description="CORS allowed origins",
    )

    # ── Analysis Settings ──────────────────────────────────────────
    max_pain_points: int = Field(
        default=10, description="Max pain points to surface"
    )
    max_automations: int = Field(
        default=15, description="Max automation opportunities to generate"
    )
    enable_blueprint_generation: bool = Field(
        default=True, description="Generate Make.com blueprints"
    )
    target_platforms: List[str] = Field(
        default=["make.com", "zapier", "n8n", "native"],
        description="Target automation platforms",
    )

    # ── Storage ────────────────────────────────────────────────────
    reports_dir: str = Field(
        default="./reports", description="Directory to persist reports"
    )
    uploads_dir: str = Field(
        default="./uploads", description="Temporary upload directory"
    )

    # ── Logging ────────────────────────────────────────────────────
    log_level: str = Field(default="INFO", description="Log level")
    log_file: Optional[str] = Field(default=None, description="Log file path")


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()


# Module-level alias for convenience
settings = get_settings()


# ── Automation Pattern Keywords ────────────────────────────────────────────────
# Used by the automation detector to identify pain points in text

MANUAL_ENTRY_KEYWORDS = [
    "manually", "manual", "copy and paste", "copy paste", "copy-paste",
    "hand type", "type in", "re-enter", "re-type", "update the spreadsheet",
    "fill in the form", "fill out", "log the", "record the", "write down",
    "enter into", "input into", "add to the", "update in",
]

REPETITIVE_TASK_KEYWORDS = [
    "every time", "each time", "whenever", "every day", "daily",
    "every week", "weekly", "each week", "routine", "repetitive",
    "same process", "same steps", "again and again", "multiple times",
    "recurring", "scheduled", "regular", "always do",
]

NOTIFICATION_TASK_KEYWORDS = [
    "send an email", "send email", "email the team", "notify",
    "notification", "alert the", "ping", "message the", "let them know",
    "inform", "update the team", "slack message", "slack notification",
    "text message", "sms", "remind", "follow up",
]

MULTI_APP_KEYWORDS = [
    "then go to", "switch to", "open up", "log into", "check",
    "between systems", "from one system", "into another", "across platforms",
    "multiple tools", "different apps", "between apps", "transfer",
    "export from", "import into", "sync", "duplicate",
]

SLOW_RESPONSE_KEYWORDS = [
    "wait for", "waiting for", "delays", "takes too long", "slow",
    "not immediately", "sometimes forget", "falls through the cracks",
    "missed", "late response", "response time", "lead time",
    "hours later", "days later", "eventually",
]

ALL_PAIN_POINT_KEYWORDS = (
    MANUAL_ENTRY_KEYWORDS
    + REPETITIVE_TASK_KEYWORDS
    + NOTIFICATION_TASK_KEYWORDS
    + MULTI_APP_KEYWORDS
    + SLOW_RESPONSE_KEYWORDS
)

# ── Automation Templates ───────────────────────────────────────────────────────
# Seed templates for common automation patterns

AUTOMATION_TEMPLATES = {
    "lead_capture": {
        "title": "Lead Capture → CRM + Notification",
        "trigger": "New form submission",
        "actions": [
            "Create CRM contact record",
            "Send Slack notification to sales channel",
            "Send welcome email to lead",
            "Add row to pipeline Google Sheet",
            "Create follow-up task",
        ],
        "platforms": ["make.com", "zapier"],
        "complexity": "low",
        "base_time_saved": 3.0,
    },
    "crm_update": {
        "title": "Auto CRM Update from Email",
        "trigger": "New email received from known contact",
        "actions": [
            "Update last contact date in CRM",
            "Log email activity",
            "Update deal stage if keywords detected",
            "Notify account owner",
        ],
        "platforms": ["make.com", "zapier"],
        "complexity": "medium",
        "base_time_saved": 2.5,
    },
    "onboarding_sequence": {
        "title": "Client Onboarding Automation",
        "trigger": "Deal marked as Closed Won in CRM",
        "actions": [
            "Create client folder in Google Drive",
            "Send onboarding email sequence",
            "Create Asana/Trello project from template",
            "Add client to Slack channel",
            "Schedule kickoff call",
            "Update internal tracker",
        ],
        "platforms": ["make.com"],
        "complexity": "high",
        "base_time_saved": 5.0,
    },
    "data_sync": {
        "title": "Cross-Platform Data Sync",
        "trigger": "Record updated in source system",
        "actions": [
            "Sync to secondary system",
            "Update Google Sheet",
            "Log change in audit trail",
        ],
        "platforms": ["make.com", "zapier", "n8n"],
        "complexity": "low",
        "base_time_saved": 2.0,
    },
    "report_generation": {
        "title": "Automated Weekly Report",
        "trigger": "Scheduled (every Monday 9am)",
        "actions": [
            "Pull data from CRM",
            "Pull data from Google Analytics",
            "Compile into Google Sheet",
            "Generate PDF summary",
            "Email to leadership team",
        ],
        "platforms": ["make.com", "n8n"],
        "complexity": "medium",
        "base_time_saved": 3.5,
    },
}
