"""
tests/test_document_loader.py

Basic unit tests for the document loader.
Run with: pytest tests/
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion.document_loader import DocumentLoader


class TestDocumentLoader:
    """Tests for DocumentLoader."""

    def setup_method(self):
        self.loader = DocumentLoader()

    def test_load_txt_file(self, tmp_path):
        """Test loading a plain text file."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("This is a test SOP document.\nIt has multiple lines.\n")
        docs = self.loader.load_file(str(test_file))
        assert len(docs) >= 1
        assert "test SOP document" in docs[0].page_content
        assert docs[0].metadata["file_type"] == "txt"

    def test_load_markdown_file(self, tmp_path):
        """Test loading a Markdown file."""
        test_file = tmp_path / "process.md"
        test_file.write_text("# Process Guide\n\nWe manually enter data every day.\n")
        docs = self.loader.load_file(str(test_file))
        assert len(docs) >= 1
        assert "manually" in docs[0].page_content

    def test_load_csv_file(self, tmp_path):
        """Test loading a CSV file."""
        test_file = tmp_path / "log.csv"
        test_file.write_text(
            "date,task,duration_minutes,tool\n"
            "2024-01-01,Update CRM,15,HubSpot\n"
            "2024-01-01,Send email,10,Gmail\n"
        )
        docs = self.loader.load_file(str(test_file))
        assert len(docs) >= 1
        assert "HubSpot" in docs[0].page_content

    def test_unsupported_extension_raises(self, tmp_path):
        """Test that unsupported extensions raise ValueError."""
        test_file = tmp_path / "test.xyz"
        test_file.write_text("content")
        with pytest.raises(ValueError, match="Unsupported file type"):
            self.loader.load_file(str(test_file))

    def test_file_not_found_raises(self):
        """Test that missing file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            self.loader.load_file("/nonexistent/path/file.txt")

    def test_load_bytes_txt(self):
        """Test loading from raw bytes."""
        content = b"We manually copy and paste data between HubSpot and Slack every day."
        docs = self.loader.load_bytes(content, "process.txt", "text/plain")
        assert len(docs) >= 1
        assert "manually" in docs[0].page_content
        assert docs[0].metadata["source_file"] == "process.txt"

    def test_metadata_source_file(self, tmp_path):
        """Test that source_file metadata is set correctly."""
        test_file = tmp_path / "my_sop.txt"
        test_file.write_text("Test content")
        docs = self.loader.load_file(str(test_file))
        assert docs[0].metadata["source_file"] == "my_sop.txt"

    def test_empty_file_handled(self, tmp_path):
        """Test that empty files are handled gracefully."""
        test_file = tmp_path / "empty.txt"
        test_file.write_text("")
        docs = self.loader.load_file(str(test_file))
        # Should return a document (possibly with empty content)
        assert isinstance(docs, list)


class TestDocumentLoaderHTMLBytes:
    """Test HTML loading from bytes (Notion export simulation)."""

    def setup_method(self):
        self.loader = DocumentLoader()

    def test_load_html_bytes(self):
        """Test loading HTML (Notion export) from bytes."""
        html = b"""
        <html>
        <body>
            <h1>Process Documentation</h1>
            <p>Every Monday, the team manually creates a report by copying data from HubSpot.</p>
            <p>This takes approximately 2 hours each week.</p>
        </body>
        </html>
        """
        docs = self.loader.load_bytes(html, "notion_export.html", "text/html")
        assert len(docs) >= 1
        assert "manually" in docs[0].page_content
        assert "HubSpot" in docs[0].page_content


class TestAutomationDetector:
    """Tests for the automation signal detector."""

    def setup_method(self):
        from agents.automation_detector import AutomationDetector
        from langchain_core.documents import Document
        self.detector = AutomationDetector()
        self.Document = Document

    def test_detects_manual_entry(self):
        """Test detection of manual entry keywords."""
        docs = [
            self.Document(
                page_content="We manually enter lead data into HubSpot every time a form is submitted.",
                metadata={"source_file": "test.txt"},
            )
        ]
        report = self.detector.detect(docs)
        assert len(report.manual_entry_signals) > 0

    def test_detects_repetitive_task(self):
        """Test detection of repetitive task keywords."""
        docs = [
            self.Document(
                page_content="Every day, the team performs the same steps to update the spreadsheet.",
                metadata={"source_file": "test.txt"},
            )
        ]
        report = self.detector.detect(docs)
        assert len(report.repetitive_task_signals) > 0

    def test_detects_apps(self):
        """Test detection of app mentions."""
        docs = [
            self.Document(
                page_content="We use HubSpot, Slack, and Google Sheets to manage our sales pipeline.",
                metadata={"source_file": "test.txt"},
            )
        ]
        report = self.detector.detect(docs)
        assert "HubSpot" in report.detected_apps
        assert "Slack" in report.detected_apps
        assert "Google Sheets" in report.detected_apps

    def test_readiness_score(self):
        """Test automation readiness scoring."""
        docs = [
            self.Document(
                page_content=(
                    "We manually copy and paste data between systems every day. "
                    "The team sends email notifications manually for every event. "
                    "We switch between HubSpot, Slack, and Google Sheets constantly."
                ),
                metadata={"source_file": "test.txt"},
            )
        ]
        report = self.detector.detect(docs)
        score = self.detector.score_automation_readiness(report)
        assert "overall_automation_readiness_score" in score
        assert score["overall_automation_readiness_score"] >= 0
