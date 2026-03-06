"""
agents/automation_detector.py

Rule-based + LLM hybrid detector that scans document text for
automation signals using keyword matching and pattern analysis.

This runs BEFORE the LLM to provide structured signals, which
makes the LLM analysis more accurate and targeted.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from langchain_core.documents import Document
from loguru import logger

from config import (
    MANUAL_ENTRY_KEYWORDS,
    MULTI_APP_KEYWORDS,
    NOTIFICATION_TASK_KEYWORDS,
    REPETITIVE_TASK_KEYWORDS,
    SLOW_RESPONSE_KEYWORDS,
)


@dataclass
class DetectionSignal:
    """A single detected automation signal from the documents."""
    category: str
    keyword_matched: str
    context_snippet: str
    document_source: str
    confidence: float  # 0.0–1.0
    line_number: int = 0


@dataclass
class DetectionReport:
    """Aggregated detection results from all documents."""
    total_signals: int = 0
    manual_entry_signals: List[DetectionSignal] = field(default_factory=list)
    repetitive_task_signals: List[DetectionSignal] = field(default_factory=list)
    notification_signals: List[DetectionSignal] = field(default_factory=list)
    multi_app_signals: List[DetectionSignal] = field(default_factory=list)
    slow_response_signals: List[DetectionSignal] = field(default_factory=list)
    detected_apps: Set[str] = field(default_factory=set)
    detected_triggers: List[str] = field(default_factory=list)
    automation_density_score: float = 0.0  # Signals per 1000 words

    def to_summary_dict(self) -> Dict:
        """Return a JSON-serializable summary."""
        return {
            "total_signals": self.total_signals,
            "signal_breakdown": {
                "manual_entry": len(self.manual_entry_signals),
                "repetitive_tasks": len(self.repetitive_task_signals),
                "notifications": len(self.notification_signals),
                "multi_app": len(self.multi_app_signals),
                "slow_response": len(self.slow_response_signals),
            },
            "detected_apps": list(self.detected_apps),
            "detected_triggers": self.detected_triggers[:10],
            "automation_density_score": self.automation_density_score,
            "top_signals": [
                {
                    "category": s.category,
                    "keyword": s.keyword_matched,
                    "snippet": s.context_snippet,
                    "source": s.document_source,
                }
                for s in self._get_top_signals(5)
            ],
        }

    def _get_top_signals(self, n: int) -> List[DetectionSignal]:
        """Return top N signals by confidence."""
        all_signals = (
            self.manual_entry_signals
            + self.repetitive_task_signals
            + self.notification_signals
            + self.multi_app_signals
            + self.slow_response_signals
        )
        return sorted(all_signals, key=lambda s: s.confidence, reverse=True)[:n]


# ─────────────────────────────────────────────────────────────────────────────
# App Detection Patterns
# ─────────────────────────────────────────────────────────────────────────────

APP_PATTERNS: Dict[str, List[str]] = {
    "HubSpot": ["hubspot", "hub spot", "hs "],
    "Salesforce": ["salesforce", "sfdc", "salesforce crm"],
    "Pipedrive": ["pipedrive"],
    "Slack": ["slack", "slack channel", "slack message"],
    "Gmail": ["gmail", "google mail"],
    "Outlook": ["outlook", "microsoft email"],
    "Google Sheets": ["google sheets", "gsheets", "spreadsheet", "google sheet"],
    "Airtable": ["airtable", "airtable base"],
    "Notion": ["notion", "notion page", "notion doc"],
    "Asana": ["asana"],
    "Trello": ["trello"],
    "Jira": ["jira", "jira ticket"],
    "Zapier": ["zapier", "zap"],
    "Make.com": ["make.com", "integromat", "make scenario"],
    "Typeform": ["typeform"],
    "Google Forms": ["google forms", "gform"],
    "Calendly": ["calendly"],
    "Zoom": ["zoom", "zoom meeting", "zoom call"],
    "Google Drive": ["google drive", "gdrive", "drive folder"],
    "Dropbox": ["dropbox"],
    "Stripe": ["stripe", "payment"],
    "QuickBooks": ["quickbooks", "qbo"],
    "Xero": ["xero"],
    "Mailchimp": ["mailchimp", "mail chimp"],
    "ActiveCampaign": ["activecampaign", "active campaign"],
    "Intercom": ["intercom"],
    "Zendesk": ["zendesk"],
    "Shopify": ["shopify"],
    "WooCommerce": ["woocommerce"],
}

# Common automation trigger patterns
TRIGGER_PATTERNS: List[Tuple[str, str]] = [
    (r"when (?:a |an |new )?(\w+(?:\s+\w+)?)\s+(?:is\s+)?(?:submitted|created|added|received|filled)", "form/record creation"),
    (r"when\s+(?:a\s+)?(?:new\s+)?(?:lead|prospect|customer|client)\s+(?:submits|fills|signs up|registers)", "new lead"),
    (r"after (?:a |an )?(?:deal|sale|purchase)\s+(?:is\s+)?(?:closed|won|completed)", "deal closed"),
    (r"every\s+(?:monday|tuesday|wednesday|thursday|friday|day|week|month|morning)", "scheduled trigger"),
    (r"when (?:a |an )?(?:email|message)\s+(?:is\s+)?(?:received|arrives|comes in)", "email received"),
    (r"when\s+(?:a\s+)?(?:ticket|issue|request)\s+(?:is\s+)?(?:created|opened|submitted)", "ticket created"),
    (r"when (?:the )?status (?:changes|is updated|is changed)", "status change"),
    (r"after (?:the )?(?:meeting|call|demo)\s+(?:is\s+)?(?:completed|finished|ends)", "meeting completed"),
]


class AutomationDetector:
    """
    Scans document text for automation signals using keyword + pattern matching.

    This provides fast, deterministic pre-analysis before the LLM reasoning step.
    The detection report enriches the LLM prompt context with specific signals.
    """

    def detect(self, documents: List[Document]) -> DetectionReport:
        """
        Analyze a list of documents for automation signals.

        Args:
            documents: List of LangChain Document objects.

        Returns:
            DetectionReport with all detected signals.
        """
        report = DetectionReport()
        total_word_count = 0

        for doc in documents:
            text = doc.page_content
            source = doc.metadata.get("source_file", "Unknown")
            total_word_count += len(text.split())

            # Detect keyword signals
            report.manual_entry_signals.extend(
                self._detect_keywords(text, MANUAL_ENTRY_KEYWORDS, "manual_entry", source)
            )
            report.repetitive_task_signals.extend(
                self._detect_keywords(text, REPETITIVE_TASK_KEYWORDS, "repetitive_task", source)
            )
            report.notification_signals.extend(
                self._detect_keywords(text, NOTIFICATION_TASK_KEYWORDS, "notification", source)
            )
            report.multi_app_signals.extend(
                self._detect_keywords(text, MULTI_APP_KEYWORDS, "multi_app", source)
            )
            report.slow_response_signals.extend(
                self._detect_keywords(text, SLOW_RESPONSE_KEYWORDS, "slow_response", source)
            )

            # Detect apps mentioned
            report.detected_apps.update(self._detect_apps(text))

            # Detect trigger patterns
            report.detected_triggers.extend(self._detect_triggers(text))

        # Compute totals
        report.total_signals = (
            len(report.manual_entry_signals)
            + len(report.repetitive_task_signals)
            + len(report.notification_signals)
            + len(report.multi_app_signals)
            + len(report.slow_response_signals)
        )

        if total_word_count > 0:
            report.automation_density_score = round(
                (report.total_signals / total_word_count) * 1000, 2
            )

        # Deduplicate triggers
        report.detected_triggers = list(dict.fromkeys(report.detected_triggers))

        logger.info(
            f"Detection complete: {report.total_signals} signals, "
            f"{len(report.detected_apps)} apps, "
            f"density={report.automation_density_score}"
        )
        return report

    def score_automation_readiness(self, report: DetectionReport) -> Dict:
        """
        Score the overall automation readiness of the company's workflows.

        Returns a dict with scores and recommendations.
        """
        scores = {
            "manual_entry_severity": min(len(report.manual_entry_signals) * 10, 100),
            "repetition_severity": min(len(report.repetitive_task_signals) * 8, 100),
            "notification_automation_potential": min(
                len(report.notification_signals) * 12, 100
            ),
            "multi_app_complexity": min(len(report.multi_app_signals) * 6, 100),
            "response_latency_risk": min(len(report.slow_response_signals) * 15, 100),
        }

        overall = round(sum(scores.values()) / len(scores), 1)

        priority = "High" if overall >= 60 else "Medium" if overall >= 30 else "Low"

        return {
            "overall_automation_readiness_score": overall,
            "priority": priority,
            "category_scores": scores,
            "top_recommendation": self._top_recommendation(scores),
            "estimated_roi_tier": "High" if overall >= 70 else "Medium" if overall >= 40 else "Low",
        }

    # ─────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────

    def _detect_keywords(
        self,
        text: str,
        keywords: List[str],
        category: str,
        source: str,
    ) -> List[DetectionSignal]:
        """Find all keyword matches in text and return DetectionSignals."""
        signals: List[DetectionSignal] = []
        text_lower = text.lower()
        lines = text.split("\n")

        for keyword in keywords:
            start = 0
            while True:
                idx = text_lower.find(keyword, start)
                if idx == -1:
                    break

                # Extract context snippet (50 chars before and after)
                snippet_start = max(0, idx - 50)
                snippet_end = min(len(text), idx + len(keyword) + 50)
                snippet = text[snippet_start:snippet_end].replace("\n", " ").strip()

                # Find approximate line number
                line_num = text[:idx].count("\n") + 1

                # Confidence based on keyword specificity
                confidence = 0.6 + (len(keyword.split()) - 1) * 0.1

                signals.append(
                    DetectionSignal(
                        category=category,
                        keyword_matched=keyword,
                        context_snippet=f"...{snippet}...",
                        document_source=source,
                        confidence=min(confidence, 1.0),
                        line_number=line_num,
                    )
                )
                start = idx + len(keyword)

        return signals

    def _detect_apps(self, text: str) -> Set[str]:
        """Detect app/platform mentions in text."""
        text_lower = text.lower()
        found: Set[str] = set()

        for app_name, patterns in APP_PATTERNS.items():
            for pattern in patterns:
                if pattern in text_lower:
                    found.add(app_name)
                    break

        return found

    def _detect_triggers(self, text: str) -> List[str]:
        """Detect potential automation trigger patterns in text."""
        triggers: List[str] = []
        text_lower = text.lower()

        for pattern, trigger_type in TRIGGER_PATTERNS:
            matches = re.findall(pattern, text_lower)
            if matches:
                triggers.append(trigger_type)

        return triggers

    def _top_recommendation(self, scores: Dict[str, float]) -> str:
        """Return the top recommendation based on the highest scoring category."""
        max_cat = max(scores, key=scores.get)
        recommendations = {
            "manual_entry_severity": (
                "Prioritize data sync automations — connect your apps so data "
                "flows automatically without manual re-entry."
            ),
            "repetition_severity": (
                "Implement scheduled and trigger-based automations to eliminate "
                "repetitive manual workflows."
            ),
            "notification_automation_potential": (
                "Set up automated notification workflows — Slack, email, and SMS "
                "alerts should never require human intervention."
            ),
            "multi_app_complexity": (
                "Build integration automations between your apps to eliminate "
                "context switching and copy-paste workflows."
            ),
            "response_latency_risk": (
                "Implement real-time trigger automations to eliminate delayed "
                "responses to leads, customers, and internal events."
            ),
        }
        return recommendations.get(max_cat, "Implement automation across all identified workflows.")
