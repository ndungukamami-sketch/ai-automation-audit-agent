"""
agents/workflow_analyzer.py

Core LLM reasoning agent that analyzes ingested workflows
and produces a structured WorkflowAnalysis report.

Uses a RAG chain to ground the LLM in the actual uploaded documents.
"""

import json
from datetime import datetime
from typing import List, Optional
from uuid import uuid4

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from loguru import logger
from pydantic import BaseModel, Field

from config import settings
from database.vector_store import VectorStore


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic models for structured output
# ─────────────────────────────────────────────────────────────────────────────

class PainPoint(BaseModel):
    title: str
    description: str
    frequency: str = "daily"
    estimated_hours_wasted_per_week: float = 0.0
    automation_potential_score: int = Field(default=5, ge=1, le=10)
    affected_team: str = ""
    source_evidence: str = ""


class AutomationOpportunity(BaseModel):
    title: str
    description: str
    trigger: str
    actions: List[str]
    estimated_time_saved_hours_per_week: float = 0.0
    complexity: str = "medium"  # low | medium | high
    platform: str = "make.com"
    roi_score: int = Field(default=5, ge=1, le=10)
    implementation_steps: List[str] = Field(default_factory=list)
    required_apps: List[str] = Field(default_factory=list)


class RoadmapPhase(BaseModel):
    phase: str
    automations: List[str]
    estimated_total_hours_saved_per_week: float
    timeline: str
    rationale: str = ""


class WorkflowAnalysis(BaseModel):
    report_id: str = Field(default_factory=lambda: str(uuid4()))
    generated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    company_context: str = ""
    workflow_summary: str
    identified_pain_points: List[PainPoint]
    automation_opportunities: List[AutomationOpportunity]
    automation_roadmap: List[RoadmapPhase]
    total_estimated_hours_saved_per_week: float = 0.0
    total_automations_identified: int = 0
    make_blueprints: List[dict] = Field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────────────

ANALYSIS_SYSTEM_PROMPT = """You are an expert business process analyst and automation consultant.
Your specialty is analyzing company workflows, SOPs, and operational documents to identify 
automation opportunities using tools like Make.com, Zapier, Airtable, Slack, HubSpot, and other platforms.

You have deep expertise in:
- Business process optimization
- Workflow automation (Make.com, Zapier, n8n)
- CRM systems (HubSpot, Salesforce, Pipedrive)
- Project management tools (Asana, Trello, Notion)
- Communication platforms (Slack, Teams, Gmail)
- Database tools (Airtable, Google Sheets)

When analyzing workflows, you identify:
1. Manual, repetitive tasks that humans perform unnecessarily
2. Data that is copied between systems by hand
3. Notification and communication tasks that could be automated
4. Multi-step processes triggered by common events
5. Time-sensitive processes that suffer from human delays

You always produce actionable, specific recommendations — not vague suggestions.
"""

WORKFLOW_ANALYSIS_PROMPT = PromptTemplate(
    input_variables=["context", "company_context", "question"],
    template="""
{context}

---

COMPANY CONTEXT:
{company_context}

---

ANALYSIS TASK:
{question}

Respond ONLY with valid JSON. Do not include markdown fences, preamble, or explanation outside the JSON.
""",
)

PAIN_POINTS_QUERY = """
Analyze the workflow documentation above and identify ALL manual, repetitive, or inefficient processes.

For each pain point found, provide a JSON object. Return a JSON array of pain points:

[
  {{
    "title": "Brief title of the pain point",
    "description": "Detailed description of why this is painful and inefficient",
    "frequency": "hourly|daily|weekly|monthly",
    "estimated_hours_wasted_per_week": 2.5,
    "automation_potential_score": 8,
    "affected_team": "Sales|Marketing|Operations|Support|All",
    "source_evidence": "Quote or reference from the document that shows this pain point"
  }}
]

Focus on:
- Manual data entry between apps
- Copy-paste workflows
- Human notification tasks
- Repetitive status updates
- Multi-step processes triggered by simple events
- Slow response processes
- Report generation done manually

Return ONLY the JSON array. No markdown, no explanation.
"""

AUTOMATION_OPPORTUNITIES_QUERY = """
Based on the pain points in these workflow documents, identify concrete automation opportunities.

Return a JSON array of automation opportunities:

[
  {{
    "title": "Automation title",
    "description": "What this automation does and the business value",
    "trigger": "The specific event that starts this automation",
    "actions": [
      "Action step 1",
      "Action step 2",
      "Action step 3"
    ],
    "estimated_time_saved_hours_per_week": 4.5,
    "complexity": "low|medium|high",
    "platform": "make.com|zapier|n8n|native",
    "roi_score": 9,
    "implementation_steps": [
      "Step 1: Connect Gmail to Make.com",
      "Step 2: Set trigger on new email from domain"
    ],
    "required_apps": ["HubSpot", "Slack", "Gmail"]
  }}
]

Focus on automations that:
- Eliminate manual data entry
- Automate notifications and alerts
- Connect data between apps automatically
- Trigger sequences from single events
- Generate reports automatically

Order by ROI score descending.
Return ONLY the JSON array. No markdown, no explanation.
"""

WORKFLOW_SUMMARY_QUERY = """
Write a concise, professional executive summary of the workflow analysis.

The summary should:
1. Describe the overall state of the company's current workflows (2-3 sentences)
2. Highlight the biggest operational inefficiencies found (2-3 sentences)  
3. Quantify the automation opportunity (mention estimated total hours saved)
4. State the recommended approach (1-2 sentences)

Return ONLY a plain text string (not JSON, not markdown). Max 250 words.
"""

ROADMAP_QUERY = """
Based on the automation opportunities identified, create a prioritized implementation roadmap.

Return a JSON array with 3 phases:

[
  {{
    "phase": "Phase 1: Quick Wins",
    "automations": ["List of automation titles for this phase"],
    "estimated_total_hours_saved_per_week": 8.0,
    "timeline": "Week 1-2",
    "rationale": "Why these should be done first"
  }},
  {{
    "phase": "Phase 2: Core Automations",
    "automations": ["..."],
    "estimated_total_hours_saved_per_week": 15.0,
    "timeline": "Week 3-6",
    "rationale": "..."
  }},
  {{
    "phase": "Phase 3: Advanced Workflows",
    "automations": ["..."],
    "estimated_total_hours_saved_per_week": 20.0,
    "timeline": "Month 2-3",
    "rationale": "..."
  }}
]

Phase 1 = low complexity, high ROI automations (quick wins).
Phase 2 = medium complexity automations that build on phase 1.
Phase 3 = complex multi-step workflows and strategic automations.

Return ONLY the JSON array.
"""


# ─────────────────────────────────────────────────────────────────────────────
# WorkflowAnalyzer
# ─────────────────────────────────────────────────────────────────────────────

class WorkflowAnalyzer:
    """
    Main analysis agent that orchestrates the full workflow audit.

    Uses RAG (ChromaDB + OpenAI) to ground LLM responses in the
    actual uploaded documents.
    """

    def __init__(self, vector_store: Optional[VectorStore] = None):
        self.vector_store = vector_store or VectorStore()
        self.llm = self._build_llm()

    def analyze(
        self,
        company_context: str = "",
        target_platforms: Optional[List[str]] = None,
    ) -> WorkflowAnalysis:
        """
        Run the full workflow analysis pipeline.

        Args:
            company_context: Free-text description of the company and its tools.
            target_platforms: List of automation platforms to target.

        Returns:
            WorkflowAnalysis Pydantic model with all results.
        """
        logger.info("Starting workflow analysis...")
        doc_count = self.vector_store.count()

        if doc_count == 0:
            logger.warning("No documents in vector store — generating generic analysis.")

        # Step 1: Retrieve relevant context chunks
        context = self._retrieve_context()

        # Step 2: Run parallel analysis queries
        logger.info("Analyzing pain points...")
        pain_points = self._analyze_pain_points(context, company_context)

        logger.info("Identifying automation opportunities...")
        opportunities = self._analyze_opportunities(context, company_context)

        logger.info("Generating workflow summary...")
        summary = self._generate_summary(context, company_context)

        logger.info("Building automation roadmap...")
        roadmap = self._generate_roadmap(context, company_context, opportunities)

        # Step 3: Compute totals
        total_hours = sum(
            o.estimated_time_saved_hours_per_week for o in opportunities
        )

        analysis = WorkflowAnalysis(
            company_context=company_context,
            workflow_summary=summary,
            identified_pain_points=pain_points[: settings.max_pain_points],
            automation_opportunities=opportunities[: settings.max_automations],
            automation_roadmap=roadmap,
            total_estimated_hours_saved_per_week=round(total_hours, 1),
            total_automations_identified=len(opportunities),
        )

        logger.info(
            f"Analysis complete: {len(pain_points)} pain points, "
            f"{len(opportunities)} opportunities, "
            f"{total_hours:.1f}h/week estimated savings"
        )
        return analysis

    # ─────────────────────────────────────────────────────────────────
    # Private analysis methods
    # ─────────────────────────────────────────────────────────────────

    def _retrieve_context(self) -> str:
        """Retrieve diverse context chunks from the vector store."""
        queries = [
            "manual process repetitive task workflow steps",
            "data entry notification email approval process",
            "how we handle leads customers clients onboarding",
            "tools used platforms integrations systems",
            "time consuming inefficient slow process",
        ]

        all_docs: List[Document] = []
        seen_content = set()

        for query in queries:
            results = self.vector_store.mmr_search(query, k=4)
            for doc in results:
                content_hash = hash(doc.page_content[:100])
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    all_docs.append(doc)

        if not all_docs:
            return "No documents available. Perform generic automation analysis."

        # Format context with source labels
        context_parts = []
        for i, doc in enumerate(all_docs[:20]):  # Cap at 20 chunks
            source = doc.metadata.get("source_file", f"Document {i+1}")
            context_parts.append(f"[Source: {source}]\n{doc.page_content}")

        return "\n\n---\n\n".join(context_parts)

    def _analyze_pain_points(
        self, context: str, company_context: str
    ) -> List[PainPoint]:
        """Extract pain points using LLM analysis of context."""
        try:
            response = self._query_llm(
                context=context,
                company_context=company_context,
                question=PAIN_POINTS_QUERY,
            )
            data = self._parse_json_response(response)
            if isinstance(data, list):
                return [PainPoint(**item) for item in data if isinstance(item, dict)]
        except Exception as e:
            logger.error(f"Pain point analysis failed: {e}")

        return self._fallback_pain_points()

    def _analyze_opportunities(
        self, context: str, company_context: str
    ) -> List[AutomationOpportunity]:
        """Generate automation opportunities using LLM analysis."""
        try:
            response = self._query_llm(
                context=context,
                company_context=company_context,
                question=AUTOMATION_OPPORTUNITIES_QUERY,
            )
            data = self._parse_json_response(response)
            if isinstance(data, list):
                return [
                    AutomationOpportunity(**item)
                    for item in data
                    if isinstance(item, dict)
                ]
        except Exception as e:
            logger.error(f"Opportunity analysis failed: {e}")

        return self._fallback_opportunities()

    def _generate_summary(self, context: str, company_context: str) -> str:
        """Generate an executive summary of the workflow analysis."""
        try:
            return self._query_llm(
                context=context,
                company_context=company_context,
                question=WORKFLOW_SUMMARY_QUERY,
            )
        except Exception as e:
            logger.error(f"Summary generation failed: {e}")
            return (
                "Workflow analysis complete. Multiple manual processes identified "
                "with significant automation potential across the organization."
            )

    def _generate_roadmap(
        self,
        context: str,
        company_context: str,
        opportunities: List[AutomationOpportunity],
    ) -> List[RoadmapPhase]:
        """Build a prioritized implementation roadmap."""
        # Inject opportunity titles into the context
        opp_titles = "\n".join(
            f"- {o.title} (ROI: {o.roi_score}, Complexity: {o.complexity})"
            for o in opportunities
        )
        enriched_context = (
            context
            + f"\n\n--- IDENTIFIED AUTOMATIONS ---\n{opp_titles}"
        )

        try:
            response = self._query_llm(
                context=enriched_context,
                company_context=company_context,
                question=ROADMAP_QUERY,
            )
            data = self._parse_json_response(response)
            if isinstance(data, list):
                return [RoadmapPhase(**item) for item in data if isinstance(item, dict)]
        except Exception as e:
            logger.error(f"Roadmap generation failed: {e}")

        return self._fallback_roadmap(opportunities)

    # ─────────────────────────────────────────────────────────────────
    # LLM helpers
    # ─────────────────────────────────────────────────────────────────

    def _query_llm(self, context: str, company_context: str, question: str) -> str:
        """Send a formatted prompt to the LLM and return the response text."""
        prompt = WORKFLOW_ANALYSIS_PROMPT.format(
            context=context[:12000],  # Trim context to avoid token limits
            company_context=company_context or "Not specified",
            question=question,
        )
        messages = [
            {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        response = self.llm.invoke(messages)
        return response.content if hasattr(response, "content") else str(response)

    def _build_llm(self) -> ChatOpenAI:
        """Initialize the ChatOpenAI LLM."""
        return ChatOpenAI(
            model=settings.openai_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_base_url,
        )

    def _parse_json_response(self, response: str):
        """Parse JSON from LLM response, handling common formatting issues."""
        import re

        # Strip markdown fences if present
        response = response.strip()
        response = re.sub(r"^```(?:json)?\s*", "", response)
        response = re.sub(r"\s*```$", "", response)
        response = response.strip()

        return json.loads(response)

    # ─────────────────────────────────────────────────────────────────
    # Fallback responses (used when LLM call fails)
    # ─────────────────────────────────────────────────────────────────

    def _fallback_pain_points(self) -> List[PainPoint]:
        return [
            PainPoint(
                title="Manual CRM Data Entry",
                description="Team members manually enter lead and deal data into the CRM after calls and meetings.",
                frequency="daily",
                estimated_hours_wasted_per_week=5.0,
                automation_potential_score=9,
                affected_team="Sales",
            ),
            PainPoint(
                title="Manual Status Notifications",
                description="Team members manually send Slack or email notifications when deals change stage.",
                frequency="daily",
                estimated_hours_wasted_per_week=2.0,
                automation_potential_score=8,
                affected_team="Operations",
            ),
        ]

    def _fallback_opportunities(self) -> List[AutomationOpportunity]:
        return [
            AutomationOpportunity(
                title="Lead Capture → CRM + Slack Automation",
                description="Automatically capture leads and notify the sales team.",
                trigger="New form submission",
                actions=[
                    "Create CRM contact",
                    "Post to #leads Slack channel",
                    "Send welcome email",
                    "Add to pipeline spreadsheet",
                ],
                estimated_time_saved_hours_per_week=4.0,
                complexity="low",
                platform="make.com",
                roi_score=9,
                implementation_steps=[
                    "Connect form tool to Make.com",
                    "Add HubSpot 'Create Contact' module",
                    "Add Slack 'Post Message' module",
                    "Add Gmail 'Send Email' module",
                ],
                required_apps=["HubSpot", "Slack", "Gmail"],
            )
        ]

    def _fallback_roadmap(
        self, opportunities: List[AutomationOpportunity]
    ) -> List[RoadmapPhase]:
        low = [o.title for o in opportunities if o.complexity == "low"]
        medium = [o.title for o in opportunities if o.complexity == "medium"]
        high = [o.title for o in opportunities if o.complexity == "high"]

        return [
            RoadmapPhase(
                phase="Phase 1: Quick Wins",
                automations=low or ["Lead notification automation"],
                estimated_total_hours_saved_per_week=sum(
                    o.estimated_time_saved_hours_per_week
                    for o in opportunities
                    if o.complexity == "low"
                ),
                timeline="Week 1-2",
                rationale="Start with low-complexity, high-ROI automations to build momentum.",
            ),
            RoadmapPhase(
                phase="Phase 2: Core Automations",
                automations=medium or ["CRM sync automation"],
                estimated_total_hours_saved_per_week=sum(
                    o.estimated_time_saved_hours_per_week
                    for o in opportunities
                    if o.complexity == "medium"
                ),
                timeline="Week 3-6",
                rationale="Build the core automation infrastructure.",
            ),
            RoadmapPhase(
                phase="Phase 3: Advanced Workflows",
                automations=high or ["End-to-end onboarding automation"],
                estimated_total_hours_saved_per_week=sum(
                    o.estimated_time_saved_hours_per_week
                    for o in opportunities
                    if o.complexity == "high"
                ),
                timeline="Month 2-3",
                rationale="Implement complex multi-step strategic automations.",
            ),
        ]
