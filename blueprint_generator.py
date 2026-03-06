"""
agents/blueprint_generator.py

Generates Make.com scenario JSON blueprints and Zapier Zap
outlines from automation opportunities.

The Make.com blueprint format mirrors the actual Make.com
export format, making these blueprints importable or usable
as a direct implementation reference.
"""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

from loguru import logger

from agents.workflow_analyzer import AutomationOpportunity


# ─────────────────────────────────────────────────────────────────────────────
# Make.com Module Templates
# These mirror the real Make.com module identifiers
# ─────────────────────────────────────────────────────────────────────────────

MAKE_MODULE_MAP: Dict[str, Dict] = {
    # Triggers
    "webhook": {
        "module": "gateway:CustomWebHook",
        "version": 1,
        "label": "Webhooks > Custom webhook",
    },
    "form_submission": {
        "module": "typeform:TriggerNewEntry",
        "version": 1,
        "label": "Typeform > Watch Responses",
    },
    "email_received": {
        "module": "google-mail:TriggerNewEmail",
        "version": 1,
        "label": "Gmail > Watch Emails",
    },
    "scheduled": {
        "module": "util:SetInterval",
        "version": 1,
        "label": "Flow Control > Scheduling",
    },
    "crm_trigger": {
        "module": "hubspot:TriggerNewContact",
        "version": 1,
        "label": "HubSpot > Watch Contacts",
    },
    "airtable_trigger": {
        "module": "airtable:TriggerNewRecord",
        "version": 2,
        "label": "Airtable > Watch Records",
    },
    # Actions — CRM
    "hubspot_create_contact": {
        "module": "hubspot:ActionCreateContact",
        "version": 2,
        "label": "HubSpot > Create a Contact",
    },
    "hubspot_update_deal": {
        "module": "hubspot:ActionUpdateDeal",
        "version": 2,
        "label": "HubSpot > Update a Deal",
    },
    "salesforce_create_lead": {
        "module": "salesforce:ActionCreateRecord",
        "version": 2,
        "label": "Salesforce > Create a Record",
    },
    # Actions — Communication
    "slack_post_message": {
        "module": "slack:ActionCreateMessage",
        "version": 1,
        "label": "Slack > Create a Message",
    },
    "gmail_send_email": {
        "module": "google-mail:ActionSendEmail",
        "version": 1,
        "label": "Gmail > Send an Email",
    },
    "sendgrid_send_email": {
        "module": "sendgrid:ActionSendEmail",
        "version": 1,
        "label": "SendGrid > Send an Email",
    },
    # Actions — Spreadsheets / Databases
    "google_sheets_add_row": {
        "module": "google-sheets:ActionAddRow",
        "version": 2,
        "label": "Google Sheets > Add a Row",
    },
    "airtable_create_record": {
        "module": "airtable:ActionCreateRecord",
        "version": 2,
        "label": "Airtable > Create a Record",
    },
    "notion_create_page": {
        "module": "notion:ActionCreatePage",
        "version": 1,
        "label": "Notion > Create a Page",
    },
    # Actions — Project Management
    "asana_create_task": {
        "module": "asana:ActionCreateTask",
        "version": 1,
        "label": "Asana > Create a Task",
    },
    "trello_create_card": {
        "module": "trello:ActionCreateCard",
        "version": 1,
        "label": "Trello > Create a Card",
    },
    "jira_create_issue": {
        "module": "jira:ActionCreateIssue",
        "version": 1,
        "label": "Jira > Create an Issue",
    },
    # Actions — Files
    "google_drive_create_folder": {
        "module": "google-drive:ActionCreateFolder",
        "version": 3,
        "label": "Google Drive > Create a Folder",
    },
    # Utilities
    "router": {
        "module": "builtin:BasicRouter",
        "version": 1,
        "label": "Flow Control > Router",
    },
    "set_variable": {
        "module": "util:SetVariables2",
        "version": 1,
        "label": "Tools > Set Multiple Variables",
    },
    "json_parse": {
        "module": "util:JSONParser",
        "version": 1,
        "label": "JSON > Parse JSON",
    },
}

# Action text → Make.com module key mapping
ACTION_TO_MODULE: List[tuple] = [
    ("slack", "slack_post_message"),
    ("notify", "slack_post_message"),
    ("send email", "gmail_send_email"),
    ("email", "gmail_send_email"),
    ("hubspot", "hubspot_create_contact"),
    ("crm record", "hubspot_create_contact"),
    ("crm contact", "hubspot_create_contact"),
    ("salesforce", "salesforce_create_lead"),
    ("airtable", "airtable_create_record"),
    ("google sheet", "google_sheets_add_row"),
    ("spreadsheet", "google_sheets_add_row"),
    ("notion", "notion_create_page"),
    ("asana", "asana_create_task"),
    ("task", "asana_create_task"),
    ("trello", "trello_create_card"),
    ("jira", "jira_create_issue"),
    ("google drive", "google_drive_create_folder"),
    ("folder", "google_drive_create_folder"),
    ("update deal", "hubspot_update_deal"),
]

TRIGGER_TO_MODULE: List[tuple] = [
    ("form", "form_submission"),
    ("webhook", "webhook"),
    ("email", "email_received"),
    ("scheduled", "scheduled"),
    ("schedule", "scheduled"),
    ("every", "scheduled"),
    ("hubspot", "crm_trigger"),
    ("crm", "crm_trigger"),
    ("airtable", "airtable_trigger"),
]


class BlueprintGenerator:
    """
    Generates Make.com scenario blueprints and Zapier outlines
    from AutomationOpportunity objects.
    """

    def generate_all(
        self, opportunities: List[AutomationOpportunity]
    ) -> List[Dict[str, Any]]:
        """
        Generate blueprints for all opportunities that target Make.com.

        Args:
            opportunities: List of identified automation opportunities.

        Returns:
            List of blueprint dicts.
        """
        blueprints = []

        for opp in opportunities:
            if opp.platform in ("make.com", "make", "integromat"):
                try:
                    blueprint = self.generate_make_blueprint(opp)
                    blueprints.append(blueprint)
                except Exception as e:
                    logger.warning(f"Blueprint generation failed for '{opp.title}': {e}")

        logger.info(f"Generated {len(blueprints)} Make.com blueprint(s)")
        return blueprints

    def generate_make_blueprint(
        self, opportunity: AutomationOpportunity
    ) -> Dict[str, Any]:
        """
        Generate a Make.com scenario JSON blueprint from an automation opportunity.

        The output structure mirrors Make.com's native export format.

        Args:
            opportunity: AutomationOpportunity to convert to a blueprint.

        Returns:
            Dict representing the Make.com scenario JSON.
        """
        scenario_id = str(uuid4())[:8]

        # Resolve trigger module
        trigger_module_key = self._resolve_trigger(opportunity.trigger)
        trigger_module = MAKE_MODULE_MAP.get(
            trigger_module_key, MAKE_MODULE_MAP["webhook"]
        )

        # Resolve action modules
        action_modules = []
        for action_text in opportunity.actions:
            module_key = self._resolve_action(action_text)
            module_def = MAKE_MODULE_MAP.get(module_key)
            if module_def:
                action_modules.append(
                    self._build_module(
                        module_def=module_def,
                        module_id=len(action_modules) + 2,
                        label=action_text[:60],
                    )
                )

        # Build full scenario
        blueprint = {
            "name": opportunity.title,
            "description": opportunity.description,
            "generated_by": "AI Automation Audit Agent",
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "scenario_id": scenario_id,
            "metadata": {
                "complexity": opportunity.complexity,
                "estimated_time_saved_hours_per_week": opportunity.estimated_time_saved_hours_per_week,
                "roi_score": opportunity.roi_score,
                "required_apps": opportunity.required_apps,
            },
            "scenario": {
                "name": opportunity.title,
                "description": opportunity.description,
                "scheduling": self._build_scheduling(opportunity.trigger),
                "flow": [
                    # Trigger node (module ID 1)
                    self._build_module(
                        module_def=trigger_module,
                        module_id=1,
                        label=f"TRIGGER: {opportunity.trigger}",
                        is_trigger=True,
                    ),
                    # Action nodes
                    *action_modules,
                ],
                "metadata": {
                    "instant": "webhook" in trigger_module_key
                    or "form" in trigger_module_key,
                    "designer": {
                        "orphans": [],
                    },
                    "version": 1,
                },
            },
            "implementation_guide": self._build_implementation_guide(opportunity),
            "connections_required": self._build_connections(opportunity),
        }

        return blueprint

    def generate_zapier_outline(
        self, opportunity: AutomationOpportunity
    ) -> Dict[str, Any]:
        """
        Generate a Zapier Zap outline from an automation opportunity.

        Args:
            opportunity: AutomationOpportunity to convert.

        Returns:
            Dict representing the Zapier Zap structure.
        """
        return {
            "name": f"[Zap] {opportunity.title}",
            "description": opportunity.description,
            "trigger": {
                "app": self._detect_app_from_text(opportunity.trigger),
                "event": opportunity.trigger,
                "setup_notes": f"Configure trigger: {opportunity.trigger}",
            },
            "actions": [
                {
                    "step": i + 1,
                    "app": self._detect_app_from_text(action),
                    "event": action,
                    "setup_notes": f"Configure: {action}",
                }
                for i, action in enumerate(opportunity.actions)
            ],
            "estimated_time_saved_hours_per_week": opportunity.estimated_time_saved_hours_per_week,
            "complexity": opportunity.complexity,
        }

    # ─────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────

    def _resolve_trigger(self, trigger_text: str) -> str:
        """Map trigger description to a Make.com module key."""
        text_lower = trigger_text.lower()
        for keyword, module_key in TRIGGER_TO_MODULE:
            if keyword in text_lower:
                return module_key
        return "webhook"  # Default: webhook trigger

    def _resolve_action(self, action_text: str) -> Optional[str]:
        """Map action description to a Make.com module key."""
        text_lower = action_text.lower()
        for keyword, module_key in ACTION_TO_MODULE:
            if keyword in text_lower:
                return module_key
        return None

    def _build_module(
        self,
        module_def: Dict,
        module_id: int,
        label: str,
        is_trigger: bool = False,
    ) -> Dict:
        """Build a Make.com module node."""
        return {
            "id": module_id,
            "module": module_def["module"],
            "version": module_def.get("version", 1),
            "label": label or module_def.get("label", ""),
            "is_trigger": is_trigger,
            "mapper": {},  # Field mappings — to be configured by user
            "metadata": {
                "designer": {
                    "x": (module_id - 1) * 300,
                    "y": 0,
                }
            },
        }

    def _build_scheduling(self, trigger_text: str) -> Dict:
        """Build the scheduling config for a Make.com scenario."""
        text_lower = trigger_text.lower()

        if any(kw in text_lower for kw in ["webhook", "form", "email", "new ", "crm"]):
            return {"type": "indefinitely", "interval": 900}  # Poll every 15 min
        elif "daily" in text_lower or "every day" in text_lower:
            return {"type": "daily", "time": "09:00"}
        elif "weekly" in text_lower or "monday" in text_lower:
            return {"type": "weekly", "day": 1, "time": "09:00"}
        else:
            return {"type": "indefinitely", "interval": 900}

    def _build_implementation_guide(self, opportunity: AutomationOpportunity) -> List[str]:
        """Build step-by-step implementation instructions."""
        steps = [
            "1. Log into Make.com (https://make.com) and create a new scenario",
            f"2. Search for and add the trigger module: '{opportunity.trigger}'",
        ]

        for i, action in enumerate(opportunity.actions, start=3):
            app = self._detect_app_from_text(action)
            steps.append(f"{i}. Add module: {app} — {action}")

        steps.extend([
            f"{len(steps) + 1}. Configure field mappings between each module",
            f"{len(steps) + 2}. Test the scenario with a real trigger event",
            f"{len(steps) + 3}. Enable the scenario and monitor the first 5 runs",
        ])

        return steps

    def _build_connections(self, opportunity: AutomationOpportunity) -> List[Dict]:
        """Build list of required app connections."""
        apps_needed = set()

        # From trigger
        trigger_app = self._detect_app_from_text(opportunity.trigger)
        if trigger_app != "Webhook":
            apps_needed.add(trigger_app)

        # From actions
        for action in opportunity.actions:
            apps_needed.add(self._detect_app_from_text(action))

        # From explicit required_apps field
        apps_needed.update(opportunity.required_apps)

        return [
            {
                "app": app,
                "connection_type": "OAuth2" if app in {"Gmail", "Google Sheets", "Google Drive", "Slack"} else "API Key",
                "setup_url": self._get_setup_url(app),
            }
            for app in sorted(apps_needed)
            if app and app != "Unknown"
        ]

    def _detect_app_from_text(self, text: str) -> str:
        """Detect the primary app mentioned in a text string."""
        text_lower = text.lower()
        app_keywords = {
            "Slack": ["slack"],
            "Gmail": ["gmail", "email", "send email"],
            "HubSpot": ["hubspot", "crm"],
            "Salesforce": ["salesforce"],
            "Airtable": ["airtable"],
            "Google Sheets": ["google sheet", "spreadsheet", "gsheet"],
            "Notion": ["notion"],
            "Asana": ["asana", "task"],
            "Trello": ["trello", "card"],
            "Jira": ["jira", "ticket", "issue"],
            "Google Drive": ["google drive", "drive", "folder"],
            "Typeform": ["typeform", "form"],
            "Calendly": ["calendly", "schedule", "calendar"],
            "Stripe": ["stripe", "payment"],
        }
        for app_name, keywords in app_keywords.items():
            if any(kw in text_lower for kw in keywords):
                return app_name
        return "Webhook"

    def _get_setup_url(self, app: str) -> str:
        """Return the connection setup URL for an app in Make.com."""
        urls = {
            "Gmail": "https://www.make.com/en/integrations/gmail",
            "Slack": "https://www.make.com/en/integrations/slack",
            "HubSpot": "https://www.make.com/en/integrations/hubspot",
            "Airtable": "https://www.make.com/en/integrations/airtable",
            "Google Sheets": "https://www.make.com/en/integrations/google-sheets",
            "Notion": "https://www.make.com/en/integrations/notion",
            "Asana": "https://www.make.com/en/integrations/asana",
            "Trello": "https://www.make.com/en/integrations/trello",
            "Jira": "https://www.make.com/en/integrations/jira",
            "Salesforce": "https://www.make.com/en/integrations/salesforce",
        }
        return urls.get(app, "https://www.make.com/en/integrations")
