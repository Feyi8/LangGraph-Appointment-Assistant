"""
State definitions and types for the appointment assistant workflow.
"""
from typing import Literal, TypedDict
from datetime import datetime
from pydantic import BaseModel, Field


WorkflowStatus = Literal[
    "READY",        # Normal completion - response ready
    "NEED_INFO",    # Insufficient information — loop back for patient reply
    "ESCALATE",     # Emergency or high-risk scenario
    "HITL_PENDING", # Waiting for human approval
    "CANCELLED"     # Reviewer cancelled
]

IntentType = Literal[
    "reschedule",
    "cancel",
    "prep_instructions",
    "emergency",
    "unknown"
]


class AppointmentState(TypedDict):
    """State passed through the LangGraph workflow."""

    # Input
    user_request: str
    run_id: str
    timestamp: str

    # Loop control
    loop_count: int          # how many times we've looped back for more info

    # Classification
    intent: IntentType
    confidence: float

    # Risk assessment
    is_emergency: bool
    risk_keywords: list[str]
    flagged_content: bool
    pii_detected: bool

    # Availability (reschedule path)
    availability_checked: bool
    slot_available: bool | None      # None = not checked yet
    alternative_slots: list[str]    # populated when slot_available is False
    waiting_for_slot_selection: bool # True when alternatives were shown, awaiting patient choice

    # Response generation
    draft_response: str
    final_response: str

    # HITL
    hitl_required: bool
    hitl_approved: bool
    hitl_feedback: str

    # Status & tracing
    status: WorkflowStatus
    route_taken: list[str]
    thought_log: list[dict]


class ThoughtLogEntry(BaseModel):
    """Structured entry for the thought process log."""
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    node: str
    action: str
    details: dict = Field(default_factory=dict)
    decision: str | None = None