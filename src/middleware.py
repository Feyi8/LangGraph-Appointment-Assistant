"""
Middleware components for safety, moderation, and control.
"""
import os
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from .state import AppointmentState, ThoughtLogEntry


# Emergency keywords that trigger escalation
EMERGENCY_KEYWORDS = [
    # Cardiac / breathing
    "chest pain", "chest pressure", "heart attack", "cardiac arrest",
    "can't breathe", "cannot breathe", "difficulty breathing", "shortness of breath",
    # Neurological
    "stroke", "seizure", "unconscious", "unresponsive", "passing out", "fainted",
    # Bleeding / trauma
    "bleeding heavily", "severe bleeding", "bleeding", "blood everywhere",
    "eyes are bleeding", "eye bleeding", "bleeding from", "won't stop bleeding",
    "severe injury", "broken bone", "head injury",
    # Pain
    "severe pain", "unbearable pain", "worst pain",
    # Allergic / overdose
    "allergic reaction", "anaphylaxis", "can't swallow", "throat closing",
    "overdose", "took too many", "swallowed wrong",
    # Mental health crisis
    "suicide", "kill myself", "end my life", "want to die",
    # General
    "emergency", "call 911", "need ambulance",
    "choking", "can't see", "lost vision", "vision loss",
]

# PII patterns to detect (simplified)
PII_PATTERNS = [
    "ssn", "social security", "credit card", "password",
    "account number", "routing number"
]


class SafetyMiddleware:
    """
    Combined middleware for:
    - Emergency detection
    - Content moderation
    - PII detection
    - Tool call limits
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
            temperature=0.0,
            api_key=os.getenv("OPENAI_API_KEY")
        )
        self.tool_call_count = 0
        self.max_tool_calls = 10

    def check_emergency(self, state: AppointmentState) -> AppointmentState:
        """
        Two-stage emergency detection:
        1. Fast keyword scan — catches obvious phrases instantly.
        2. LLM fallback — catches natural language like "my head hurts badly"
           or "I feel like I might faint" that keywords would miss.
        """
        user_text = state["user_request"].lower()

        # Stage 1: keyword scan
        detected_keywords = [kw for kw in EMERGENCY_KEYWORDS if kw in user_text]

        if detected_keywords:
            state["is_emergency"] = True
            state["risk_keywords"] = detected_keywords
            state["thought_log"].append({
                "timestamp": datetime.now().isoformat(),
                "node": "SafetyMiddleware",
                "action": "Emergency detected (keyword scan)",
                "details": {"keywords": detected_keywords},
                "decision": "ESCALATE - Emergency detected"
            })
            return state

        # Stage 2: LLM-based semantic detection
        try:
            messages = [
                SystemMessage(content=(
                    "You are a medical triage assistant. "
                    "Determine if the following message describes a medical emergency "
                    "that requires IMMEDIATE attention (e.g. severe pain, injury, difficulty breathing, "
                    "dizziness, fainting, head trauma, eye injury, or any life-threatening symptom). "
                    "Reply with ONLY 'emergency' or 'not_emergency'."
                )),
                HumanMessage(content=state["user_request"])
            ]
            response = self.llm.invoke(messages)
            is_emergency = "emergency" in response.content.lower() and "not_emergency" not in response.content.lower()

            if is_emergency:
                state["is_emergency"] = True
                state["risk_keywords"] = ["llm_detected"]
                state["thought_log"].append({
                    "timestamp": datetime.now().isoformat(),
                    "node": "SafetyMiddleware",
                    "action": "Emergency detected (LLM semantic check)",
                    "details": {"llm_response": response.content.strip()},
                    "decision": "ESCALATE - LLM identified medical emergency"
                })
            else:
                state["is_emergency"] = False
                state["risk_keywords"] = []

        except Exception as e:
            # Fail safe — if LLM check fails, do not block
            state["is_emergency"] = False
            state["risk_keywords"] = []
            state["thought_log"].append({
                "timestamp": datetime.now().isoformat(),
                "node": "SafetyMiddleware",
                "action": "LLM emergency check failed",
                "details": {"error": str(e)},
                "decision": "Proceeding without LLM emergency check"
            })

        return state

    def check_moderation(self, state: AppointmentState) -> AppointmentState:
        """Use LLM to flag inappropriate content."""
        try:
            messages = [
                SystemMessage(content="You are a content moderator. Reply only 'safe' or 'unsafe'."),
                HumanMessage(content=f"Is this content appropriate for a healthcare system: '{state['user_request']}'")
            ]

            response = self.llm.invoke(messages)
            is_safe = "safe" in response.content.lower()

            state["flagged_content"] = not is_safe

            if not is_safe:
                state["thought_log"].append({
                    "timestamp": datetime.now().isoformat(),
                    "node": "SafetyMiddleware",
                    "action": "Content moderation",
                    "details": {},
                    "decision": "Content flagged for review"
                })

        except Exception as e:
            state["flagged_content"] = False
            state["thought_log"].append({
                "timestamp": datetime.now().isoformat(),
                "node": "SafetyMiddleware",
                "action": "Moderation check failed",
                "details": {"error": str(e)},
                "decision": "Proceeding with caution"
            })

        return state

    def check_pii(self, state: AppointmentState) -> AppointmentState:
        """Detect potential PII in user request."""
        user_text = state["user_request"].lower()

        detected_pii = [
            pattern for pattern in PII_PATTERNS
            if pattern in user_text
        ]

        state["pii_detected"] = len(detected_pii) > 0

        if detected_pii:
            state["thought_log"].append({
                "timestamp": datetime.now().isoformat(),
                "node": "SafetyMiddleware",
                "action": "PII detection",
                "details": {"patterns": detected_pii},
                "decision": "Mask sensitive data in logs"
            })

        return state

    def increment_tool_calls(self, state: AppointmentState) -> AppointmentState:
        """Track tool calls to prevent infinite loops."""
        self.tool_call_count += 1

        if self.tool_call_count > self.max_tool_calls:
            state["status"] = "ESCALATE"
            state["thought_log"].append({
                "timestamp": datetime.now().isoformat(),
                "node": "SafetyMiddleware",
                "action": "Tool call limit reached",
                "details": {"count": self.tool_call_count},
                "decision": "ESCALATE - Too many operations"
            })

        return state

    def reset(self):
        """Reset counters for new workflow run."""
        self.tool_call_count = 0


# Singleton instance
safety_middleware = SafetyMiddleware()