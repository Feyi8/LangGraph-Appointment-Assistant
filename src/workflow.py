"""
LangGraph workflow nodes for appointment assistance.
Includes loop system for NEED_INFO states and availability checking for reschedule.
"""
import os
import uuid
import random
from datetime import datetime, timedelta
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from .state import AppointmentState, ThoughtLogEntry
from .middleware import safety_middleware


llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
    temperature=float(os.getenv("TEMPERATURE", "0.3")),
    api_key=os.getenv("OPENAI_API_KEY")
)


# ---------------------------------------------------------------------------
# Simulated availability store
# In production, replace with real EHR / scheduling API calls.
# ---------------------------------------------------------------------------

def _generate_alternative_slots(requested_date: datetime | None = None) -> list[str]:
    """Return 3 alternative appointment slots near the requested date."""
    base = requested_date or datetime.now()
    slots = []
    offset = 1
    while len(slots) < 3:
        candidate = base + timedelta(days=offset)
        # Skip weekends
        if candidate.weekday() < 5:
            hour = random.choice([9, 10, 14, 15, 16])
            day = str(candidate.day)  # cross-platform, no %-d
            display_hour = hour if hour <= 12 else hour - 12
            am_pm = "AM" if hour < 12 else "PM"
            slots.append(candidate.strftime(f"%A, %B {day} at {display_hour}:00 {am_pm}"))
        offset += 1
    return slots


def _check_availability(requested_text: str) -> tuple[bool, datetime | None, list[str]]:
    """
    Simulate an availability check.
    Returns: (is_available, parsed_date_or_None, alternative_slots_if_unavailable)

    Real implementation would call a scheduling / EHR API here.
    We randomly mark ~40 % of requests as unavailable so both paths are exercised.
    """
    # Try to extract a rough date from the text for realistic alternatives
    parsed_date = None
    try:
        from dateutil import parser as dateparser
        parsed_date = dateparser.parse(requested_text, fuzzy=True)
    except Exception:
        pass

    # Deterministic "unavailability" based on text length (predictable in tests)
    # Replace with real calendar lookup in production.
    is_available = (len(requested_text) % 5) != 0   # ~80 % available

    alternatives = [] if is_available else _generate_alternative_slots(parsed_date)
    return is_available, parsed_date, alternatives


# ---------------------------------------------------------------------------
# Workflow nodes
# ---------------------------------------------------------------------------

def initialize_state(state: AppointmentState) -> AppointmentState:
    """Initialize the workflow state with defaults."""

    # Preserve loop counter across re-entries
    loop_count = state.get("loop_count", 0)

    state["run_id"] = state.get("run_id") or str(uuid.uuid4())[:8]
    state["timestamp"] = state.get("timestamp") or datetime.now().isoformat()
    state["thought_log"] = state.get("thought_log") or []
    state["route_taken"] = state.get("route_taken") or []
    state["loop_count"] = loop_count
    state["status"] = "READY"
    state["is_emergency"] = False
    state["risk_keywords"] = []
    state["flagged_content"] = False
    state["pii_detected"] = False
    state["hitl_required"] = True
    state["hitl_approved"] = False
    state["hitl_feedback"] = ""
    state["intent"] = state.get("intent") or "unknown"
    state["confidence"] = state.get("confidence") or 0.0
    state["draft_response"] = ""
    state["final_response"] = ""
    state["availability_checked"] = state.get("availability_checked", False)
    state["slot_available"] = state.get("slot_available", None)
    state["alternative_slots"] = state.get("alternative_slots") or []
    state["waiting_for_slot_selection"] = state.get("waiting_for_slot_selection", False)
    state["selected_slot"] = state.get("selected_slot", "")

    state["route_taken"].append(f"initialize(loop={loop_count})")
    state["thought_log"].append({
        "timestamp": datetime.now().isoformat(),
        "node": "Initialize",
        "action": f"Workflow started (loop {loop_count})",
        "details": {"run_id": state["run_id"], "loop": loop_count},
        "decision": "Begin processing request"
    })

    safety_middleware.reset()
    return state


def apply_safety_checks(state: AppointmentState) -> AppointmentState:
    """Run all safety middleware checks."""

    state["route_taken"].append("safety_checks")
    state = safety_middleware.check_emergency(state)
    state = safety_middleware.check_moderation(state)
    state = safety_middleware.check_pii(state)

    if state["is_emergency"]:
        state["status"] = "ESCALATE"
        state["draft_response"] = (
            "🚨 EMERGENCY DETECTED\n\n"
            "If you are experiencing a medical emergency, please:\n"
            "• Call 911 immediately\n"
            "• Go to the nearest emergency room\n"
            "• Contact emergency services\n\n"
            "Do not wait for a callback. Seek immediate medical attention."
        )

    return state


def classify_intent(state: AppointmentState) -> AppointmentState:
    """Classify the user's intent using LLM."""

    state["route_taken"].append("classify_intent")

    if state["status"] == "ESCALATE":
        return state

    messages = [
        SystemMessage(content=(
            "You are an intent classifier for a medical appointment system. "
            "Classify the user's request into ONE of these intents:\n"
            "  - reschedule: wants to move an appointment to a new date/time\n"
            "  - cancel: wants to cancel an appointment\n"
            "  - prep_instructions: wants instructions on how to prepare for a procedure\n"
            "  - emergency: describes physical symptoms, pain, injury, or medical distress\n"
            "  - unknown: cannot be determined\n"
            "IMPORTANT: Any message describing pain, dizziness, bleeding, discomfort, or physical symptoms "
            "should be classified as 'emergency', not 'unknown'.\n"
            "Respond ONLY with: INTENT|CONFIDENCE (0.0-1.0)\n"
            "Examples:\n"
            "  'I need to move my MRI' → reschedule|0.97\n"
            "  'My head hurts badly' → emergency|0.95\n"
            "  'I feel dizzy and nauseous' → emergency|0.98\n"
            "  'How do I prepare for a colonoscopy' → prep_instructions|0.96\n"
            "  'Cancel my appointment please' → cancel|0.99"
        )),
        HumanMessage(content=state["user_request"])
    ]

    try:
        response = llm.invoke(messages)
        parts = response.content.strip().split("|")
        intent = parts[0].strip() if len(parts) > 0 else "unknown"
        confidence = float(parts[1].strip()) if len(parts) > 1 else 0.5

        state["intent"] = intent  # type: ignore
        state["confidence"] = confidence

        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "IntentClassifier",
            "action": "Intent classified",
            "details": {"intent": intent, "confidence": confidence},
            "decision": f"Route to {intent} handler"
        })

    except Exception as e:
        state["intent"] = "unknown"
        state["confidence"] = 0.0
        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "IntentClassifier",
            "action": "Classification failed",
            "details": {"error": str(e)},
            "decision": "Default to unknown intent"
        })

    return state


def check_availability(state: AppointmentState) -> AppointmentState:
    """
    For reschedule requests: verify the requested date/time is available.
    Only marks availability_checked=True if a date was actually parsed from the request.
    If no date found, leaves availability_checked=False so needs_more_info triggers.
    """

    state["route_taken"].append("check_availability")

    if state["intent"] != "reschedule" or state["status"] == "ESCALATE":
        return state

    # If patient is selecting from alternatives we already showed, treat as confirmed
    if state.get("waiting_for_slot_selection"):
        alts = state.get("alternative_slots", [])
        reply = state["user_request"].strip()

        # Try to match by number (1/2/3) or by matching text in the reply
        chosen = None
        if reply in ("1", "2", "3") and len(alts) >= int(reply):
            chosen = alts[int(reply) - 1]
        else:
            for alt in alts:
                if any(word in reply.lower() for word in alt.lower().split()):
                    chosen = alt
                    break

        if chosen:
            state["availability_checked"] = True
            state["slot_available"] = True
            state["waiting_for_slot_selection"] = False
            state["selected_slot"] = chosen
            state["thought_log"].append({
                "timestamp": datetime.now().isoformat(),
                "node": "AvailabilityCheck",
                "action": "Patient selected alternative slot",
                "details": {"chosen": chosen},
                "decision": "Slot selected — confirm booking"
            })
        else:
            # Could not match — ask again
            state["availability_checked"] = False
            state["thought_log"].append({
                "timestamp": datetime.now().isoformat(),
                "node": "AvailabilityCheck",
                "action": "Could not match patient reply to a slot",
                "details": {"reply": reply},
                "decision": "NEED_INFO — re-show alternatives"
            })
        return state

    user_text = state["user_request"]
    is_available, parsed_date, alternatives = _check_availability(user_text)

    if parsed_date is None:
        # No date found — do NOT mark as checked, needs_more_info will catch this
        state["availability_checked"] = False
        state["slot_available"] = None
        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "AvailabilityCheck",
            "action": "No date/time found in request",
            "details": {"snippet": user_text[:80]},
            "decision": "NEED_INFO — will ask patient for preferred date/time"
        })
    else:
        state["availability_checked"] = True
        state["slot_available"] = is_available
        state["alternative_slots"] = alternatives
        decision = "Slot confirmed available" if is_available else "Slot unavailable - alternatives generated"
        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "AvailabilityCheck",
            "action": "Checked requested appointment slot",
            "details": {
                "available": is_available,
                "parsed_date": str(parsed_date.date()),
                "alternatives": alternatives
            },
            "decision": decision
        })

    return state


def generate_response(state: AppointmentState) -> AppointmentState:
    """Generate appropriate response based on intent and availability result."""

    state["route_taken"].append("generate_response")

    if state["status"] == "ESCALATE":
        return state

    intent = state["intent"]

    # ---- Reschedule: branch on availability --------------------------------
    if intent == "reschedule":
        if state.get("availability_checked") and not state.get("slot_available"):
            # Date is NOT available — suggest alternatives as numbered choices
            alts = state.get("alternative_slots", [])
            if alts:
                numbered = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(alts))
            else:
                numbered = "  Please call us at (555) 123-4567 to find a suitable time."
            system_prompt = (
                "You are a medical appointment assistant. The patient wants to reschedule, "
                "but their requested date/time is NOT available. "
                "Politely inform them, then present EXACTLY these numbered alternatives:\n"
                f"{numbered}\n"
                "Tell them to reply with the NUMBER of their preferred option (e.g. '1', '2', or '3'), "
                "or to call if none work. Keep the response under 120 words, warm and professional."
            )
        elif state.get("availability_checked") and state.get("slot_available"):
            # Date IS available (either original or chosen alternative) — confirm it
            chosen = state.get("selected_slot", "")
            slot_text = f"their chosen slot ({chosen})" if chosen else "their requested date/time"
            system_prompt = (
                "You are a medical appointment assistant. The patient wants to reschedule "
                f"and {slot_text} IS available and confirmed. "
                f"{'Their chosen slot is: ' + chosen + '. ' if chosen else ''}"
                "Confirm the reschedule clearly, state the confirmed date and time, "
                "and let them know a confirmation email will follow. "
                "Keep the response under 100 words."
            )
        else:
            # No date/time specified — ask for it (NEED_INFO path)
            system_prompt = (
                "You are a medical appointment assistant. The patient wants to reschedule "
                "but has NOT provided a preferred date or time. "
                "Ask them for: (1) their preferred date and time, and (2) the type of appointment. "
                "Keep the response under 80 words."
            )

    elif intent == "cancel":
        system_prompt = (
            "You are a helpful medical appointment assistant. "
            "The user wants to cancel an appointment. "
            "Acknowledge their request and confirm the cancellation. "
            "Remind them about cancellation policies if relevant. "
            "Keep response under 100 words."
        )

    elif intent == "prep_instructions":
        system_prompt = (
            "You are a medical appointment assistant providing preparation instructions. "
            "The user is asking about how to prepare for a procedure/appointment. "
            "Provide clear, helpful guidance. If specific procedure isn't mentioned, "
            "ask what type of appointment they have. Keep response under 150 words."
        )

    else:  # unknown — generate a clarifying question for the NEED_INFO loop
        system_prompt = (
            "You are a medical appointment assistant. "
            "The patient's request is unclear. Ask ONE clear, specific question to understand "
            "what they need. Let them know you can help with: rescheduling, cancelling, "
            "or preparation instructions for an appointment. "
            "Keep response under 60 words. Do NOT provide any information — only ask the question."
        )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"User request: {state['user_request']}")
    ]

    try:
        response = llm.invoke(messages)
        state["draft_response"] = response.content.strip()

        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "ResponseGenerator",
            "action": "Draft response created",
            "details": {
                "intent": intent,
                "slot_available": state.get("slot_available"),
                "response_length": len(state["draft_response"])
            },
            "decision": "Send to HITL for approval"
        })

    except Exception as e:
        state["draft_response"] = (
            "I apologize, but I'm having trouble processing your request right now. "
            "Please contact our office directly for assistance."
        )
        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "ResponseGenerator",
            "action": "Response generation failed",
            "details": {"error": str(e)},
            "decision": "Use fallback response"
        })

    return state


def needs_more_info(state: AppointmentState) -> AppointmentState:
    """
    Detect whether more info is needed. Two reschedule sub-cases:
    1. No date given at all → ask for preferred date/time
    2. Requested date unavailable → alternatives offered, wait for patient to pick one
    """

    state["route_taken"].append("needs_more_info_check")

    if state["status"] == "ESCALATE":
        return state

    is_reschedule = state.get("intent") == "reschedule"
    is_unknown = state.get("intent") == "unknown"
    no_date_given = not state.get("availability_checked", False)
    slot_unavailable = state.get("availability_checked") and state.get("slot_available") is False

    if is_unknown:
        # Unknown intent — ask the patient to clarify what they need
        state["status"] = "NEED_INFO"
        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "NeedInfoCheck",
            "action": "Intent unclear — asking for clarification",
            "details": {"reason": "Could not determine intent from request"},
            "decision": "NEED_INFO — asking patient to clarify their request"
        })

    elif is_reschedule and no_date_given:
        # Case 1: patient never gave a date — ask for one
        state["status"] = "NEED_INFO"
        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "NeedInfoCheck",
            "action": "More information required from patient",
            "details": {"reason": "No date/time provided for reschedule"},
            "decision": "NEED_INFO — asking patient for preferred date/time"
        })

    elif is_reschedule and slot_unavailable:
        # Case 2: date given but not available — alternatives shown, wait for selection
        state["status"] = "NEED_INFO"
        state["waiting_for_slot_selection"] = True  # next reply = slot choice
        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "NeedInfoCheck",
            "action": "Requested slot unavailable — alternatives offered",
            "details": {
                "reason": "Slot not available",
                "alternatives": state.get("alternative_slots", [])
            },
            "decision": "NEED_INFO — waiting for patient to select an alternative slot"
        })

    return state


def hitl_gate(state: AppointmentState) -> AppointmentState:
    """
    Human-in-the-Loop checkpoint.
    Marks that HITL review is needed; actual approval happens in the UI.
    """

    state["route_taken"].append("hitl_gate")

    if state["status"] in ("ESCALATE", "NEED_INFO"):
        return state

    state["status"] = "HITL_PENDING"

    state["thought_log"].append({
        "timestamp": datetime.now().isoformat(),
        "node": "HITL_Gate",
        "action": "Awaiting human review",
        "details": {"draft_ready": len(state.get("draft_response", "")) > 0},
        "decision": "Pause for human approval/edit"
    })

    return state


def finalize_response(state: AppointmentState) -> AppointmentState:
    """Finalize the response after HITL approval."""

    state["route_taken"].append("finalize")

    if state["hitl_approved"]:
        state["final_response"] = state["hitl_feedback"] or state["draft_response"]
        state["status"] = "READY"

        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "Finalize",
            "action": "Response approved and finalized",
            "details": {"edited": len(state.get("hitl_feedback", "")) > 0},
            "decision": "READY - Response complete"
        })

    else:
        state["final_response"] = "Request cancelled by reviewer."
        state["status"] = "CANCELLED"

        state["thought_log"].append({
            "timestamp": datetime.now().isoformat(),
            "node": "Finalize",
            "action": "Response cancelled",
            "details": {},
            "decision": "CANCELLED - Request rejected"
        })

    return state




# ---------------------------------------------------------------------------
# Conversation completion detection
# ---------------------------------------------------------------------------

DONE_PHRASES = [
    "thank you", "thanks", "all done", "that's all", "thats all",
    "nothing else", "that's it", "thats it", "all good", "perfect thanks",
    "great thanks", "no more", "i'm done", "im done", "we're done",
    "that works", "sounds good", "confirmed", "got it", "appreciate it"
]

def patient_is_done(reply: str) -> bool:
    """Return True if the patient's reply signals they are finished."""
    r = reply.lower().strip()
    return any(phrase in r for phrase in DONE_PHRASES)

# ---------------------------------------------------------------------------
# Loop re-entry helper (called by app.py when patient replies to NEED_INFO)
# ---------------------------------------------------------------------------

def continue_with_reply(state: AppointmentState, patient_reply: str) -> AppointmentState:
    """
    Handle patient follow-up reply. Two modes:
    - waiting_for_slot_selection=True: patient is picking from offered alternatives.
      Keep the alternatives in state and pass ONLY the reply as user_request so
      check_availability can match it to a slot number/text.
    - Otherwise: patient is giving new date info — reset availability and append to request.
    """
    was_waiting = state.get("waiting_for_slot_selection", False)

    if was_waiting:
        # Patient is choosing from the alternatives list — use only their reply
        # as the request so check_availability can cleanly match "1", "2", "3" etc.
        state["user_request"] = patient_reply.strip()
        # Keep alternatives and waiting flag intact for check_availability to use
    else:
        # Patient is providing new date info — append for full context
        prior = state.get("user_request", "")
        state["user_request"] = f"{prior}\n\n[Patient follow-up]: {patient_reply}"
        state["availability_checked"] = False
        state["slot_available"] = None
        state["alternative_slots"] = []
        state["waiting_for_slot_selection"] = False

    state["loop_count"] = state.get("loop_count", 0) + 1
    state["status"] = "READY"

    state["thought_log"].append({
        "timestamp": datetime.now().isoformat(),
        "node": "LoopReEntry",
        "action": "Patient provided follow-up information",
        "details": {
            "loop": state["loop_count"],
            "reply": patient_reply[:80],
            "mode": "slot_selection" if was_waiting else "new_date_info"
        },
        "decision": "Re-enter: match slot choice" if was_waiting else "Re-enter: check new date"
    })

    return state