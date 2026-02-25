"""
LangGraph graph definition with conditional routing and loop support.
"""
from langgraph.graph import StateGraph, END
from .state import AppointmentState
from .workflow import (
    initialize_state,
    apply_safety_checks,
    classify_intent,
    check_availability,
    generate_response,
    needs_more_info,
    hitl_gate,
    finalize_response,
)

MAX_LOOPS = 3


# ---------------------------------------------------------------------------
# Routing functions (used as conditional edges)
# ---------------------------------------------------------------------------

def route_after_safety(state: AppointmentState) -> str:
    if state["status"] == "ESCALATE":
        return "escalate"
    return "continue"


def route_after_needs_info(state: AppointmentState) -> str:
    if state["status"] == "NEED_INFO":
        return "need_info"
    return "continue"


def route_after_hitl(state: AppointmentState) -> str:
    if state["hitl_approved"]:
        return "finalize"
    return "reject"


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    g = StateGraph(AppointmentState)

    # Nodes
    g.add_node("initialize", initialize_state)
    g.add_node("safety_checks", apply_safety_checks)
    g.add_node("classify_intent", classify_intent)
    g.add_node("check_availability", check_availability)
    g.add_node("generate_response", generate_response)
    g.add_node("needs_more_info", needs_more_info)
    g.add_node("hitl_gate", hitl_gate)
    g.add_node("finalize_response", finalize_response)

    # Entry
    g.set_entry_point("initialize")

    # Linear edges
    g.add_edge("initialize", "safety_checks")

    # After safety: escalate terminates, else continue
    g.add_conditional_edges(
        "safety_checks",
        route_after_safety,
        {"escalate": END, "continue": "classify_intent"},
    )

    g.add_edge("classify_intent", "check_availability")
    g.add_edge("check_availability", "generate_response")
    g.add_edge("generate_response", "needs_more_info")

    # After needs_more_info: if NEED_INFO pause (END), else go to HITL
    g.add_conditional_edges(
        "needs_more_info",
        route_after_needs_info,
        {
            # NEED_INFO: surface to UI for patient reply then re-invoke externally
            "need_info": END,
            "continue": "hitl_gate",
        },
    )

    # HITL gate always ends the graph — approval/rejection handled in app.py
    g.add_edge("hitl_gate", END)

    # finalize_response is called directly from app.py after HITL decision
    g.add_edge("finalize_response", END)

    return g.compile()


app = build_graph()
