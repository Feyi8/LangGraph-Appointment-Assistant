"""
Medical Appointment Assistant - Patient & Staff Interface
Healthcare-themed UI with visible Human-in-the-Loop workflow and loop support.
"""
import os
import gradio as gr
from dotenv import load_dotenv
from .graph import app as workflow_app
from .state import AppointmentState
from .utils import save_thought_log, format_status_display
from .workflow import (
    initialize_state,
    apply_safety_checks,
    classify_intent,
    check_availability,
    generate_response,
    needs_more_info,
    hitl_gate,
    finalize_response,
    continue_with_reply,
    patient_is_done,
)

load_dotenv()

# Global state
current_state: AppointmentState | None = None
workflow_stage = "input"  # Tracks: input, need_info, review, complete

MAX_LOOPS = 3  # Safety cap: never loop more than this many times


# ---------------------------------------------------------------------------
# Helpers — run the graph synchronously via individual node calls
# (LangGraph compile + invoke is still used for the full graph in graph.py,
#  but the loop re-entry is handled here in the UI layer for clarity.)
# ---------------------------------------------------------------------------

def _run_pipeline(state: AppointmentState) -> AppointmentState:
    """
    Run the pipeline up to the HITL gate.
    When waiting_for_slot_selection=True, skip re-classification and safety checks
    — the patient is just picking a number from the alternatives list, so we go
    straight to check_availability which handles the slot-matching logic.
    """
    if state.get("waiting_for_slot_selection"):
        # Fast-path: preserve intent/context, just match the slot and respond
        state["route_taken"].append("fast_path_slot_selection")
        state["status"] = "READY"
        state = check_availability(state)
        state = generate_response(state)
        state = needs_more_info(state)
        if state["status"] not in ("ESCALATE", "NEED_INFO"):
            state = hitl_gate(state)
        return state

    # Normal path
    state = initialize_state(state)
    state = apply_safety_checks(state)
    if state["status"] == "ESCALATE":
        return state
    state = classify_intent(state)
    state = check_availability(state)
    state = generate_response(state)
    state = needs_more_info(state)
    if state["status"] not in ("ESCALATE", "NEED_INFO"):
        state = hitl_gate(state)
    return state


# ---------------------------------------------------------------------------
# UI callbacks
# ---------------------------------------------------------------------------

def submit_request(user_request: str):
    """Patient submits their initial appointment request."""
    global current_state, workflow_stage

    if not user_request.strip():
        return _empty_state_response("⚠️ Please enter your request")

    initial_state: AppointmentState = {
        "user_request": user_request,
        "run_id": "",
        "timestamp": "",
        "loop_count": 0,
        "intent": "unknown",
        "confidence": 0.0,
        "is_emergency": False,
        "risk_keywords": [],
        "flagged_content": False,
        "pii_detected": False,
        "availability_checked": False,
        "slot_available": None,
        "alternative_slots": [],
        "draft_response": "",
        "final_response": "",
        "hitl_required": True,
        "hitl_approved": False,
        "hitl_feedback": "",
        "status": "READY",
        "route_taken": [],
        "thought_log": []
    }

    try:
        result = _run_pipeline(initial_state)
        current_state = result
        return _route_result(result, user_request)

    except Exception as e:
        return _error_response(str(e))


def patient_followup(followup_text: str):
    """Patient provides additional info when system returned NEED_INFO."""
    global current_state, workflow_stage

    if current_state is None:
        return _empty_state_response("❌ No active session. Please start a new request.")

    if not followup_text.strip():
        return _need_info_unchanged()

    # Check if patient signals they are finished
    if patient_is_done(followup_text):
        current_state["draft_response"] = (
            "Thank you! Your request has been noted. "
            "You'll receive a confirmation shortly. "
            "Have a great day! 😊"
        )
        current_state["hitl_approved"] = True
        current_state["final_response"] = current_state["draft_response"]
        current_state["status"] = "READY"
        return _route_result(current_state, current_state.get("user_request", ""))

    # Safety cap
    if current_state.get("loop_count", 0) >= MAX_LOOPS:
        current_state["status"] = "ESCALATE"
        current_state["draft_response"] = (
            "We were unable to gather enough information to process your request automatically. "
            "Please call our office at (555) 123-4567 for personal assistance."
        )
        current_state["hitl_approved"] = True
        current_state["final_response"] = current_state["draft_response"]
        return _route_result(current_state, current_state["user_request"])

    try:
        updated = continue_with_reply(current_state, followup_text)
        # Re-run the pipeline with the enriched request
        result = _run_pipeline(updated)
        current_state = result
        return _route_result(result, result["user_request"])

    except Exception as e:
        return _error_response(str(e))


def staff_approve(edited_draft: str):
    """Staff approves the response (with optional edits)."""
    global current_state, workflow_stage

    if current_state is None:
        return (
            gr.update(visible=False),
            gr.update(visible=True),
            "❌ No active request",
            "",
            gr.update(visible=False)
        )

    current_state["hitl_approved"] = True
    current_state["hitl_feedback"] = edited_draft.strip()
    current_state = finalize_response(current_state)
    workflow_stage = "complete"
    final = current_state.get("final_response", "")

    return (
        gr.update(visible=False),   # review
        gr.update(visible=True),    # complete
        "✅ Response Approved & Ready",
        final,
        gr.update(visible=True)     # download button
    )


def staff_reject():
    """Staff rejects the request."""
    global current_state, workflow_stage

    if current_state is None:
        return (
            gr.update(visible=False),
            gr.update(visible=True),
            "❌ No active request",
            "",
            gr.update(visible=False)
        )

    current_state["hitl_approved"] = False
    current_state = finalize_response(current_state)
    workflow_stage = "complete"

    return (
        gr.update(visible=False),   # review
        gr.update(visible=True),    # complete
        "❌ Request Declined",
        "We're sorry, but we're unable to process this request automatically. "
        "Please call our office at (555) 123-4567 for assistance.",
        gr.update(visible=True)
    )


def download_log():
    global current_state
    if current_state is None:
        return "No log available."
    return save_thought_log(current_state)


def reset_form():
    global current_state, workflow_stage
    current_state = None
    workflow_stage = "input"
    return (
        gr.update(visible=True),    # 0 input
        gr.update(visible=False),   # 1 need_info
        gr.update(visible=False),   # 2 review
        gr.update(visible=False),   # 3 complete
        "💬 **Ready to help!** Enter your appointment request below.",  # 4 status
        "",  # 5 ni request
        "",  # 6 ni draft
        "",  # 7 review request
        "",  # 8 review draft
        "",  # 9 final
        gr.update(visible=False),   # 10 download
        "",  # 11 followup
    )


# ---------------------------------------------------------------------------
# Internal routing helpers
# ---------------------------------------------------------------------------

def _route_result(result: AppointmentState, original_request: str):
    """
    Map workflow result to the correct UI stage.
    Returns 12 values matching ALL_OUTPUTS order:
    0  input_section
    1  need_info_section
    2  review_section
    3  complete_section
    4  status_display
    5  patient_request_display_ni  (need-info original request)
    6  draft_display_ni            (need-info assistant question)
    7  patient_request_display     (review original request)
    8  draft_display               (review editable draft)
    9  final_response_display
    10 download_btn
    11 followup_input
    """
    global workflow_stage

    status = result.get("status", "UNKNOWN")
    draft = result.get("draft_response", "")

    if status == "ESCALATE":
        workflow_stage = "complete"
        result["hitl_approved"] = True
        result["final_response"] = draft
        return (
            gr.update(visible=False),               # 0 input
            gr.update(visible=False),               # 1 need_info
            gr.update(visible=False),               # 2 review
            gr.update(visible=True),                # 3 complete
            "🚨 EMERGENCY — Immediate Action Required",  # 4 status
            "",                                     # 5 ni request (unused)
            "",                                     # 6 ni draft   (unused)
            "",                                     # 7 review request (unused)
            "",                                     # 8 review draft   (unused)
            draft,                                  # 9 final response
            gr.update(visible=True),                # 10 download btn
            "",                                     # 11 followup input (clear)
        )

    elif status == "NEED_INFO":
        workflow_stage = "need_info"
        return (
            gr.update(visible=False),               # 0 input
            gr.update(visible=True),                # 1 need_info ← SHOW THIS
            gr.update(visible=False),               # 2 review
            gr.update(visible=False),               # 3 complete
            "💬 More Information Needed",           # 4 status
            original_request,                       # 5 ni: original request
            draft,                                  # 6 ni: assistant question
            "",                                     # 7 review request (unused)
            "",                                     # 8 review draft   (unused)
            "",                                     # 9 final response (unused)
            gr.update(visible=False),               # 10 download btn
            "",                                     # 11 followup input (clear)
        )

    else:
        # Normal → show HITL review
        workflow_stage = "review"
        return (
            gr.update(visible=False),               # 0 input
            gr.update(visible=False),               # 1 need_info
            gr.update(visible=True),                # 2 review ← SHOW THIS
            gr.update(visible=False),               # 3 complete
            "⏳ Awaiting Medical Staff Review",     # 4 status
            "",                                     # 5 ni request (unused)
            "",                                     # 6 ni draft   (unused)
            original_request,                       # 7 review: original request
            draft,                                  # 8 review: editable draft
            "",                                     # 9 final response (unused)
            gr.update(visible=False),               # 10 download btn
            "",                                     # 11 followup input (clear)
        )


def _empty_state_response(msg: str):
    return (
        gr.update(visible=True),   # 0 input (stay here)
        gr.update(visible=False),  # 1 need_info
        gr.update(visible=False),  # 2 review
        gr.update(visible=False),  # 3 complete
        msg,                       # 4 status
        "", "", "", "",            # 5-8
        "",                        # 9 final
        gr.update(visible=False),  # 10 download
        "",                        # 11 followup
    )


def _error_response(err: str):
    return (
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        f"❌ System Error: {err}",
        "", "", "", "",
        "",
        gr.update(visible=False),
        "",
    )


def _need_info_unchanged():
    """Re-show need_info panel unchanged when followup was empty."""
    return (
        gr.update(visible=False),                           # 0 input
        gr.update(visible=True),                            # 1 need_info
        gr.update(visible=False),                           # 2 review
        gr.update(visible=False),                           # 3 complete
        "💬 Please provide additional details",             # 4 status
        current_state.get("user_request", ""),              # 5 ni request
        current_state.get("draft_response", ""),            # 6 ni draft
        "",                                                 # 7 review request
        "",                                                 # 8 review draft
        "",                                                 # 9 final
        gr.update(visible=False),                           # 10 download
        "",                                                 # 11 followup
    )


# ---------------------------------------------------------------------------
# UI definition
# ---------------------------------------------------------------------------

def create_ui():
    """Create the healthcare-themed interface."""

    custom_css = """
    .medical-header {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        padding: 2.5rem; border-radius: 16px; color: white;
        text-align: center; margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .medical-header h1 { margin: 0; font-size: 2.5rem; font-weight: 700; }
    .medical-header p { margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.95; }
    .stage-card {
        background: white; border: 2px solid #d1fae5;
        border-radius: 12px; padding: 2rem; margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .need-info-box {
        background: #eff6ff; padding: 1rem; border-radius: 8px;
        border-left: 4px solid #3b82f6; color: #1e3a5f;
    }
    """

    theme = gr.themes.Soft(
        primary_hue="emerald", secondary_hue="teal", neutral_hue="slate"
    ).set(
        body_background_fill="*neutral_50",
        button_primary_background_fill="*primary_500",
        button_primary_background_fill_hover="*primary_600",
        block_background_fill="white",
    )

    with gr.Blocks(title="Medical Appointment Assistant", css=custom_css, theme=theme) as demo:

        gr.HTML("""
        <div class="medical-header">
            <h1>🏥 Medical Appointment Assistant</h1>
            <p>Intelligent appointment management with human oversight for your safety</p>
        </div>
        """)

        status_display = gr.Markdown(
            "💬 **Ready to help!** Enter your appointment request below."
        )

        # ── STAGE 1: INPUT ────────────────────────────────────────────────
        with gr.Group(visible=True) as input_section:
            gr.Markdown("## 📝 What can we help you with today?")
            gr.Markdown(
                "You can request to **reschedule**, **cancel**, or get "
                "**preparation instructions** for your appointment."
            )
            patient_input = gr.Textbox(
                label="Your Request",
                placeholder=(
                    "Example: I need to reschedule my MRI appointment "
                    "to next Tuesday at 2 PM because of a work conflict..."
                ),
                lines=5,
            )
            submit_btn = gr.Button("📤 Submit Request", variant="primary", size="lg")

        # ── STAGE 2: NEED MORE INFO (loop) ────────────────────────────────
        with gr.Group(visible=False) as need_info_section:
            gr.Markdown("## 💬 We Need a Little More Information")
            gr.HTML("""
            <div style="background:#dbeafe;padding:1rem;border-radius:8px;
                        border-left:4px solid #3b82f6;color:#1e3a5f;">
            <strong>📋 Our assistant needs more details to process your request.</strong><br>
            Please review the question below and provide the missing information.
            </div>
            """)

            patient_request_display_ni = gr.Textbox(
                label="📋 Your Original Request", interactive=False, lines=2
            )
            gr.Markdown("### 🤖 Assistant's Question")
            draft_display_ni = gr.Textbox(
                label="", lines=5, interactive=False
            )
            gr.Markdown("### ✏️ Your Reply")
            followup_input = gr.Textbox(
                label="",
                placeholder="e.g. I'd like Tuesday March 4th at 2:00 PM...",
                lines=3,
            )
            followup_btn = gr.Button("📤 Send Reply", variant="primary", size="lg")

        # ── STAGE 3: HITL REVIEW ──────────────────────────────────────────
        with gr.Group(visible=False) as review_section:
            gr.Markdown("## ⏳ Staff Review in Progress")
            gr.HTML("""
            <div style="background:#fef3c7;padding:1rem;border-radius:8px;
                        border-left:4px solid #f59e0b;color:#1a1a1a !important;">
            <strong style="color:#78350f;">⏱️ Your request is being reviewed by our medical staff.</strong><br>
            <span style="color:#1a1a1a;">This ensures accuracy and safety for all appointment changes.</span>
            </div>
            """)

            patient_request_display = gr.Textbox(
                label="📋 Your Request", interactive=False, lines=3
            )
            gr.Markdown("### 🤖 Medical Agent's Suggested Response")
            draft_display = gr.Textbox(
                label="", lines=8, interactive=True,
                placeholder="Medical agent's response..."
            )
            gr.Markdown("---")
            gr.Markdown("### 👨‍⚕️ Staff Actions")
            with gr.Row():
                approve_btn = gr.Button("✅ Approve & Send to Patient", variant="primary", scale=2)
                reject_btn  = gr.Button("❌ Decline Request", variant="stop", scale=1)

        # ── STAGE 4: COMPLETE ─────────────────────────────────────────────
        with gr.Group(visible=False) as complete_section:
            gr.Markdown("## ✅ Response Ready")
            final_response_display = gr.Textbox(
                label="📬 Your Response", interactive=False, lines=10
            )
            with gr.Row():
                download_btn   = gr.DownloadButton("📥 Download Decision Log", visible=False, variant="secondary")
                new_request_btn = gr.Button("🔄 Submit Another Request", variant="primary")

        gr.Markdown("""
        ---
        ### 🛡️ Your Safety is Our Priority
        **Human Oversight**: All changes are reviewed by trained medical staff.  
        **Availability Check**: Reschedule requests are verified against the schedule in real time.  
        **Loop Support**: The assistant will ask for clarification if information is missing.  
        **Emergency Detection**: Urgent requests are auto-escalated to immediate care.
        <div style="text-align:center;color:#6b7280;font-size:0.9rem;margin-top:2rem;">
        Powered by LangGraph AI | Built for MBAN 5510 - Agentic AI
        </div>
        """)

        # ── All outputs list (shared shape) ───────────────────────────────
        # NOTE: need-info boxes and review boxes are SEPARATE outputs.
        # _route_result and reset_form must return values in this exact order.
        ALL_OUTPUTS = [
            input_section,              # 0
            need_info_section,          # 1
            review_section,             # 2
            complete_section,           # 3
            status_display,             # 4
            patient_request_display_ni, # 5  need-info: original request
            draft_display_ni,           # 6  need-info: assistant question
            patient_request_display,    # 7  review: original request
            draft_display,              # 8  review: editable draft
            final_response_display,     # 9
            download_btn,               # 10
            followup_input,             # 11 cleared on every transition
        ]

        # Wire submit
        submit_btn.click(
            fn=submit_request,
            inputs=[patient_input],
            outputs=ALL_OUTPUTS,
        )

        # Wire follow-up (NEED_INFO loop)
        followup_btn.click(
            fn=patient_followup,
            inputs=[followup_input],
            outputs=ALL_OUTPUTS,
        )

        new_request_btn.click(
            fn=reset_form,
            inputs=[],
            outputs=ALL_OUTPUTS,
        )

        # Approve / reject only touch the review→complete transition
        approve_btn.click(
            fn=staff_approve,
            inputs=[draft_display],
            outputs=[review_section, complete_section, status_display, final_response_display, download_btn],
        )
        reject_btn.click(
            fn=staff_reject,
            inputs=[],
            outputs=[review_section, complete_section, status_display, final_response_display, download_btn],
        )

        download_btn.click(fn=download_log, inputs=[], outputs=[download_btn])

    return demo


def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ ERROR: OPENAI_API_KEY not found. Add it to your .env file.")
        return

    print("\n" + "=" * 70)
    print("🏥 MEDICAL APPOINTMENT ASSISTANT")
    print("=" * 70)
    print("\n✨ Starting healthcare-themed interface...")
    print("📍 Open in browser: http://localhost:7860\n")

    demo = create_ui()
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860, show_error=True)


if __name__ == "__main__":
    main()