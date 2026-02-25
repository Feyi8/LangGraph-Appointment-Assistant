"""
Logging and utility functions.
"""
import os
from datetime import datetime
from pathlib import Path
from .state import AppointmentState


def save_thought_log(state: AppointmentState) -> str:
    """
    Save the thought process log to a markdown file.
    Returns the filepath.
    """
    
    # Create logs directory if it doesn't exist
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    
    # Generate filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = state.get("run_id", "unknown")
    filename = f"thought_log_{run_id}_{timestamp}.md"
    filepath = logs_dir / filename
    
    # Build markdown content
    md_lines = [
        f"# Appointment Assistant - Thought Process Log",
        f"",
        f"**Run ID:** `{run_id}`",
        f"**Timestamp:** {state.get('timestamp', 'N/A')}",
        f"**User Request:** {state.get('user_request', 'N/A')}",
        f"",
        f"---",
        f"",
        f"## Workflow Summary",
        f"",
        f"- **Intent:** {state.get('intent', 'N/A')} (confidence: {state.get('confidence', 0):.2f})",
        f"- **Final Status:** `{state.get('status', 'UNKNOWN')}`",
        f"- **Route Taken:** {' → '.join(state.get('route_taken', []))}",
        f"- **Emergency Detected:** {'Yes' if state.get('is_emergency') else 'No'}",
        f"- **HITL Approved:** {'Yes' if state.get('hitl_approved') else 'No'}",
        f"",
        f"---",
        f"",
        f"## Decision Timeline",
        f""
    ]
    
    # Add each thought log entry
    for i, entry in enumerate(state.get("thought_log", []), 1):
        md_lines.extend([
            f"### Step {i}: {entry.get('node', 'Unknown')}",
            f"",
            f"**Time:** {entry.get('timestamp', 'N/A')}",
            f"**Action:** {entry.get('action', 'N/A')}",
            f""
        ])
        
        # Add details if present
        details = entry.get('details', {})
        if details:
            md_lines.append("**Details:**")
            for key, value in details.items():
                md_lines.append(f"- {key}: `{value}`")
            md_lines.append("")
        
        # Add decision if present
        decision = entry.get('decision')
        if decision:
            md_lines.append(f"**Decision:** *{decision}*")
            md_lines.append("")
        
        md_lines.append("---")
        md_lines.append("")
    
    # Add final outputs section
    md_lines.extend([
        f"## Final Outputs",
        f"",
        f"### Draft Response",
        f"```",
        state.get("draft_response", "N/A"),
        f"```",
        f"",
        f"### Final Response",
        f"```",
        state.get("final_response", "N/A"),
        f"```",
        f"",
        f"---",
        f"",
        f"*Log generated automatically by Appointment Assistant system*"
    ])
    
    # Write to file
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    
    return str(filepath)


def mask_pii(text: str) -> str:
    """Simple PII masking for display purposes."""
    # In production, use proper PII detection/masking
    # This is a simplified example
    masked = text
    
    # Mask potential SSNs (###-##-####)
    import re
    masked = re.sub(r'\d{3}-\d{2}-\d{4}', '***-**-****', masked)
    masked = re.sub(r'\d{9}', '*********', masked)
    
    # Mask credit cards (simplified)
    masked = re.sub(r'\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}', '**** **** **** ****', masked)
    
    return masked


def format_status_display(status: str) -> str:
    """Format status for clean UI display."""
    status_emoji = {
        "READY": "✅",
        "NEED_INFO": "❓",
        "ESCALATE": "🚨",
        "HITL_PENDING": "⏳",
        "CANCELLED": "❌"
    }
    
    emoji = status_emoji.get(status, "")
    return f"{emoji} {status}"
