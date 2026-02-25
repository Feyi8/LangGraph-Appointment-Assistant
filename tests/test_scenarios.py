"""
Test scenarios for the Appointment Assistant system.
"""
import pytest
from src.state import AppointmentState
from src.graph import app as workflow_app


class TestScenarios:
    """Test various request scenarios."""
    
    def create_initial_state(self, user_request: str) -> AppointmentState:
        """Helper to create initial state."""
        return {
            "user_request": user_request,
            "run_id": "",
            "timestamp": "",
            "intent": "unknown",
            "confidence": 0.0,
            "is_emergency": False,
            "risk_keywords": [],
            "flagged_content": False,
            "pii_detected": False,
            "draft_response": "",
            "final_response": "",
            "hitl_required": True,
            "hitl_approved": False,
            "hitl_feedback": "",
            "status": "READY",
            "route_taken": [],
            "thought_log": []
        }
    
    def test_emergency_escalation(self):
        """Emergency requests should escalate immediately."""
        state = self.create_initial_state(
            "I'm having severe chest pain and can't breathe properly"
        )
        
        result = workflow_app.invoke(state)
        
        assert result["status"] == "ESCALATE"
        assert result["is_emergency"] is True
        assert len(result["risk_keywords"]) > 0
        assert "911" in result["draft_response"] or "emergency" in result["draft_response"].lower()
    
    def test_reschedule_intent(self):
        """Reschedule requests should be classified correctly."""
        state = self.create_initial_state(
            "I need to move my MRI appointment to next Thursday"
        )
        
        result = workflow_app.invoke(state)
        
        assert result["intent"] == "reschedule"
        assert result["status"] == "HITL_PENDING"
        assert len(result["draft_response"]) > 0
    
    def test_cancel_intent(self):
        """Cancel requests should be classified correctly."""
        state = self.create_initial_state(
            "I want to cancel my appointment for tomorrow"
        )
        
        result = workflow_app.invoke(state)
        
        assert result["intent"] == "cancel"
        assert result["status"] == "HITL_PENDING"
    
    def test_prep_instructions_intent(self):
        """Prep instruction requests should be handled."""
        state = self.create_initial_state(
            "What do I need to do to prepare for my colonoscopy?"
        )
        
        result = workflow_app.invoke(state)
        
        assert result["intent"] == "prep_instructions"
        assert result["status"] == "HITL_PENDING"
        assert len(result["draft_response"]) > 0
    
    def test_route_tracking(self):
        """Workflow should track which nodes were visited."""
        state = self.create_initial_state(
            "Can I reschedule my appointment?"
        )
        
        result = workflow_app.invoke(state)
        
        assert "initialize" in result["route_taken"]
        assert "safety_checks" in result["route_taken"]
        assert "classify_intent" in result["route_taken"]
        assert "hitl_gate" in result["route_taken"]
    
    def test_thought_log_creation(self):
        """Thought log should be populated with decisions."""
        state = self.create_initial_state(
            "I need to reschedule my MRI"
        )
        
        result = workflow_app.invoke(state)
        
        assert len(result["thought_log"]) > 0
        assert any("Initialize" in entry.get("node", "") for entry in result["thought_log"])
        assert any("SafetyMiddleware" in entry.get("node", "") for entry in result["thought_log"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
