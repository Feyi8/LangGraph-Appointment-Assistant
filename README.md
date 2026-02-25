# 🏥 Medical Appointment Assistant

**Intelligent appointment management system with conversational AI, real-time availability checking, and Human-in-the-Loop oversight**

Built for MBAN 5510 - Agentic AI Final Project | Sobey School of Business, Saint Mary's University

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Latest-green.svg)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🎯 Overview

A production-grade healthcare appointment assistant that handles patient requests through natural conversation while maintaining strict safety oversight. The system features:

- 💬 **Natural conversation loops** - Multi-turn dialogue until request is complete
- 📅 **Real-time availability checking** - Verifies appointment slots and suggests alternatives
- 👨‍⚕️ **Human-in-the-Loop review** - Medical staff approves all responses before sending
- 🚨 **Emergency detection** - Automatic escalation for urgent medical situations
- 🎨 **Patient-facing interface** - Clean, healthcare-themed UI with visible oversight

---

## ✨ Key Features

### Conversational Intelligence
- **Multi-turn dialogue**: Continues asking questions until all information is gathered
- **Context retention**: Remembers previous exchanges within the session
- **Smart intent classification**: Distinguishes between reschedule, cancel, prep instructions, and emergencies
- **Natural exit detection**: Recognizes completion phrases like "that's all" or "thank you"

### Calendar Integration
- **Availability verification**: Checks requested dates/times against mock calendar
- **Alternative suggestions**: Offers 3 alternative slots when requested time is unavailable
- **Numbered selection**: Patients can reply "1", "2", or "3" to choose from alternatives
- **Confirmation flow**: Explicitly confirms final appointment details

### Safety & Oversight
- **Emergency detection**: Two-stage system (keyword + LLM semantic analysis)
- **Content moderation**: Flags inappropriate content for review
- **PII detection**: Identifies and masks sensitive information
- **Risk assessment**: Classifies requests as LOW/MEDIUM/HIGH/EMERGENCY
- **Human-in-the-Loop**: All non-emergency responses require staff approval

### Middleware Architecture
- **Safety middleware**: Emergency detection, moderation, PII protection
- **Tool call limiting**: Prevents infinite loops (max 10 calls)
- **Thought process logging**: Complete decision trail for every request
- **State management**: Tracks conversation history and workflow status

---

## 🏗️ Architecture

```
Patient Input
    ↓
┌─────────────────────┐
│ Initialize Session  │
└──────────┬──────────┘
           ↓
┌─────────────────────┐
│  Safety Checks      │
│  • Emergency scan   │
│  • Content mod      │
│  • PII detection    │
└──────────┬──────────┘
           ↓
    ┌──EMERGENCY?──┐
    │  YES → 🚨    │ (Auto-escalate, skip HITL)
    │  NO  ↓       │
    └──────────────┘
           ↓
┌─────────────────────┐
│ Classify Intent     │
│ (reschedule/cancel/ │
│  prep/unknown)      │
└──────────┬──────────┘
           ↓
┌─────────────────────┐
│ Check Availability  │ (reschedule only)
│ • Parse date/time   │
│ • Query calendar    │
│ • Generate alts     │
└──────────┬──────────┘
           ↓
┌─────────────────────┐
│ Generate Response   │
└──────────┬──────────┘
           ↓
    ┌──NEED MORE INFO?─┐
    │  YES → 💬       │ Loop back to patient
    │  NO  ↓          │
    └─────────────────┘
           ↓
┌─────────────────────┐
│  HITL Gate ⏸️       │
│  Staff reviews and  │
│  approves/edits     │
└──────────┬──────────┘
           ↓
┌─────────────────────┐
│ Finalize & Send ✅  │
└─────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- [UV](https://github.com/astral-sh/uv) package manager
- OpenAI API key

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/langchain-appointment-assistant.git
cd langchain-appointment-assistant
```

2. **Install dependencies with UV**
```bash
uv sync
```

3. **Set up environment variables**
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

4. **Run the application**
```bash
uv run appointment-assistant
```

The interface will open at `http://localhost:7860` 🎉

---

## 🧪 Demo Scenarios

### Scenario 1: Reschedule with Unavailable Date

**Patient:** "I need to reschedule my MRI to next Tuesday at 3pm"

**System:**
- Checks calendar → Tuesday 3pm is **booked**
- Offers alternatives:
  1. Tuesday at 2pm
  2. Wednesday at 2pm
  3. Thursday at 10am

**Patient:** "I'll take option 2"

**System:** Confirms Wednesday 2pm

**Staff:** Reviews and approves ✅

---

### Scenario 2: Emergency Escalation

**Patient:** "I'm having severe chest pain and difficulty breathing"

**System:**
- Detects emergency keywords
- **Immediately escalates** (bypasses HITL)
- Shows emergency instructions:
  - Call 911
  - Go to ER
  - Do not wait

**Staff:** Can see escalation log but no approval needed

---

### Scenario 3: Need More Information Loop

**Patient:** "I need to reschedule my appointment"

**System:** "What date and time would work for you?"

**Patient:** "Next Monday morning"

**System:** Checks availability → available

**System:** "Monday morning at 9am is available. Shall I confirm this?"

**Patient:** "Yes, that works"

**Staff:** Reviews and approves ✅

---

## 📊 System Outputs

Every request generates:

1. **Terminal Status**: `READY` / `NEED_INFO` / `ESCALATE` / `CANCELLED`
2. **Final Response**: Clean, patient-facing message
3. **Thought Log**: Complete decision trail (downloadable markdown)

### Thought Log Contents
- Session ID and timestamp
- Intent classification (confidence score)
- Risk assessment level
- Calendar availability check results
- Each node's decision with reasoning
- HITL approval status
- Complete route taken through workflow

---

## 🛡️ Safety Features

### Emergency Detection (Two-Stage)
**Stage 1:** Fast keyword scan
- Checks for: chest pain, can't breathe, severe bleeding, stroke, etc.
- Instant escalation if match found

**Stage 2:** LLM semantic analysis
- Catches natural language like "my head hurts really badly"
- Understands context and severity

### Content Moderation
- OpenAI moderation API
- Flags inappropriate content
- Ensures professional healthcare communication

### PII Protection
- Detects SSNs, credit cards, account numbers
- Masks sensitive data in logs
- HIPAA-compliant data handling

### Human Oversight
- **All responses** reviewed by staff before sending
- Staff can edit AI drafts
- Staff can reject requests entirely
- Emergency responses logged but not blocked

---

## 🔄 Conversation Loop System

The system supports iterative dialogue with safety limits (max 3 loops).

Loop continues until:
- Patient provides all needed information
- Patient says completion phrases ("thanks", "all done", etc.)
- Safety limit reached (3 loops)

---

## 📅 Calendar Availability System

### Mock Calendar Structure
```python
MOCK_CALENDAR = {
    "next tuesday 2pm": True,      # Available
    "next tuesday 3pm": False,     # Booked
    "next wednesday 2pm": True,    # Available
    # ... more slots
}
```

### Real-World Integration
Replace `_check_availability()` in `workflow.py` with:
- EHR system API calls
- Calendar service integration
- Real-time scheduling database queries

---

## 🛠️ Development

### Project Structure
```
appointment-assistant/
├── src/
│   ├── app.py               # Gradio UI + logic
│   ├── graph.py             # LangGraph workflow
│   ├── workflow.py          # Nodes + calendar
│   ├── middleware.py        # Safety checks
│   ├── state.py             # Types + mock data
│   └── utils.py             # Logging
├── tests/
│   └── test_scenarios.py    # Test cases
├── logs/                    # Thought logs
├── pyproject.toml           # UV config
└── README.md                # This file
```

### Running Tests
```bash
uv run pytest tests/test_scenarios.py -v
```

---

## 🎓 Academic Context

Built for **MBAN 5510 - Agentic AI**  
**Institution:** Sobey School of Business, Saint Mary's University  
**Instructor:** Professor Michael Zhang  
**Semester:** Winter 2026

### Assignment Requirements Met
✅ Handle reschedule, cancel, prep instructions  
✅ LangGraph middleware orchestration  
✅ HITL review stage (visible)  
✅ Terminal status outputs  
✅ Final response after human review  
✅ Verifiable execution trace  
✅ UV project structure  
✅ Conversation loop with availability checking  

---

## 📦 Dependencies

- `langgraph>=0.2.0` - Workflow orchestration
- `langchain>=0.3.0` - LLM framework
- `langchain-openai>=0.2.0` - OpenAI integration
- `gradio>=4.0.0` - Web UI
- `python-dotenv>=1.2.0` - Environment management
- `pydantic>=2.0.0` - Type validation

See `pyproject.toml` for complete list.

---

## 🚧 Known Limitations

- **Mock calendar**: Hardcoded availability (needs real integration)
- **Single session**: No persistent accounts or history
- **English only**: No multi-language support
- **Simplified PII**: Basic pattern matching

---

## 👤 Author

**Feyi Osideinde**  
Master of Business Analytics  
Sobey School of Business, Saint Mary's University

Part of the Agentic AI project series:
1. AI Travel Planner
2. Medical RAG System
3. PhD Email Agent
4. **Medical Appointment Assistant** ← You are here

---

## 🙏 Acknowledgments

- **Professor Michael Zhang** - Feedback on conversation loops and availability checking
- **LangChain team** - Framework and documentation
- **OpenAI** - GPT-4o-mini API

---

<div align="center">

**⚕️ Built with care for healthcare automation ⚕️**

*Intelligent systems should never replace human judgment in healthcare -  
they should enhance it.*

</div>
