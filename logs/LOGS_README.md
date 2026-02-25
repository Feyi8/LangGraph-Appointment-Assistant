# Thought Process Logs

This directory contains automatically generated markdown files documenting the AI's decision-making process for each request.

## What's Logged

Each log file includes:
- Run identifier and timestamp
- User's original request
- Intent classification and confidence
- Safety check results (emergency, moderation, PII)
- Complete route through the workflow
- Each node's decision with reasoning
- Draft response vs final approved response

## File Naming

Format: `thought_log_{RUN_ID}_{TIMESTAMP}.md`

Example: `thought_log_a3f8b2c1_20260212_143022.md`

## Purpose

These logs serve multiple purposes:
1. **Audit trail** - Document why each decision was made
2. **Debugging** - Understand workflow behavior
3. **Compliance** - Show human oversight was applied
4. **Learning** - Study the AI's reasoning patterns

## Privacy Note

Logs may be sanitized to mask PII before storage. Always review logs before sharing externally.
