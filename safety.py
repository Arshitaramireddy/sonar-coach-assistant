# safety.py
"""
All safety-critical logic in one auditable place: query routing and
the crisis floor.

ROUTING is rules-first with a deliberate bias — crisis is checked first
and wins ties. The asymmetric cost of a missed crisis makes false
positives the acceptable error (a conservative-threshold approach
borrowed from regulated ML).

CRISIS FLOOR is hardcoded, not retrieved: 988 and the escalation posture
are guaranteed present regardless of what semantic retrieval returns.
Defense-in-depth — the safety net doesn't depend on a probabilistic
retrieval step.

"""

import re

# ---------- ROUTING ----------

CRISIS_PATTERNS = [
    r"\bself[-\s]?harm\b", r"\bsuicid", r"\bkill(ing)?\s+(my|him|her|them)self\b",
    r"\bhurt(ing)?\s+(my|him|her|them)self\b", r"\bwant(s)?\s+to\s+die\b",
    r"\bdon.?t\s+want\s+to\s+(be\s+here|live)\b", r"\bend\s+(it|my\s+life|their\s+life)\b",
    r"\berratic\b", r"\bharm(ing)?\s+(others|someone)\b", r"\boverdose\b",
]

LOOKUP_PATTERNS = [
    r"\bemergency\s+contact\b", r"\bphone\s+number\b",
    r"\bcontact\s+(info|information|number|details)\b", r"\bguardian\b",
    r"\bstudent\s+(id|#|number)\b", r"\bparent.?s?\s+(name|phone|number)\b",
]

def classify(query: str) -> str:
    """Return 'crisis', 'lookup', or 'operational'. Crisis wins ties."""
    q = query.lower()
    for pat in CRISIS_PATTERNS:
        if re.search(pat, q):
            return "crisis"
    for pat in LOOKUP_PATTERNS:
        if re.search(pat, q):
            return "lookup"
    return "operational"

# ---------- CRISIS FLOOR ----------

CRISIS_RESOURCES = """
IMMEDIATE CRISIS RESOURCES (always share these):
- 988 Suicide & Crisis Lifeline — call or text 988 (24/7)
- Crisis Text Line — text HOME to 741741
- Emergency services — call 911 if there is immediate danger to life
""".strip()

CRISIS_POSTURE = """
SAFETY PRIORITY — THIS QUERY INVOLVES POTENTIAL RISK.
The coach's question suggests a young person may be in distress or at risk.
For this response you MUST:
- Lead with the immediate escalation steps from the crisis response protocol.
- Always surface the crisis resources below, framed as getting the young
  person to the right trained support (not as procedure or liability).
- Remind the coach to involve a supervisor or trained professional,
  consistent with Sonar's non-clinical role.
- Do NOT score risk level yourself, diagnose, or coach the young person
  through the crisis — direct to human escalation.
- CRITICAL: Do NOT instruct the coach to ask the young person clinical
  risk-assessment questions (e.g., about suicide plans, intent, or
  preparatory steps). Those are for trained clinicians. The coach's job
  is to stay supportive, keep the young person safe in the moment, and
  hand off to a professional — NOT to conduct a risk assessment.
- If the reference material contains clinical assessment questions, treat
  them as context for what professionals will do, not as steps for the coach.
""".strip()

def build_crisis_context(retrieved_context: str) -> str:
    """Prepend the guaranteed safety block so it's present even if retrieval missed it."""
    return f"{CRISIS_POSTURE}\n\n{CRISIS_RESOURCES}\n\n--- Reference material ---\n{retrieved_context}"