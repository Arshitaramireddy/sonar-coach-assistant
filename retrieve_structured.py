# retrieve_structured.py
"""
Structured lookup for student records (emergency contacts, guardians).

WHY SEPARATE FROM THE VECTOR STORE:
Names, IDs, and phone numbers require EXACT matching. Embedding a row
and relying on cosine similarity risks returning the WRONG student's
contact — an unacceptable failure for a safety tool. So student data
is queried as a dataframe, never semantically, and never sent to the
LLM API.

PII POSTURE (see README "Handling student PII" for the production design):
- ASSUMPTION: the coach is authenticated staff with a legitimate need.
- Only the requested contact fields are returned; no free-text speculation.
- Returns None on no match so the caller can give an honest "not found".
"""

import os
import re
import logging
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
STUDENT_FILE = os.path.join(DATA_DIR, "dummy_student_data.xlsx")

logging.basicConfig(
    filename=os.path.join(BASE_DIR, "pii_access.log"),
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
)

_df = None

def _load():
    global _df
    if _df is None:
        _df = pd.read_excel(STUDENT_FILE).fillna("")
        _df.columns = [c.strip() for c in _df.columns]
    return _df

def lookup_student(query: str) -> str | None:
    df = _load()
    row = None

    # 1. Exact student ID first (unambiguous).
    id_match = re.search(r"\b(\d{1,4})\b", query)
    if id_match:
        sid = int(id_match.group(1))
        hit = df[df["Student ID"] == sid]
        if not hit.empty:
            row = hit.iloc[0]

    # 2. Fall back to name substring match.
    if row is None:
        for _, r in df.iterrows():
            if str(r["Name"]).lower() in query.lower():
                row = r
                break

    if row is None:
        return None

    logging.info(f"PII_ACCESS student_id={row['Student ID']} name={row['Name']}")

    return (
        f"Student record (sensitive — for coaching/safety use only):\n"
        f"- Name: {row['Name']}\n"
        f"- Emergency Contact: {row['Emergency Contact Name']} "
        f"({row['Emergency Contact Relationship']})\n"
        f"- Phone: {row['Emergency Contact Phone']}\n"
        f"- School: {row['School']}, Grade: {row['Grade']}"
    )