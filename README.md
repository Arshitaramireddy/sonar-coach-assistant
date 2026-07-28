# Sonar Wellbeing Coach AI Assistant

An operational assistant for youth wellbeing coaches (not the youth themselves).
Coaches ask operational questions and get grounded, safety-aware answers from
Sonar's approved documents. Sub-clinical by design — no diagnosis, no clinical
assessment, defers to escalation.

Built on LangChain with OpenAI (`gpt-4o-mini`, `text-embedding-3-small`).

## Architecture & Technical Decisions

- **Vector store:** LangChain's in-memory store, saved to `vector_store.json`.
  Right-sized for nine documents and swappable for a managed DB at scale.
- **Records aren't embedded:** student data is served by an exact dataframe
  lookup, not semantic search — so a coach never gets the wrong student, and
  PII never touches the LLM.
- **LLM:** `gpt-4o-mini`, temperature `0.2` to stay grounded. Provider is
  swappable via the LangChain interface.
- **Rate limits:** `ingest.py` batches embedding calls with backoff.

## How it works

Queries route three ways:
- **Crisis** — a deterministic keyword check runs first; forces a hardcoded 988 /
  escalation floor regardless of model output. Not delegated to the LLM.
- **Lookup** — exact dataframe lookup for student records; returned directly to
  the coach, never embedded, never sent to the LLM.
- **Operational** — semantic search over the policy PDFs, grounded cited answer.

Crisis and lookup are deterministic keyword pre-checks; only the operational path
delegates routing to the LLM's tool-calling.
Routing is regex-first — unglamorous, but a regex has never had an off day!

## Assumptions

- **Authenticated coach.** The tool assumes an authorized coach is the user;
  authentication/authorization is handled upstream and not implemented here.
- **PII treated as real.** Student data is synthetic but handled as if it were a
  real minor's records — isolated from the embedding store and the LLM, with
  every access written to an audit log (`pii_access.log`). The design reflects
  production handling, not the fact that the data is dummy.
- **Jurisdiction.** Some source documents (e.g. the California minor-consent
  toolkit) are jurisdiction-specific and included as representative operational
  content. A real deployment would use Sonar's actual, jurisdiction-correct
  policies.
- **Single-user CLI.** No concurrency, sessions, or persistence of conversation
  state.

## Setup

Requires Python 3.10+ and an OpenAI API key.

1. **From the project root, (optional) create and activate a virtual environment:**

   *macOS/Linux:*
```bash
   python3 -m venv venv
   source venv/bin/activate
```
   *Windows:*
```bash
   python -m venv venv
   .\venv\Scripts\activate
```

2. **Install dependencies:**
```bash
   pip install -r requirements.txt
```

3. **Add your API key.** Create a `.env` file in the project root:

4. **Add source documents.** Place the PDF protocols and the student-records
   Excel file (`dummy_student_data.xlsx`) in the `data/` folder.

### Ingest data (run once)

Builds the vector store. The script scans `data/` for PDFs, chunks and embeds
them, and serializes the result to `vector_store.json`.
```bash
python ingest.py
```
*Note: embedding calls are batched with backoff to respect API rate limits;
allow a couple of minutes to complete.*

### Run the agent

Once `vector_store.json` exists, launch the interactive CLI:
```bash
python agent.py
```
### Example queries
- *"What should I do if a user mentions self-harm?"* — crisis floor + escalation
- *"What are the boundaries for giving advice?"* — grounded policy retrieval
- *"Emergency contact for Maya Patel?"* — structured record lookup (not embedded)

## Evaluation

Routing accuracy and crisis recall (a hard gate, must be 100%); a check that
crisis answers surface 988 and don't tell the coach to run an assessment.
Generation faithfulness (RAGAS) is the planned next step, deferred for time.

## Known limitations

- **Indirect distress is the main gap.** Keyword routing fires on explicit
  language ("suicide," "self-harm") but misses indirect phrasing ("she keeps
  saying goodbye"). The 988 floor is guaranteed — but only for queries that
  reach the crisis route. Next step: a conservatively-tuned LLM classifier over
  the keyword floor, never instead of it.
- **Crisis-content eval is substring-based** — evadable by paraphrase; production
  would use an LLM judge.
- **Retrieval is plain similarity** — MMR and a better PDF extractor would reduce
  duplicate/noisy chunks.
- **Lookup is a linear scan** with substring name matching — no fuzzy matching or
  disambiguation. Production: NER-based resolution.
- **In-memory JSON store** — right-sized for nine documents, and doesn't pretend
  to be more. Swap for a managed DB (pgvector) at scale.

## Files
- `agent.py` — orchestrator: crisis pre-check, tool-calling router, REPL
- `safety.py` — crisis rules + hardcoded crisis floor
- `retrieve_structured.py` — exact record lookup + access logging
- `ingest.py` — builds the vector store
- `eval.py` — routing + crisis-safety checks
- `vector_store.json`: The serialized vector database (generated after running `ingest.py`).
