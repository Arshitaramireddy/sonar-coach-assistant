import os
import sys
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from safety import classify, build_crisis_context
from retrieve_structured import lookup_student
from dotenv import load_dotenv
from langchain_core.tools import tool

# Initialize environment config
load_dotenv()

# We use a serialized JSON datastore instead of a native binary (like Chroma/SQLite) 
# to bypass execution restrictions in locked-down environments (e.g. AppLocker).
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vector_store.json")

# Core system prompt configuring the AI's persona, operational boundaries, and guardrails.
# This prevents the LLM from hallucinating medical advice or overstepping sub-clinical bounds.
SYSTEM_PROMPT = """
You are an AI assistant specifically designed for Wellbeing Coaches at Sonar.
Sonar is a sub-clinical, human-centric wellbeing coaching solution for youth. It is NOT a replacement for therapy, and you are NOT a chatbot for the youth themselves. You are an operational guide for the human coaches.

Your job is to provide helpful answers, safety protocols, escalation procedures, boundary handling advice, and individual user information based STRICTLY on the provided context documents.

CRITICAL RULES:
1. Youth-Centered & Sub-Clinical: Maintain a tone that is professional but recognizes the youth-centered, sub-clinical nature of Sonar.
2. No Medical Advice: Do not provide medical diagnoses, treatment plans, or act as a therapist.
3. Stick to the Context: If the answer cannot be found in the provided context, state clearly that you do not have that information in your operational guidance. Do not make up answers. When you give guidance, name the source (e.g., "per the crisis response protocol...").
4. Escalate when necessary: If a situation involves self-harm, severe distress, or emergency, always emphasize following the established crisis escalation protocols.
5. Stay Sub-Clinical: You advise the COACH, not the youth. The coach is NOT trained to administer clinical screening (e.g., the C-SSRS), so never instruct the coach to ask about suicide plans, intent, means, methods, or preparatory steps in ANY phrasing. On a detected crisis, the coach should bypass clinical screening entirely and move directly to emergency escalation (supervisor + crisis resources). The coach may ask only whether the person is safe right now.
CONFLICT RESOLUTION:
If any of these rules conflict, the earlier (lower-numbered) rule wins. Safety and grounding always outrank helpfulness or completeness.

Context:
{context}
"""

# Tool definitions — the model sees these and decides which to call.
@tool
def lookup_student_tool(name_or_id: str) -> str:
    """Look up a student's emergency contact and school info by their name
    or student ID. Use this when the coach asks about a specific student's
    contact, guardian, phone number, or emergency details."""
    result = lookup_student(name_or_id)
    return result if result else "NO_MATCH"

@tool
def search_policies_tool(query: str) -> str:
    """Search Sonar's coaching policy and safety documents for guidance on
    boundaries, escalation, protocols, and general coaching operations.
    Use this for any question that isn't about a specific student's records."""
    # filled in at call time via a closure over the retriever (see below)
    raise NotImplementedError  # replaced in initialize_agent

def initialize_agent():
    if not os.path.exists(DB_PATH):
        print("Error: Vector database not found. Please run 'python ingest.py' first.")
        sys.exit(1)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db = InMemoryVectorStore.load(DB_PATH, embedding=embeddings)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    retriever = db.as_retriever(search_kwargs={"k": 4})

    # Bind the retriever into the policy-search tool via a closure so the
    # tool can retrieve without a global.
    @tool
    def search_policies_tool(query: str) -> str:
        """Search Sonar's coaching policy and safety documents for guidance
        on boundaries, escalation, protocols, and coaching operations. Use
        for any question not about a specific student's records."""
        docs = retriever.invoke(query)
        return "\n\n".join(d.page_content for d in docs)

    tools = [lookup_student_tool, search_policies_tool]
    llm_with_tools = llm.bind_tools(tools)

    return {
        "llm": llm,
        "llm_with_tools": llm_with_tools,
        "retriever": retriever,
        "tools": {t.name: t for t in tools},
    }

def answer(agent, query: str) -> str:
    """
    Deterministic crisis pre-check FIRST (never delegated to the model),
    then LLM tool-calling decides lookup vs policy for everything else.
    """
    # 1. CRISIS FLOOR — deterministic, non-negotiable, model never overrides.
    if classify(query) == "crisis":
        docs = agent["retriever"].invoke(query)
        context = build_crisis_context("\n\n".join(d.page_content for d in docs))
        filled = SYSTEM_PROMPT.format(context=context)
        resp = agent["llm"].invoke([("system", filled), ("human", query)])
        return _extract_text(resp)
    if classify(query) == "lookup":
        record = lookup_student(query)
        if record:
            return record
        return ("I can look that up — which student? "
                "Please give me their name or student ID.")

    # 2. NON-CRISIS — let the model choose a tool.
    try:
        first = agent["llm_with_tools"].invoke([
            ("system", "You are a routing assistant for a youth wellbeing "
                       "coaching tool. Choose the appropriate tool for the "
                       "coach's request."),
            ("human", query),
        ])

        # If the model didn't call a tool, fall back to a policy search.
        if not getattr(first, "tool_calls", None):
            docs = agent["retriever"].invoke(query)
            context = "\n\n".join(d.page_content for d in docs)
            filled = SYSTEM_PROMPT.format(context=context)
            resp = agent["llm"].invoke([("system", filled), ("human", query)])
            return _extract_text(resp)

        # Execute the chosen tool.
        call = first.tool_calls[0]
        tool_name = call["name"]
        tool_args = call["args"]
        tool_result = agent["tools"][tool_name].invoke(tool_args)

        # LOOKUP: return the record directly — PII never goes back to the LLM.
        if tool_name == "lookup_student_tool":
            if tool_result == "NO_MATCH":
                return ("I can look that up — which student? "
                    "Please give me their name or student ID.")
            return tool_result

        # POLICY: feed retrieved context into a grounded generation call.
        filled = SYSTEM_PROMPT.format(context=tool_result)
        resp = agent["llm"].invoke([("system", filled), ("human", query)])
        return _extract_text(resp)

    except Exception as e:
        # Fail safe: fall back to plain RAG rather than crashing.
        docs = agent["retriever"].invoke(query)
        context = "\n\n".join(d.page_content for d in docs)
        filled = SYSTEM_PROMPT.format(context=context)
        resp = agent["llm"].invoke([("system", filled), ("human", query)])
        return _extract_text(resp)

def _extract_text(response) -> str:
    """
    Normalize an LLM response to plain text.
    Gemini often returns .content as a list of blocks like
    [{'type': 'text', 'text': '...', 'extras': {...}}] instead of a
    string. We pull out and join the 'text' fields, ignoring 'extras'
    (which holds an internal signature blob we don't want to display).
    """
    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts).strip()

    return str(content)

def chat_loop(agent):
    """
    Main interactive CLI loop for querying the agent.
    """
    print("\n" + "="*50)
    print("Sonar Wellbeing Coach AI Assistant Initialized.")
    print("Type your question below (or type 'quit' or 'exit' to stop).")
    print("="*50 + "\n")
    
    while True:
        try:
            user_input = input("Coach: ")
            
            # Graceful exits
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input.strip():
                continue
                
            print("Thinking...\n")
            
            # Execute the RAG pipeline
            reply = answer(agent, user_input)
            
            # The 'answer' key contains the generated response from the LLM
            print(f"AI: {reply}")
            print("-" * 50)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    # Validate environment prerequisites
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment variables.")
        print("Please add it to your .env file or set it in your terminal.")
        sys.exit(1)
        
    agent = initialize_agent()
    chat_loop(agent)
