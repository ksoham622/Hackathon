import copy
import json
import os
import asyncio
import threading
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_vertexai import ChatVertexAI
from langgraph.graph import StateGraph, END
from agent_state import GraphState
from duckduckgo_search import DDGS
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv(override=True)
# GOOGLE_APPLICATION_CREDENTIALS should be set in backend/.env, not hardcoded here.

llm = ChatVertexAI(model_name="gemini-2.5-pro", temperature=0.1, project=os.environ.get("GOOGLE_CLOUD_PROJECT"))

# --- Streaming callback registry ---
# Keeps send_chunk callbacks OUT of LangGraph state to avoid serialization issues.
_chunk_callbacks = {}
_chunk_lock = threading.Lock()

def register_chunk_callback(session_id: str, callback):
    with _chunk_lock:
        _chunk_callbacks[session_id] = callback

def unregister_chunk_callback(session_id: str):
    with _chunk_lock:
        _chunk_callbacks.pop(session_id, None)

def get_chunk_callback(session_id: str):
    with _chunk_lock:
        return _chunk_callbacks.get(session_id)

def triage_agent(state: GraphState):
    """Gatekeeper: Decides if the prompt needs complex orchestration or just a fast chat response."""
    messages = state.get("messages", [])
    system_prompt = """You are the Triage Router for an advanced Swarm Orchestrator. Analyze the conversation.
1. If the user asks for a complex task (like a travel itinerary, a deep research report, etc.) BUT has not provided enough constraints (e.g., dates, mode of transport, budget), you MUST ask them clarifying questions. Output:
{"intent": "chat", "response": "Your clarifying question here"}

2. If it is a simple greeting or chitchat, output:
{"intent": "chat", "response": "Your friendly reply here"}

3. If the user HAS provided enough details for a complex task, or explicitly says "just do it", output:
{"intent": "orchestrate", "response": ""}
Do not use markdown blocks around the JSON."""

    input_messages = list(messages)
    if not input_messages: return {"intent": "chat", "direct_response": "Hello!"}
        
    try:
        res = llm.invoke([SystemMessage(content=system_prompt)] + input_messages)
        content = res.content.strip()
        if content.startswith("```json"): content = content[7:-3]
        elif content.startswith("```"): content = content[3:-3]
        parsed = json.loads(content)
        return {"intent": parsed.get("intent", "orchestrate"), "direct_response": parsed.get("response", "")}
    except:
        return {"intent": "orchestrate", "direct_response": ""}

def route_triage(state: GraphState):
    if state.get("intent") == "chat":
        return END
    return "planner_agent"

def planner_agent(state: GraphState):
    """Planner Agent: Analyzes the prompt and generates a strict sequential plan."""
    messages = state.get("messages", [])
    
    system_prompt = """You are the Master Orchestrator Agent. Your job is to break the user's request down into a sequence of executable tasks.

CRITICAL RULES — INTERACTIVE, STEP-BY-STEP FLOW:
- You MUST plan for ONLY ONE CATEGORY at a time (e.g., only transport OR only accommodation OR only activities — never all at once).
- Look at the FULL conversation history. If the user already received transport options, plan the NEXT category (accommodation). If they received accommodation options, plan activities, and so on.
- Every plan MUST end with a 'respond' step that presents the results as a SHORT COMPARISON TABLE with at most 5 options, and then ASKS the user which option they prefer before proceeding.
- Keep sub-agent instructions focused: tell them to output a BRIEF COMPARISON TABLE (columns: Option, Price, Pros, Cons) with 3-5 options. No long essays. 300 words max.

You have five web-native tools available:
1. 'search': For looking up information on the internet via DuckDuckGo.
2. 'scrape': For extracting the text content of a specific URL.
3. 'swarm': For delegating multiple independent tasks IN PARALLEL to specialized sub-agents. Include a 'sub_tasks' array with 'agent' (role name) and 'instruction'.
4. 'respond': For conversational replies, direct answers, or formatting final output when no web search is needed. Include an 'instruction' detailing what to say.
5. 'deep_research': For comprehensive, in-depth research on a complex topic. It automatically searches, scrapes multiple sources, and synthesizes a detailed report. Include an 'instruction' detailing the research topic.

Output your plan as a raw JSON array of objects. Example for a travel request:
[
  {
    "id": "step_1",
    "desc": "Research Transport Options",
    "tool": "swarm",
    "sub_tasks": [
       {"agent": "Transport Expert", "instruction": "Find the top 3-4 cheapest travel options from Pune to Goa. Output a BRIEF comparison table with columns: Option, Price (per person), Travel Time, Pros, Cons. Max 200 words."}
    ]
  },
  {
    "id": "step_2",
    "desc": "Present Options & Ask User",
    "tool": "respond",
    "instruction": "Present the transport options from step_1 as a clean comparison table. Then ask: 'Which transport option would you like to go with? Once you choose, I'll find accommodation options next.'"
  }
]
Do not use markdown blocks around the JSON."""

    input_messages = list(messages)
    if not input_messages:
        input_messages = [HumanMessage(content="Perform the task.")]
        
    response = llm.invoke([SystemMessage(content=system_prompt)] + input_messages)
    
    try:
        content = response.content.strip()
        if content.startswith("```json"): content = content[7:-3]
        elif content.startswith("```"): content = content[3:-3]
        
        plan = json.loads(content)
        # Initialize status for UI tracking
        for task in plan:
            task["status"] = "pending"
            task["result"] = ""
            
        return {"plan": plan, "current_step": 0, "error_trace": "", "retry_count": 0}
    except Exception as e:
        return {"error_trace": f"Planner failed to generate valid JSON: {str(e)}\\nRaw: {response.content}"}

async def executor_agent(state: GraphState):
    """Executor Agent: Executes the current step in the plan."""
    plan = copy.deepcopy(state.get("plan", []))
    current_step = state.get("current_step", 0)
    error_trace = state.get("error_trace", "")
    
    if current_step >= len(plan):
        return {} # All steps complete
        
    task = plan[current_step]
    task["status"] = "running"
    
    previous_results = "\\n".join([f"Step {t['id']} Result: {t['result']}" for t in plan[:current_step] if t['result']])
    
    # --- TOOL 1: WEB SEARCH ---
    if task["tool"] == "search":
        try:
            results = DDGS().text(task["instruction"], max_results=3)
            res_str = "\\n".join([f"- {r['title']}: {r['body']}" for r in results])
            task["result"] = res_str
            task["status"] = "success"
            return {"plan": plan, "current_step": current_step + 1, "error_trace": "", "retry_count": 0}
        except Exception as e:
            task["status"] = "failed"
            return {"plan": plan, "error_trace": f"Search failed: {str(e)}", "retry_count": state.get("retry_count", 0) + 1}
            
    # --- TOOL 2: SWARM AGENTS (PARALLEL) ---
    elif task["tool"] == "swarm":
        async def run_sub_agent(sub):
            sys_msg = f"""You are a specialized agent: {sub.get('agent', 'Expert')}.
IMPORTANT RULES:
- Be CONCISE. Maximum 300 words.
- Present your findings as a COMPARISON TABLE with columns like: Option | Price | Key Details | Pros | Cons.
- List 3-5 options maximum.
- Do NOT write long paragraphs or essays. The user wants a quick overview to make a decision.
- Use markdown table format."""
            # Give researchers native access to duckduckgo before they process
            if "search" in sub.get("agent", "").lower() or "research" in sub.get("agent", "").lower():
                try:
                    docs = DDGS().text(sub["instruction"], max_results=2)
                    ctx = "\\n".join([f"- {d['title']}: {d['body']}" for d in docs])
                    sys_msg += f"\\n\\nLive Web Context:\\n{ctx}"
                except: pass

            res = await llm.ainvoke([SystemMessage(content=sys_msg), HumanMessage(content=sub["instruction"])])
            return f"🔹 **[{sub.get('agent', 'Agent').upper()}]**:\\n{res.content}"

        # Execute all sub-agents simultaneously with a 60-second timeout
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*(run_sub_agent(st) for st in task.get("sub_tasks", []))),
                timeout=60
            )
            task["result"] = "\\n\\n".join(results)
            task["status"] = "success"
            return {"plan": plan, "current_step": current_step + 1, "error_trace": "", "retry_count": 0}
        except asyncio.TimeoutError:
            task["status"] = "failed"
            return {"plan": plan, "error_trace": "Swarm sub-agents timed out after 60 seconds.", "retry_count": state.get("retry_count", 0) + 1}

    # --- TOOL 4: RESPOND (CONVERSATIONAL) ---
    elif task["tool"] == "respond":
        try:
            instruction = task.get('instruction', 'Acknowledge the task is complete.')
            prompt_content = f"You are the Executor. Fulfill this instruction: {instruction}"
            if previous_results.strip():
                prompt_content += f"\\nContext:\\n{previous_results}"
                
            send_chunk = get_chunk_callback(state.get("session_id", ""))
            response_content = ""
            async for chunk in llm.astream([SystemMessage(content=prompt_content)]):
                token = chunk.content
                response_content += token
                if send_chunk and token:
                    await send_chunk(token)
                    
            task["result"] = response_content
            task["status"] = "success"
            return {"plan": plan, "current_step": current_step + 1, "error_trace": "", "retry_count": 0}
        except Exception as e:
            task["status"] = "failed"
            return {"plan": plan, "error_trace": f"Respond failed: {str(e)}"}
    elif task["tool"] == "scrape":
        try:
            url = task["instruction"]
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.content, 'html.parser')
            text = soup.get_text(separator=' ', strip=True)[:2000] # Limit tokens
            task["result"] = f"Scraped content from {url}:\\n{text}"
            task["status"] = "success"
            return {"plan": plan, "current_step": current_step + 1, "error_trace": "", "retry_count": 0}
        except Exception as e:
            task["status"] = "failed"
            return {"plan": plan, "error_trace": f"Scrape failed: {str(e)}", "retry_count": state.get("retry_count", 0) + 1}
            
    elif task["tool"] == "deep_research":
        try:
            search_query = task["instruction"]
            # 1. Search (with error handling)
            try:
                results = DDGS().text(search_query, max_results=5)
            except Exception as search_err:
                task["status"] = "failed"
                return {"plan": plan, "error_trace": f"Deep research search failed: {str(search_err)}", "retry_count": state.get("retry_count", 0) + 1}

            urls = [r['href'] for r in results if 'href' in r]
            
            # Guard against empty URLs
            if not urls:
                task["status"] = "failed"
                return {"plan": plan, "error_trace": f"Deep research found no scrapeable URLs for: {search_query}", "retry_count": state.get("retry_count", 0) + 1}
            
            # 2. Concurrently scrape
            def fetch_url_sync(url):
                try:
                    resp = requests.get(url, timeout=10)
                    soup = BeautifulSoup(resp.content, 'html.parser')
                    return f"Source: {url}\\n{soup.get_text(separator=' ', strip=True)[:3000]}"
                except:
                    return f"Source: {url}\\nFailed to scrape."

            async def fetch_url(url):
                return await asyncio.to_thread(fetch_url_sync, url)
                
            scraped_contents = await asyncio.wait_for(
                asyncio.gather(*(fetch_url(u) for u in urls)),
                timeout=60
            )
            
            # Filter out failed scrapes before synthesis
            valid_contents = [c for c in scraped_contents if "Failed to scrape" not in c]
            if not valid_contents:
                task["status"] = "failed"
                return {"plan": plan, "error_trace": f"Deep research: all {len(urls)} URLs failed to scrape.", "retry_count": state.get("retry_count", 0) + 1}
            
            # 3. Synthesize
            context = "\\n\\n".join(valid_contents)
            sys_prompt = "You are a Deep Research AI. Synthesize a comprehensive, highly detailed research report based on the provided source materials. Extract key facts, metrics, and arguments. Include citations to the sources where appropriate. Use markdown formatting with headings and bullet points."
            human_prompt = f"Topic: {search_query}\\n\\nSource Materials:\\n{context}"
            
            send_chunk = get_chunk_callback(state.get("session_id", ""))
            response_content = ""
            async for chunk in llm.astream([SystemMessage(content=sys_prompt), HumanMessage(content=human_prompt)]):
                token = chunk.content
                response_content += token
                if send_chunk and token:
                    await send_chunk(token)
            
            task["result"] = response_content
            task["status"] = "success"
            return {"plan": plan, "current_step": current_step + 1, "error_trace": "", "retry_count": 0}
        except Exception as e:
            task["status"] = "failed"
            return {"plan": plan, "error_trace": f"Deep research failed: {str(e)}", "retry_count": state.get("retry_count", 0) + 1}
            
    return {"plan": plan, "error_trace": "Unknown tool specified by planner."}

def router(state: GraphState):
    """Determines whether to continue executing the plan, retry an error, or finish."""
    if state.get("error_trace") and state.get("retry_count", 0) < 3:
        return "executor_agent" # Self-heal loop
    
    if state.get("current_step", 0) < len(state.get("plan", [])):
        return "executor_agent" # Move to next step
        
    return "finalize"

def finalize(state: GraphState):
    """Compiles the final output."""
    if not state.get("plan") and state.get("error_trace"):
         return {"final_output": f"🚨 Critical Error: {state.get('error_trace')}"}
         
    plan = state.get("plan", [])
    final_res = "\\n\\n".join([f"**{t.get('desc', 'Step')}**\\n{t.get('result', 'No result generated.')}" for t in plan if t.get('result')])
    return {"final_output": final_res}

# Build LangGraph
workflow = StateGraph(GraphState)

workflow.add_node("triage_agent", triage_agent)
workflow.add_node("planner_agent", planner_agent)
workflow.add_node("executor_agent", executor_agent)
workflow.add_node("finalize", finalize)

workflow.set_entry_point("triage_agent")
workflow.add_conditional_edges("triage_agent", route_triage)
workflow.add_edge("planner_agent", "executor_agent")
workflow.add_conditional_edges("executor_agent", router)
workflow.add_edge("finalize", END)

app = workflow.compile()