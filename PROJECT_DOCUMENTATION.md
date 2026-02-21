# Secure Agent — Project Documentation

> **Secure-by-Design AI Agent System with Live Glass Brain Visualization**
>
> A multi-agent swarm orchestrator that plans, executes, and self-heals complex tasks — with full transparency via a real-time reasoning trace UI.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Technology Stack](#3-technology-stack)
4. [Backend Deep Dive](#4-backend-deep-dive)
5. [Frontend Deep Dive](#5-frontend-deep-dive)
6. [Data Flow & Communication Protocol](#6-data-flow--communication-protocol)
7. [Agent Pipeline](#7-agent-pipeline)
8. [Tool Reference](#8-tool-reference)
9. [State Management](#9-state-management)
10. [Streaming Architecture](#10-streaming-architecture)
11. [Error Handling & Self-Healing](#11-error-handling--self-healing)
12. [Project Structure](#12-project-structure)
13. [Setup & Running](#13-setup--running)
14. [Configuration](#14-configuration)
15. [Design Decisions & Rationale](#15-design-decisions--rationale)

---

## 1. Project Overview

Secure Agent is an AI-powered task orchestration system that addresses three critical gaps in existing AI agent frameworks:

| Innovation | Problem Solved | Implementation |
|---|---|---|
| **Multi-Agent Swarm** | Single-agent systems lack specialization | LangGraph graph with Triage → Planner → Executor → Finalize pipeline |
| **Glass Brain UI** | Black-box reasoning, no transparency | React Flow live graph visualization with color-coded node states |
| **Self-Healing Execution** | Agents crash on errors without recovery | Reflexion loop — automatic retry with error context (up to 3 retries) |

The system uses **Google Gemini 2.5 Pro** as the underlying LLM, communicates over **WebSocket** for real-time streaming, and supports an **interactive, step-by-step** workflow where the user provides feedback at each planning stage.

---

## 2. System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         USER (BROWSER)                           │
│                    Next.js 16 + React Flow                       │
│                    localhost:3000                                 │
└──────────────────────┬───────────────────────────────────────────┘
                       │ WebSocket (ws://localhost:8000/api/chat)
                       │ Bidirectional: prompts ↑ events ↓
┌──────────────────────▼───────────────────────────────────────────┐
│                    FastAPI WebSocket Server                       │
│                    server.py — localhost:8000                     │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │              LangGraph State Machine (graph.py)              │ │
│  │                                                             │ │
│  │  ┌─────────┐    ┌─────────┐    ┌──────────┐    ┌────────┐ │ │
│  │  │ TRIAGE  │───▶│ PLANNER │───▶│ EXECUTOR │───▶│FINALIZE│ │ │
│  │  │  AGENT  │    │  AGENT  │    │  AGENT   │    │        │ │ │
│  │  └────┬────┘    └─────────┘    └─────┬────┘    └────────┘ │ │
│  │       │ chat                         │ self-heal loop      │ │
│  │       ▼                              ▼                     │ │
│  │     [END]                    ┌──────────────┐              │ │
│  │                              │ retry ≤ 3 ?  │──▶ EXECUTOR  │ │
│  │                              └──────────────┘              │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │        Streaming Callback Registry (thread-safe)            │ │
│  │        Keeps send_chunk OUT of LangGraph state              │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  External Services:                                              │
│    • Google Vertex AI (Gemini 2.5 Pro)                          │
│    • DuckDuckGo Search API                                       │
│    • HTTP Scraping (requests + BeautifulSoup)                    │
└──────────────────────────────────────────────────────────────────┘
```

---

## 3. Technology Stack

### Backend

| Component | Technology | Purpose |
|---|---|---|
| Web Framework | **FastAPI** | Async WebSocket server |
| Agent Framework | **LangGraph** | State machine for multi-agent orchestration |
| LLM | **Google Gemini 2.5 Pro** (via `langchain-google-vertexai`) | Reasoning, planning, tool execution |
| Web Search | **DuckDuckGo** (`duckduckgo-search`) | Real-time web search for agents |
| Web Scraping | **requests + BeautifulSoup4** | URL content extraction |
| Config | **python-dotenv** | Environment variable management |
| Runtime | **Python 3.x** with `uvicorn` ASGI server | Async execution |

### Frontend

| Component | Technology | Purpose |
|---|---|---|
| Framework | **Next.js 16** | React SSR framework |
| UI Library | **React 19** | Component rendering |
| Graph Visualization | **React Flow 11** | Live execution trace ("Glass Brain") |
| Styling | **Tailwind CSS 4** + `@tailwindcss/typography` | Dark-theme design system |
| Animation | **Framer Motion** | UI micro-animations |
| Icons | **Lucide React** | Icon library |
| Markdown | **react-markdown** | Agent response rendering |
| HTTP Client | **Axios** | (Available for REST calls) |
| Language | **TypeScript 5** | Type safety |

---

## 4. Backend Deep Dive

### 4.1 File Structure

```
backend/
├── .env                    # Environment variables (GCP credentials, project)
├── agent_state.py          # GraphState TypedDict — shared state schema
├── graph.py                # LangGraph workflow: agents, tools, routing
├── server.py               # FastAPI WebSocket server
├── requirements.txt        # Python dependencies
├── test_agent.py           # CLI test harness (direct graph execution)
├── test_ws.py              # WebSocket integration test client
└── venv/                   # Python virtual environment
```

### 4.2 agent_state.py — State Schema

```python
class GraphState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]  # Append-only chat history
    intent: str                     # "chat" | "orchestrate"
    direct_response: str            # Fast-path reply for chat intent
    plan: List[Dict[str, Any]]      # Planner-generated execution plan
    current_step: int               # Executor's current step index
    error_trace: str                # Last error message (triggers self-healing)
    retry_count: int                # Number of retries for current step
    final_output: str               # Compiled result from all steps
    session_id: str                 # Links to streaming callback registry
```

**Key Design Choice**: The `messages` field uses LangGraph's `operator.add` reducer, meaning updates **append** to the history rather than replacing it. This preserves the full conversation across multiple graph invocations.

**Key Design Choice**: `session_id` is a plain string (not a callable) to ensure the state remains fully serializable. The actual streaming callback is stored in a separate thread-safe registry in `graph.py`.

### 4.3 graph.py — Agent Pipeline & Tools

This is the core of the system. It defines:

1. **Four graph nodes**: `triage_agent`, `planner_agent`, `executor_agent`, `finalize`
2. **Five executor tools**: `search`, `swarm`, `respond`, `scrape`, `deep_research`
3. **Routing logic**: Conditional edges for chat bypass, step iteration, and self-healing
4. **Streaming callback registry**: Thread-safe mechanism to stream LLM tokens to the frontend without polluting LangGraph state

#### Streaming Callback Registry

```python
_chunk_callbacks = {}        # {session_id: async_callback}
_chunk_lock = threading.Lock()

register_chunk_callback(session_id, callback)   # Called by server on WS connect
unregister_chunk_callback(session_id)            # Called by server on WS disconnect
get_chunk_callback(session_id)                   # Called by executor during streaming
```

This pattern keeps callable references **outside** LangGraph's state, avoiding serialization issues if a persistent checkpointer (Redis, SQLite) is added later.

### 4.4 server.py — WebSocket Server

- **Single endpoint**: `ws://localhost:8000/api/chat`
- **Per-connection state**: `chat_history` (in-memory list of `BaseMessage`), `session_id` (UUID)
- **Lifecycle**:
  1. Accept WebSocket → send `status` event → register streaming callback
  2. Loop: receive prompt → build initial state → stream graph events → send typed events to frontend
  3. On disconnect → unregister callback → clean up

- **CORS**: Configured for `http://localhost:3000` (frontend dev server)

---

## 5. Frontend Deep Dive

### 5.1 File Structure

```
frontend/src/
├── app/
│   ├── favicon.ico
│   ├── globals.css          # Tailwind config, CSS custom properties
│   ├── layout.tsx           # Root layout with Geist font, metadata
│   └── page.tsx             # Single-page application (all UI)
└── components/              # (Empty — planned for component extraction)
```

### 5.2 page.tsx — Application UI

A single **client component** (~320 lines) containing all UI and WebSocket logic:

| UI Section | Description |
|---|---|
| **Header** | App title, WS connection indicator (green pulse/red dot), "View Live Graph" button |
| **Chat Area** | Scrollable message list with role-based styling |
| **Input Bar** | Fixed bottom terminal-style input with Send button, disabled when offline |
| **Glass Brain Modal** | Full-screen overlay with React Flow canvas |

#### Message Types & Styling

| Role | Type | Visual Style |
|---|---|---|
| User | — | Blue rounded bubble, right-aligned |
| Agent | `success` | Dark slate with border, left-aligned, markdown-rendered |
| Agent | `error` | Red translucent background, monospaced |
| Agent | `system` | Centered pill, italic, monospaced |
| Agent | streaming | Progressive text append (no type yet, `isStreaming: true`) |

#### Glass Brain Graph Rendering

When a `plan_created` event arrives, the frontend builds React Flow nodes and edges:

- **Orchestrator nodes**: Dark slate boxes labeled `🧠 [ ORCHESTRATOR: TOOL_NAME ]`
- **Swarm sub-agent nodes**: Darker boxes with dashed borders, labeled `🤖 [ AGENT_NAME ]`
- **Edges**: Parent → child with purple dashed animated lines for swarm

**Node color transitions during execution**:

| State | Background | Border |
|---|---|---|
| Pending | `#1e293b` (slate-800) | `#334155` |
| Running | `#eab308` (yellow-500) | `#ca8a04` |
| Success | `#22c55e` (green-500) | `#15803d` |
| Failed | `#ef4444` (red-500) | `#b91c1c` |

---

## 6. Data Flow & Communication Protocol

### WebSocket Message Protocol

All messages are JSON-encoded strings. The `type` field determines the payload schema.

#### Client → Server

```json
{ "prompt": "string" }
```

#### Server → Client

| Type | When Sent | Key Fields |
|---|---|---|
| `status` | On WebSocket connect | `message` |
| `plan_created` | After planner generates plan | `plan` (array of step objects) |
| `step_running` | When executor starts a step | `step_index` |
| `step_success` | When a step completes | `step_index`, `result` |
| `step_error` | When a step fails | `step_index`, `error` |
| `stream_chunk` | During streaming LLM response | `chunk` (token string) |
| `execution_success` | Final compiled output | `result` |
| `system_error` | Unhandled exception | `error` |

### Sequence Diagram — Complex Task

```
Browser                    Server                     LangGraph
  │                          │                           │
  │─── prompt ──────────────▶│                           │
  │                          │──── astream(state) ──────▶│
  │                          │                           │── triage_agent
  │                          │                           │   intent: "orchestrate"
  │                          │                           │── planner_agent
  │◀── plan_created ────────│◀── plan event ────────────│   plan: [{...}]
  │                          │                           │── executor_agent
  │◀── step_running(0) ─────│◀── executor event ────────│   step 0 executing
  │◀── stream_chunk ─────── │◀── callback registry ─────│   (token by token)
  │◀── stream_chunk ─────── │◀── callback registry ─────│
  │◀── step_success(0) ─────│◀── executor event ────────│   step 0 done
  │◀── step_running(1) ─────│◀── executor event ────────│   step 1 executing
  │◀── step_success(1) ─────│◀── executor event ────────│   step 1 done
  │                          │                           │── finalize
  │◀── execution_success ───│◀── finalize event ────────│   final_output
  │                          │                           │
```

---

## 7. Agent Pipeline

### 7.1 Triage Agent

**Purpose**: Gatekeeper that classifies user intent before any heavy processing.

| Decision | Output | Next Node |
|---|---|---|
| Simple greeting / chitchat | `{"intent": "chat", "response": "..."}` | `END` (bypasses entire pipeline) |
| Complex task but missing constraints | `{"intent": "chat", "response": "clarifying question"}` | `END` (asks user for more info) |
| Complex task with enough detail | `{"intent": "orchestrate", "response": ""}` | `planner_agent` |

**Fallback**: If JSON parsing fails, defaults to `"orchestrate"` to avoid blocking.

### 7.2 Planner Agent

**Purpose**: Decomposes the user's request into a sequential execution plan.

**Key Behavioral Rules** (enforced via system prompt):

1. Plans for **only one category** at a time (e.g., transport → accommodation → activities)
2. Is **context-aware** of prior conversation — if transport was already discussed, plans accommodation next
3. Every plan ends with a `respond` step that presents a **concise comparison table** and asks the user to choose
4. Sub-agent instructions enforce **300-word max** with **table format**

**Output**: JSON array of step objects, each initialized with `status: "pending"` and `result: ""`.

### 7.3 Executor Agent

**Purpose**: Walks through the plan step-by-step, executing the tool specified by each step.

**Key Design**: Uses `copy.deepcopy()` on the plan to avoid mutating LangGraph's internal state objects. All mutations happen on the copy, which is returned as a new state.

### 7.4 Router (Conditional Edge)

```python
def router(state):
    if error_trace and retry_count < 3:   → "executor_agent"  # Self-heal
    if current_step < len(plan):          → "executor_agent"  # Next step
    else:                                 → "finalize"        # Done
```

### 7.5 Finalize

Concatenates results from all plan steps into a single `final_output` string.

---

## 8. Tool Reference

### 8.1 `search` — Web Search

| Field | Value |
|---|---|
| Engine | DuckDuckGo (`DDGS().text()`) |
| Max results | 3 |
| Input | `task["instruction"]` is used as the search query |
| Output | Bulleted list of `title: body` pairs |

### 8.2 `swarm` — Parallel Sub-Agents

| Field | Value |
|---|---|
| Execution | `asyncio.gather()` — all sub-agents run concurrently |
| Timeout | 60 seconds (`asyncio.wait_for`) |
| Sub-agent LLM | Same Gemini 2.5 Pro instance |
| Web boost | Sub-agents with "search" or "research" in their role name get live DuckDuckGo results injected into their system prompt |
| Conciseness | Enforced: 300-word max, comparison table format, 3-5 options |

### 8.3 `respond` — Conversational Reply

| Field | Value |
|---|---|
| Purpose | Formatting, summarizing, presenting options, asking questions |
| Streaming | ✅ Token-by-token via callback registry |
| Context | Receives all previous step results as `\nContext:\n...` |

### 8.4 `scrape` — URL Content Extraction

| Field | Value |
|---|---|
| Method | `requests.get()` with 10s timeout |
| Parser | BeautifulSoup `html.parser` |
| Output limit | 2000 characters |

### 8.5 `deep_research` — Comprehensive Research

| Field | Value |
|---|---|
| Pipeline | Search (5 results) → Concurrent scrape → LLM synthesis |
| Scrape method | `asyncio.to_thread` (non-blocking) |
| Scrape timeout | 60 seconds total |
| Scrape limit | 3000 chars per source |
| Streaming | ✅ Token-by-token via callback registry |
| Error handling | Graceful fallback for failed search, empty URLs, and all-failed scrapes |
| LLM persona | "Deep Research AI" — synthesizes with citations, markdown headings |

---

## 9. State Management

### Backend State Flow

```
                    ┌──────────────┐
                    │ Initial State│
                    │ (per prompt) │
                    └──────┬───────┘
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
    ┌──────────┐    ┌──────────┐    ┌──────────────┐
    │ messages │    │  intent  │    │  session_id  │
    │(append)  │    │(replace) │    │  (replace)   │
    └──────────┘    └──────────┘    └──────────────┘
          │                │
          ▼                ▼
    ┌───────────────────────────────────────────────┐
    │        plan, current_step, error_trace,        │
    │        retry_count, final_output               │
    │        (all replace reducers)                  │
    └───────────────────────────────────────────────┘
```

- **Append-only**: `messages` uses `operator.add` — each node's return value is **appended** to the existing list
- **Replace**: All other fields overwrite previous values on each node return

### Frontend State

| State Variable | Type | Purpose |
|---|---|---|
| `messages` | Array | Chat history (user + agent messages) |
| `input` | String | Current text input |
| `ws` | WebSocket | Active connection |
| `isConnected` | Boolean | Connection status |
| `isGraphOpen` | Boolean | Glass Brain modal visibility |
| `nodes` | Node[] | React Flow nodes for current plan |
| `edges` | Edge[] | React Flow edges for current plan |

---

## 10. Streaming Architecture

The system implements **token-by-token streaming** for the `respond` and `deep_research` tools.

### How It Works

1. **Server** creates an async `send_chunk` closure bound to the WebSocket connection
2. **Server** registers this closure in `graph.py`'s thread-safe callback registry, keyed by `session_id`
3. **Executor** retrieves the callback via `get_chunk_callback(session_id)` during LLM streaming
4. Each token is sent as a `{"type": "stream_chunk", "chunk": "..."}` WebSocket message
5. **Frontend** appends tokens to the last agent message (marked `isStreaming: true`)
6. On `execution_success`, the streaming message is finalized with the complete result

### Why Not Pass the Callback in State?

LangGraph serializes state for checkpointing. A Python callable (`async def send_chunk`) is not serializable, which would break if a persistent checkpointer (Redis, SQLite) is added. The registry pattern keeps the callable **outside** state while the serializable `session_id` string acts as the lookup key.

---

## 11. Error Handling & Self-Healing

### Self-Healing Loop

```
Executor fails (error_trace set)
        ↓
Router checks: retry_count < 3?
        ↓ yes
Re-enter Executor (same step)
        ↓
Executor retries with error context
        ↓
Success → continue │ Fail → retry again
                    ↓ retry_count == 3
                  Finalize with error message
```

### Error Handling by Tool

| Tool | Error Scenario | Behavior |
|---|---|---|
| `search` | DuckDuckGo API failure | `retry_count++`, triggers self-heal |
| `swarm` | Sub-agent timeout (>60s) | `retry_count++`, triggers self-heal |
| `respond` | LLM streaming failure | Mark failed, error trace set |
| `scrape` | HTTP timeout / parse failure | `retry_count++`, triggers self-heal |
| `deep_research` | Search failure | `retry_count++`, triggers self-heal |
| `deep_research` | No URLs found | `retry_count++`, triggers self-heal |
| `deep_research` | All scrapes failed | `retry_count++`, triggers self-heal |
| `deep_research` | Scrape timeout (>60s) | `retry_count++`, triggers self-heal |

---

## 12. Project Structure

```
Hackathon/
├── .gitignore
├── PITCH_DECK.md               # Investor pitch deck (15 slides)
├── PROJECT_DOCUMENTATION.md    # This file
├── key.json                    # GCP service account key
│
├── backend/
│   ├── .env                    # GOOGLE_APPLICATION_CREDENTIALS, GOOGLE_CLOUD_PROJECT
│   ├── agent_state.py          # GraphState TypedDict
│   ├── graph.py                # LangGraph agents, tools, routing, streaming registry
│   ├── server.py               # FastAPI WebSocket server
│   ├── requirements.txt        # Python deps
│   ├── test_agent.py           # CLI test
│   ├── test_ws.py              # WebSocket test client
│   └── venv/                   # Virtual environment
│
└── frontend/
    ├── package.json            # Node deps (Next.js, React Flow, Tailwind, etc.)
    ├── tsconfig.json           # TypeScript config
    ├── next.config.ts          # Next.js config
    ├── eslint.config.mjs       # ESLint config
    ├── postcss.config.mjs      # PostCSS (Tailwind)
    ├── public/                 # Static assets (SVGs)
    └── src/
        ├── app/
        │   ├── globals.css     # Tailwind + CSS custom properties
        │   ├── layout.tsx      # Root layout + Geist font
        │   ├── page.tsx        # All UI + WebSocket logic
        │   └── favicon.ico
        └── components/         # (Reserved for component extraction)
```

---

## 13. Setup & Running

### Prerequisites

- **Python 3.10+** with `venv`
- **Node.js 18+** with `npm`
- **Google Cloud** project with Vertex AI API enabled
- **GCP Service Account Key** (`key.json`) with Vertex AI permissions

### Backend Setup

```bash
cd backend

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
echo "GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/to/key.json" > .env
echo "GOOGLE_CLOUD_PROJECT=your-gcp-project-id" >> .env

# Start the server
python server.py
# → Uvicorn running on http://0.0.0.0:8000
```

### Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
# → Next.js running on http://localhost:3000
```

### Access

Open **http://localhost:3000** in your browser. The WebSocket indicator in the header should show **"WS Connected"** (green pulse).

---

## 14. Configuration

### Environment Variables (`backend/.env`)

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_APPLICATION_CREDENTIALS` | ✅ | Absolute path to GCP service account key JSON |
| `GOOGLE_CLOUD_PROJECT` | ✅ | GCP project ID for Vertex AI billing |

### LLM Configuration (`graph.py`, line 18)

```python
llm = ChatVertexAI(
    model_name="gemini-2.5-pro",
    temperature=0.1,
    project=os.environ.get("GOOGLE_CLOUD_PROJECT")
)
```

| Parameter | Value | Rationale |
|---|---|---|
| `model_name` | `gemini-2.5-pro` | Most capable model for multi-step reasoning |
| `temperature` | `0.1` | Low randomness for consistent, deterministic plans |

### Timeouts

| Scope | Value | Location |
|---|---|---|
| Swarm sub-agents | 60 seconds | `graph.py` executor, swarm tool |
| Deep research scraping | 60 seconds | `graph.py` executor, deep_research tool |
| Individual HTTP scrape | 10 seconds | `graph.py` `fetch_url_sync` / scrape tool |
| WS event smoothing | 500ms delay | `server.py` event loop |

---

## 15. Design Decisions & Rationale

### Why LangGraph (not LangChain AgentExecutor)?

LangGraph provides a **state machine** abstraction with explicit nodes and edges, which:
- Enables the **conditional routing** needed for triage bypass and self-healing loops
- Makes the agent flow **deterministic and debuggable** — each node is a named function
- Allows **streaming state updates** per-node, which maps directly to the Glass Brain UI

### Why WebSocket (not REST)?

The agent pipeline produces multiple intermediate events (plan created, step running, step success, streaming tokens). REST would require polling or SSE, while WebSocket provides:
- True bidirectional communication
- Natural event streaming for the Glass Brain UI
- Per-token streaming for responsive chat UX

### Why a Callback Registry (not state)?

LangGraph state must be serializable for checkpointing. Python callables can't be pickled/JSON-serialized. The thread-safe registry pattern keeps the streaming callback **outside** the state boundary while maintaining a clean lookup via `session_id`.

### Why Deep Copy in Executor?

LangGraph merges returned state updates with the current state. Mutating dictionaries inside the `plan` list in-place could cause unpredictable state-merging bugs. `copy.deepcopy()` ensures the executor always returns a fresh, independent plan object.

### Why Step-by-Step Interaction?

Initial testing showed that generating all research (transport, accommodation, activities) in a single swarm step produced **overwhelmingly verbose output**. The step-by-step approach:
- Presents one category at a time with concise comparison tables
- Lets the user provide feedback before proceeding
- Produces shorter, more actionable responses
- Works naturally with the existing multi-turn conversation loop
