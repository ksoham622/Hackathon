from langchain_core.messages import HumanMessage, AIMessage
import json
import asyncio
import uuid
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from graph import app as agent_app, register_chunk_callback, unregister_chunk_callback

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.websocket("/api/chat")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    await websocket.send_text(json.dumps({"type": "status", "message": "Connected to Secure Agent"}))
    
    # Store conversation history for this session
    chat_history = []
    session_id = str(uuid.uuid4())
    
    async def send_chunk(chunk: str):
        try:
            await websocket.send_text(json.dumps({"type": "stream_chunk", "chunk": chunk}))
        except Exception:
            pass
    
    register_chunk_callback(session_id, send_chunk)
    
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            prompt = payload.get("prompt", "")
            if not prompt: continue
            
            chat_history.append(HumanMessage(content=prompt))
                
            initial_state = {"messages": chat_history, "intent": "", "direct_response": "", "plan": [], "current_step": 0, "error_trace": "", "retry_count": 0, "session_id": session_id}
            
            try:
                async for event in agent_app.astream(initial_state):
                    for node_name, state_update in event.items():
                        
                        # FAST CHAT BYPASS
                        if node_name == "triage_agent" and state_update.get("intent") == "chat":
                            response_text = state_update.get("direct_response", "").strip()
                            chat_history.append(AIMessage(content=response_text))
                            await websocket.send_text(json.dumps({
                                "type": "execution_success",
                                "result": response_text
                            }))
                            break # Break the inner node_name loop; graph execution will stop naturally as it hits END
                            
                        # PLAN CREATED - Draw the graph upfront
                        if node_name == "planner_agent" and "plan" in state_update:
                            await websocket.send_text(json.dumps({
                                "type": "plan_created",
                                "plan": state_update["plan"]
                            }))
                            
                        # STEP RUNNING / FAILED / SUCCESS - Colorize the nodes
                        if node_name == "executor_agent":
                            plan = state_update.get("plan", [])
                            step_idx = state_update.get("current_step", 0)
                            err = state_update.get("error_trace", "")
                            
                            if err:
                                await websocket.send_text(json.dumps({
                                    "type": "step_error",
                                    "step_index": step_idx,
                                    "error": err
                                }))
                            else:
                                finished_idx = step_idx - 1
                                if finished_idx >= 0 and finished_idx < len(plan):
                                    await websocket.send_text(json.dumps({
                                        "type": "step_success",
                                        "step_index": finished_idx,
                                        "result": plan[finished_idx].get("result", "")
                                    }))
                                if step_idx < len(plan):
                                    await websocket.send_text(json.dumps({
                                        "type": "step_running",
                                        "step_index": step_idx
                                    }))
                                    
                        # FINAL OUTPUT
                        if node_name == "finalize" and "final_output" in state_update:
                            response_text = state_update["final_output"].strip()
                            chat_history.append(AIMessage(content=response_text))
                            await websocket.send_text(json.dumps({
                                "type": "execution_success",
                                "result": response_text
                            }))
                            
                        await asyncio.sleep(0.5) # Smoothing for visual effect
                        
            except Exception as e:
                await websocket.send_text(json.dumps({"type": "system_error", "error": str(e)}))

    except WebSocketDisconnect:
        unregister_chunk_callback(session_id)
        print("Client disconnected")
    except Exception as e:
        unregister_chunk_callback(session_id)
        print(f"Error: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
