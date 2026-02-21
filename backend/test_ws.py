import asyncio
import websockets
import json

async def test_websocket():
    uri = "ws://localhost:8000/api/chat"
    try:
        async with websockets.connect(uri) as websocket:
            # Wait for connection message
            status = await websocket.recv()
            print(f"[STATUS]: {status}")
            
            # Send a prompt to the agent
            prompt = {"prompt": "Write a python script that prints 'Hello from WebSocket'. Intentionally add a syntax error to test self-healing."}
            print(f"\\n[SENDING]: {prompt['prompt']}")
            await websocket.send(json.dumps(prompt))
            
            # Listen to the streaming React Flow node updates
            print("\\n[STREAMING NODE UPDATES]")
            while True:
                response = await websocket.recv()
                payload = json.loads(response)
                
                event_type = payload.get("type")
                node = payload.get("node", "unknown")
                
                if event_type == "node_update":
                    print(f"🔄 Node [{node}] completed.")
                    if "plan" in payload and payload["plan"]:
                        print(f"   📝 Plan: {payload['plan'][:50]}...")
                elif event_type == "node_error":
                    print(f"❌ Error caught in [{node}]: {payload.get('error', '').strip()}")
                elif event_type == "execution_success":
                    print(f"✅ Success in [{node}]: {payload.get('result', '').strip()}")
                    break # Task finished
                    
    except websockets.exceptions.ConnectionClosed:
         print("Connection closed by server.")
    except Exception as e:
         print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(test_websocket())
