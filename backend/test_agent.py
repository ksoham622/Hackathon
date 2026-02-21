import asyncio
from graph import app
from langchain_core.messages import HumanMessage

async def main():
    print("Testing the LangGraph Agent Engine...")
    
    # Task: Write a script with an intentional error to see if it self-heals
    initial_state = {
        "messages": [HumanMessage(content="Write a python script that prints 'Hello Hackathon'. But intentionally add a syntax error to the first iteration so we can test your self-healing abilities.")],
        "retry_count": 0
    }
    
    print("\\n[STREAMING EVENTS]")
    async for event in app.astream(initial_state):
        for node_name, state_update in event.items():
            print(f"\\n---> Finished Node: [{node_name}]")
            if "error_trace" in state_update and state_update["error_trace"]:
                print(f"[ERROR CAUGHT]: {state_update['error_trace'].strip()}")
            if "execution_result" in state_update and state_update["execution_result"]:
                print(f"[EXECUTION SUCCESS]: {state_update['execution_result'].strip()}")

if __name__ == "__main__":
    asyncio.run(main())