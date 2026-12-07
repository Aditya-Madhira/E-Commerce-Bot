"""Smoke-test the ADK agent: python scripts/chat_agent.py "your message" """
import asyncio, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from google.adk.runners import InMemoryRunner
from google.genai import types
from ecommerce_agent.agent import root_agent

async def main(msg):
    r = InMemoryRunner(agent=root_agent, app_name="ecommerce")
    s = await r.session_service.create_session(app_name="ecommerce", user_id="u")
    async for ev in r.run_async(user_id="u", session_id=s.id, new_message=types.Content(role="user", parts=[types.Part(text=msg)])):
        if ev.is_final_response() and ev.content: print(ev.content.parts[0].text)
asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "Hi! Who are you and what can you help with?"))
