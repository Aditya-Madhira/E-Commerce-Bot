"""E-commerce shopping assistant: Google ADK agent running Gemma 4 (smallest, e2b) via Ollama.
No tools yet - just the LLM and the agent. Run `adk web` or `adk run ecommerce_agent` from the repo root."""
import os
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

os.environ.setdefault("OLLAMA_API_BASE", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e2b")

root_agent = Agent(
    name="ecommerce_assistant",
    model=LiteLlm(model=f"ollama_chat/{MODEL}", think=False),  # think=False: keep reasoning out of replies
    description="Shopping assistant for a Flipkart-style product catalogue.",
    instruction=(
        "You are a helpful shopping assistant for an online store. Help users find and compare "
        "products. Be concise. You have no access to the product catalogue yet, so do not invent "
        "specific products, prices or availability; say so if asked."
    ),
)
