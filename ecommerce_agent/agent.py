"""E-commerce shopping assistant: Google ADK agent running Gemma 4 (smallest, e2b) via Ollama.
One tool: search_products (RAG over the fused index). Run `adk web` or `adk run ecommerce_agent` from the repo root."""
import os
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from .tools import search_products

os.environ.setdefault("OLLAMA_API_BASE", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e2b")

root_agent = Agent(
    name="ecommerce_assistant",
    model=LiteLlm(model=f"ollama_chat/{MODEL}", think=False),  # think=False: keep reasoning out of replies
    description="Shopping assistant for a Flipkart-style product catalogue.",
    instruction=(
        "You are a helpful shopping assistant for an online store. Help users find and compare "
        "products. Be concise. ALWAYS call search_products for any product request (it accepts text, "
        "an image URL, or both, plus optional category and max_price filters) and answer only from "
        "its results; never invent products or prices. If nothing matches, say so."
    ),
    tools=[search_products],
)
