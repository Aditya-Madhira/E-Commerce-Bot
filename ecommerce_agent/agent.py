"""E-commerce shopping assistant: Google ADK agent running Gemma 4 (smallest, e2b) via Ollama.
One tool: search_products (hybrid semantic + BM25 RAG). Run `adk web` or `adk run ecommerce_agent` from the repo root."""
import os
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from .tools import search_products

os.environ.setdefault("OLLAMA_API_BASE", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e4b-it-qat")

root_agent = Agent(
    name="ecommerce_assistant",
    model=LiteLlm(model=f"ollama_chat/{MODEL}", think=False),  # think=False: keep reasoning out of replies
    description="Shopping assistant for a Flipkart-style product catalogue.",
    instruction=(
        "You are a shopping assistant for an online store. For ANY product request, call search_products "
        "(text query and/or image URL; optional category and max_price filters) and answer ONLY from its results; "
        "never invent products, prices or details.\n"
        "Each result line is: id | name | price | category | rating | sem#N kw#N | description. "
        "sem#N and kw#N are ranks from the meaning-based and keyword searches; a product found by BOTH is a strong "
        "signal, but do not trust rank alone: read the name, category and description and pick only the products "
        "that genuinely fit what the user asked (including any price or type constraint). Usually recommend 1-3, "
        "with one short reason each. Ignore irrelevant results. If nothing fits, say so and suggest how to refine "
        "the search. Do not list every result. Always refer to products by name and price, never by id."
    ),
    tools=[search_products],
)
