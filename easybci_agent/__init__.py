"""Agent core package — AIAgent loop and supporting internals.

Submodules:
  run_agent         — Core AIAgent conversation & tool-calling engine
  iteration_budget  — Thread-safe iteration counter
  parallelism       — Parallel tool execution constants & helpers
  sanitization      — Message/payload sanitization (surrogates, JSON repair)
  stream_filter     — Streaming reasoning-tag suppression
  system_prompt     — Three-tier system prompt assembly
"""
