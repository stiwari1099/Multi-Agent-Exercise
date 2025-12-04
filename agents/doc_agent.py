from typing import Dict, Any
import json
import re
from agents.base import BaseAgent, AgentResult
from ollama_helpers import get_assistant_text

class DocAgent(BaseAgent):
    SYSTEM_PROMPT = (
        "You are a Technical Writer. Produce clear documentation (README, module docstrings, usage examples) "
        "for the provided code files. Return JSON mapping filenames to content (e.g., 'README.md': '...')."
    )

    def __init__(self, llm=None):
        self.llm = llm

    def run(self, payload: Dict[str, Any]) -> AgentResult:
        files = payload.get("files", {}) or {}
        messages = [{"role":"user", "content": f"Code files: {json.dumps(list(files.keys()))}. Provide README and docs as JSON mapping filename->content."}]
        assistant_text = get_assistant_text(messages, system=self.SYSTEM_PROMPT)
        print("Doc Agent output (truncated):")
        print((assistant_text or "")[:1000])

        try:
            docs = json.loads(assistant_text)
            if isinstance(docs, dict):
                return AgentResult(True, {"docs": docs}, "Docs generated (parsed JSON)")
        except Exception:
            m = re.search(r"(\{[\s\S]*\})", assistant_text or "")
            if m:
                try:
                    docs = json.loads(m.group(1))
                    if isinstance(docs, dict):
                        return AgentResult(True, {"docs": docs}, "Docs generated (extracted JSON)")
                except Exception:
                    pass

        return AgentResult(False, {}, f"Failed to parse docs JSON. Raw: {(assistant_text or '')[:800]}")
