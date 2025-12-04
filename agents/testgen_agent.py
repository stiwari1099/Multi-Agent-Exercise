from typing import Dict, Any
import json
import re
from agents.base import BaseAgent, AgentResult
from ollama_helpers import get_assistant_text

class TestGenAgent(BaseAgent):
    SYSTEM_PROMPT = (
        "You are a Testing Engineer. Given code files, generate pytest-compatible unit tests and at least one integration test. "
        "Return JSON mapping filename -> test_code strings."
    )

    def __init__(self, llm=None):
        self.llm = llm

    def run(self, payload: Dict[str, Any]) -> AgentResult:
        files = payload.get("files", {}) or {}
        messages = [{"role":"user", "content": f"Code files: {json.dumps(list(files.keys()))}. Generate pytest tests and return JSON mapping filename->contents."}]
        assistant_text = get_assistant_text(messages, system=self.SYSTEM_PROMPT)
        print("TestGen Agent output (truncated):")
        print((assistant_text or "")[:1000])

        try:
            tests = json.loads(assistant_text)
            if isinstance(tests, dict):
                return AgentResult(True, {"tests": tests}, "Tests generated (parsed JSON)")
        except Exception:
            m = re.search(r"(\{[\s\S]*\})", assistant_text or "")
            if m:
                try:
                    tests = json.loads(m.group(1))
                    if isinstance(tests, dict):
                        return AgentResult(True, {"tests": tests}, "Tests generated (extracted JSON)")
                except Exception:
                    pass

        return AgentResult(False, {}, f"Failed to parse tests JSON. Raw: {(assistant_text or '')[:800]}")
