# inside agents/requirement_agent.py
from typing import Dict, Any
import json, re
from base import BaseAgent, AgentResult
from ollama_helpers import get_assistant_text

class RequirementAgent(BaseAgent):
    SYSTEM_PROMPT = "You are a Requirements Engineer. Return only a JSON object describing the requirement."

    def run(self, payload: Dict[str, Any]) -> AgentResult:
        user_text = payload.get("text", "")
        if not user_text:
            return AgentResult(False, {}, "No input text provided to RequirementAgent")

        messages = [{"role": "user", "content": f"Requirement: {user_text}\nProvide the JSON."}]
        assistant_text = get_assistant_text(messages, system=self.SYSTEM_PROMPT)

        print("Requirement Agent output:")
        print(assistant_text)

        # parse JSON or extract first JSON block
        try:
            parsed = json.loads(assistant_text)
            return AgentResult(True, parsed, "Parsed requirement")
        except Exception as e:
            m = re.search(r"(\{[\s\S]*\})", assistant_text or "")
            if m:
                try:
                    parsed = json.loads(m.group(1))
                    return AgentResult(True, parsed, "Parsed requirement (extracted JSON)")
                except Exception:
                    pass
            return AgentResult(False, {}, f"Failed to parse JSON from model: {e}. Raw: {(assistant_text or '')[:400]}")
