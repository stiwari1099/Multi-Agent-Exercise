from typing import Dict, Any
import json
import re
from agents.base import BaseAgent, AgentResult
from ollama_helpers import get_assistant_text

class DeployAgent(BaseAgent):
    SYSTEM_PROMPT = (
        "You are a DevOps engineer. Given project files and entrypoint, generate a simple deploy script and instructions. "
        "Return JSON mapping filenames to content, e.g., {'deploy.sh': '...', 'instructions.txt': '...'}"
    )

    def __init__(self, llm=None):
        self.llm = llm

    def run(self, payload: Dict[str, Any]) -> AgentResult:
        project = payload.get("project", {}) or {}
        messages = [{"role":"user", "content": f"Project summary: {json.dumps(project)}. Provide deploy script and instructions as JSON."}]
        assistant_text = get_assistant_text(messages, system=self.SYSTEM_PROMPT)
        print("Deploy Agent output (truncated):")
        print((assistant_text or "")[:1000])

        try:
            deploy = json.loads(assistant_text)
            if isinstance(deploy, dict):
                return AgentResult(True, {"deploy": deploy}, "Deploy info generated (parsed JSON)")
        except Exception:
            m = re.search(r"(\{[\s\S]*\})", assistant_text or "")
            if m:
                try:
                    deploy = json.loads(m.group(1))
                    if isinstance(deploy, dict):
                        return AgentResult(True, {"deploy": deploy}, "Deploy info generated (extracted JSON)")
                except Exception:
                    pass

        return AgentResult(False, {}, f"Failed to parse deploy JSON. Raw: {(assistant_text or '')[:800]}")
