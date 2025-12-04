from typing import Any, Dict

class AgentResult:
    def __init__(self, success: bool, data: Dict[str, Any], message: str = ""):
        self.success = success
        self.data = data
        self.message = message

class BaseAgent:
    """Marker base class for agents. Agents implement run(payload)->AgentResult"""
    pass
