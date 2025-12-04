from typing import Dict, Any
import json
import re
from agents.base import BaseAgent, AgentResult
from ollama_helpers import get_assistant_text

class ReviewAgent(BaseAgent):
    SYSTEM_PROMPT = (
        "You are a Senior Code Reviewer. Given code files as JSON mapping filename->contents, "
        "evaluate correctness, edge cases, security concerns, and tests needed. Answer with JSON: "
        '{"pass": true/false, "issues": [...], "suggested_changes": {"filename": "replacement code"}} '
        "Return ONLY that JSON object (no additional commentary)."
    )

    def __init__(self, llm=None, max_retries: int = 2):
        self.llm = llm
        self.max_retries = max_retries

    def _try_parse(self, text: str) -> Any:
        """Try to parse text as JSON, with a couple of safe cleanups."""
        if not text:
            return None
        # strip code fences
        text = re.sub(r"^```[\w+-]*\n", "", text)
        text = re.sub(r"\n```$", "", text)
        text = text.strip()

        # direct parse
        try:
            return json.loads(text)
        except Exception:
            pass

        # extract first {...} block and try again
        m = re.search(r"(\{[\s\S]*\})", text)
        if m:
            candidate = m.group(1)
            # quick cleanup: remove trailing commas before } or ]
            candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                return json.loads(candidate)
            except Exception:
                # attempt to fix unescaped inner quotes inside array items by replacing
                # patterns like: "name" is an issue"  -> "name is an issue"
                # This is heuristic and mild; better to ask the model to reformat.
                candidate_fixed = re.sub(r'(["\'])([^\n]*?)["\']\s+is\s+an?\s+', r'"\2 is ', candidate)
                candidate_fixed = re.sub(r'(\w+)\s+is an empty file', r'"\1 is an empty file"', candidate_fixed)
                try:
                    return json.loads(candidate_fixed)
                except Exception:
                    return None
        return None

    def run(self, payload: Dict[str, Any]) -> AgentResult:
        files = payload.get("files", {}) or {}
        # Give filenames and optionally small snippets to help the reviewer
        files_preview = {k: (v[:200] if isinstance(v, str) else "") for k, v in files.items()}
        messages = [
            {
                "role": "user",
                "content": (
                    "Please review these files and return ONLY the JSON described in the system prompt.\n"
                    f"Files (filenames and short preview):\n{json.dumps(files_preview, indent=2)}\n\n"
                    "Return a JSON object exactly in the form: "
                    '{"pass": true/false, "issues": [...], "suggested_changes": {"filename": "replacement code"}}'
                )
            }
        ]

        assistant_text = get_assistant_text(messages, system=self.SYSTEM_PROMPT)
        print("Review Agent output (initial):")
        print((assistant_text or "")[:1500])

        # First attempt: parse directly / extract first JSON
        parsed = self._try_parse(assistant_text)
        retries = 0

        # If parsing failed, ask the model to re-emit valid JSON only (up to max_retries)
        while parsed is None and retries < self.max_retries:
            retries += 1
            repair_prompt = (
                "The previous response could not be parsed as valid JSON. "
                "Please REPLY ONLY with a valid JSON object (no explanation, no code fences) "
                "matching this schema: "
                '{"pass": true/false, "issues": [...], "suggested_changes": {"filename": "replacement code"}}. '
                "Here is the previous (raw) response for reference:\n\n"
                + (assistant_text or "")
            )
            assistant_text = get_assistant_text([{"role": "user", "content": repair_prompt}], system=self.SYSTEM_PROMPT)
            print(f"Review Agent output (repair attempt {retries}):")
            print((assistant_text or "")[:1500])
            parsed = self._try_parse(assistant_text)

        if parsed is None:
            # final attempt: a permissive extraction for keys we care about
            text = assistant_text or ""
            # try to find values for pass, issues, suggested_changes via regex
            parsed = {"pass": False, "issues": [], "suggested_changes": {}}
            # pass: look for "pass": true or APPROVE etc.
            mpass = re.search(r'"pass"\s*:\s*(true|false)', text, re.IGNORECASE)
            if mpass:
                parsed["pass"] = mpass.group(1).lower() == "true"
            elif re.search(r"\bapprove\b", text, re.IGNORECASE):
                parsed["pass"] = True
            # issues: try to extract quoted phrases or list-like items
            m_issues = re.search(r'"issues"\s*:\s*(\[[^\]]*\])', text, re.IGNORECASE)
            if m_issues:
                try:
                    parsed["issues"] = json.loads(m_issues.group(1))
                except Exception:
                    # fallback: grab quoted fragments
                    parsed["issues"] = re.findall(r'"([^"]+)"', text)
            else:
                # look for bullet lines
                bullets = re.findall(r'[-\*]\s*(.+)', text)
                if bullets:
                    parsed["issues"] = bullets

            # suggested_changes: try to find object after key
            m_sug = re.search(r'"suggested_changes"\s*:\s*(\{[\s\S]*\})', text, re.IGNORECASE)
            if m_sug:
                try:
                    parsed["suggested_changes"] = json.loads(m_sug.group(1))
                except Exception:
                    parsed["suggested_changes"] = {}
            # if still empty and nothing sensible, fail
            if not parsed["issues"] and not parsed["suggested_changes"] and not parsed["pass"]:
                return AgentResult(False, {}, f"Failed to parse review JSON. Raw: {(assistant_text or '')[:1200]}")

        # Normalize fields
        if parsed.get("issues") is None:
            parsed["issues"] = []
        if parsed.get("suggested_changes") is None:
            parsed["suggested_changes"] = {}
        if isinstance(parsed.get("pass"), str):
            parsed["pass"] = str(parsed.get("pass")).lower() == "true"

        return AgentResult(True, {"review": parsed}, "Review parsed")
