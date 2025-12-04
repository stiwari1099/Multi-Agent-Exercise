from typing import Dict, Any
import json
import re
import base64
from agents.base import BaseAgent, AgentResult
from ollama_helpers import get_assistant_text

class CodingAgent(BaseAgent):
    SYSTEM_PROMPT = (
        "You are a Software Engineer. Return ONLY a JSON object mapping filename -> file contents (strings). "
        "Do NOT include any explanation or extraneous text; return valid JSON only."
        
    )

    def __init__(self, llm=None, max_retries: int = 2):
        self.llm = llm
        self.max_retries = max_retries

    def _strip_code_fences_and_normalize(self, text: str) -> str:
        if not text:
            return text
        # remove triple backticks and surrounding fences
        text = re.sub(r"^```[\w+-]*\n", "", text)
        text = re.sub(r"\n```$", "", text)
        text = re.sub(r"^`{3}", "", text)
        text = re.sub(r"`{3}$", "", text)
        # normalize fancy arrow (→) to ASCII arrow -> (common LLM artifact)
        text = text.replace("→", "->")
        return text.strip()

    def _try_parse_json(self, text: str) -> dict | None:
        """Try to extract and parse the first JSON object from text; returns dict or None."""
        if not text:
            return None
        cleaned = self._strip_code_fences_and_normalize(text)

        # Try direct json
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        # Try extract first {...} block and parse
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if not m:
            return None
        candidate = m.group(0)

        # quick cleanup: remove trailing commas like ... , }
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)

        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
        return None

    def _try_parse_base64_mapping(self, text: str) -> dict | None:
        """
        Look for JSON mapping filename -> base64encoded string OR mapping with a top-level key
        'base64_files': { filename: "..." } and return dict[filename] -> decoded str, or None.
        """
        parsed = self._try_parse_json(text)
        if not parsed:
            return None

        # If the parsed object looks like {"filename": "<base64>"} or {"base64_files": {...}}
        # detect base64 strings by attempting a decode.
        # If keys look like filenames and values decode as bytes, return decoded mapping.
        candidate_map = {}
        # Case A: top-level key "base64_files"
        if "base64_files" in parsed and isinstance(parsed["base64_files"], dict):
            candidate_map = parsed["base64_files"]
        else:
            # assume top-level mapping
            candidate_map = parsed

        decoded = {}
        success_any = False
        for fname, val in candidate_map.items():
            if not isinstance(val, str):
                return None
            # sometimes model adds surrounding quotes or newlines; clean
            v = val.strip().strip('"').strip()
            try:
                b = base64.b64decode(v, validate=True)
                decoded[fname] = b.decode("utf-8", errors="replace")
                success_any = True
            except Exception:
                # not valid base64 for this file -> fail the base64 parse
                return None
        return decoded if success_any else None

    def run(self, payload: Dict[str, Any]) -> AgentResult:
        requirement = payload.get("requirement")
        prev_files = payload.get("previous_files", None)

        prompt_body = {"requirement": requirement}
        if prev_files:
            prompt_body["previous_files"] = prev_files

        # Primary prompt: ask for JSON mapping filename -> contents
        messages = [
            {
                "role": "user",
                "content": (
                    "Generate code implementing the requirement. "
                    "Return ONLY a JSON object mapping filename -> file contents as strings.\n\n"
                    f"Context:\n{json.dumps(prompt_body, indent=2)}"
                ),
            }
        ]

        assistant_text = get_assistant_text(messages, system=self.SYSTEM_PROMPT)
        print("Coding Agent Raw Output:")
        print((assistant_text or "")[:2000])

        # First attempt: try to parse normal JSON
        parsed = self._try_parse_json(assistant_text)
        if parsed and isinstance(parsed, dict):
            # ensure all file contents are strings (coerce)
            files = {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in parsed.items()}
            return AgentResult(True, {"files": files}, "Generated files (parsed JSON)")

        # Retry loop: ask model to re-emit valid JSON only
        retries = 0
        while parsed is None and retries < self.max_retries:
            retries += 1
            repair_prompt = (
                "The previous response contained the correct data but was NOT valid JSON. "
                "Please re-emit the SAME mapping but return ONLY valid JSON (no explanation, no code fences). "
                "Ensure all file contents are valid JSON strings and properly escaped. "
                "Here is the previous (raw) response for reference:\n\n"
                + (assistant_text or "")
            )
            assistant_text = get_assistant_text([{"role": "user", "content": repair_prompt}], system=self.SYSTEM_PROMPT)
            print(f"Coding Agent repair attempt {retries} Raw Output:")
            print((assistant_text or "")[:2000])
            parsed = self._try_parse_json(assistant_text)
            if parsed and isinstance(parsed, dict):
                files = {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in parsed.items()}
                return AgentResult(True, {"files": files}, "Generated files (repaired JSON)")

        # If still failing, ask for base64-encoded file contents (strong fallback)
        base64_prompt = (
            "Previous attempts to return valid JSON failed due to embedded unescaped code. "
            "Please return a JSON object with a single key `base64_files` mapping filenames to "
            "their base64-encoded contents. Example:\n\n"
            '{"base64_files": {"main.py": "cHJpbnQoJ0hlbGxvJykK", "README.md": "VGhpcyBpcyBhIFJFRU1FRUQ="}}\n\n'
            "Return ONLY the JSON object (no explanation, no markdown)."
        )
        assistant_text = get_assistant_text([{"role": "user", "content": base64_prompt}], system=self.SYSTEM_PROMPT)
        print("Coding Agent base64 fallback Raw Output:")
        print((assistant_text or "")[:2000])

        base64_decoded = self._try_parse_base64_mapping(assistant_text)
        if base64_decoded and isinstance(base64_decoded, dict):
            return AgentResult(True, {"files": base64_decoded}, "Generated files (base64-decoded)")

        # final fallback: fail and return raw for debugging
        return AgentResult(False, {}, f"Failed to parse JSON. Raw: {(assistant_text or '')[:1200]}")
