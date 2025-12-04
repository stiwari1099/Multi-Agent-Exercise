# ollama_helpers.py
import os
import json
import re
import requests
from typing import List, Dict, Any

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
LLAMA_MODEL = os.getenv("LLAMA_MODEL", "llama3.2")

def _strip_code_fence(s: str) -> str:
    if not isinstance(s, str):
        return s
    s = s.strip()
    s = re.sub(r"^```[\w+-]*\n", "", s)          # opening fence
    s = re.sub(r"\n```$", "", s)                # closing fence
    # also remove single-line fenced ```json ... ``` variants
    s = re.sub(r"^`{3}", "", s)
    s = re.sub(r"`{3}$", "", s)
    return s.strip()

def _extract_from_ollama_response(resp_obj: Any) -> str | None:
    """Extract assistant text from parsed JSON-shaped responses or from ollama client objects."""
    # If it's a dict, handle familiar shapes
    if isinstance(resp_obj, dict):
        if "message" in resp_obj and isinstance(resp_obj["message"], dict):
            return resp_obj["message"].get("content") or resp_obj["message"].get("text")
        if "choices" in resp_obj and isinstance(resp_obj["choices"], list) and resp_obj["choices"]:
            first = resp_obj["choices"][0]
            if isinstance(first, dict):
                m = first.get("message")
                if isinstance(m, dict):
                    return m.get("content") or m.get("text")
                return first.get("text") or first.get("content")
        for k in ("response", "content", "text", "output"):
            if k in resp_obj and isinstance(resp_obj[k], str):
                return resp_obj[k]

   
    # Common shapes: resp.message.content, resp.message, resp.content, resp.text
    try:
        # direct attribute message.content
        msg = getattr(resp_obj, "message", None)
        if msg is not None:
            # msg might be an object with .content or a plain dict
            if isinstance(msg, dict):
                content = msg.get("content") or msg.get("text")
            else:
                content = getattr(msg, "content", None) or getattr(msg, "text", None)
            if isinstance(content, str) and content:
                return content
        # top-level attrs
        for attr in ("content", "text", "response", "output"):
            v = getattr(resp_obj, attr, None)
            if isinstance(v, str) and v:
                return v
        # choices-like attribute
        choices = getattr(resp_obj, "choices", None)
        if choices and isinstance(choices, (list, tuple)) and len(choices) > 0:
            first = choices[0]
            if isinstance(first, dict):
                m = first.get("message")
                if isinstance(m, dict):
                    return m.get("content") or m.get("text")
                return first.get("text") or first.get("content")
            else:
                # maybe an object with message attr
                m = getattr(first, "message", None)
                if m:
                    content = getattr(m, "content", None) or getattr(m, "text", None)
                    if isinstance(content, str) and content:
                        return content
    except Exception:
        pass

    return None

def get_assistant_text(messages: List[Dict[str, str]], system: str | None = None, timeout: int = 60) -> str:
    """
    Prefer official `ollama` client if present, else fallback to /api/chat HTTP POST.
    Ensures returned assistant text is cleaned (code fences removed).
    """
    # prepare messages
    payload_messages = []
    if system:
        payload_messages.append({"role": "system", "content": system})
    payload_messages.extend(messages)

    # --- 1) try official python package (ollama.chat) if installed ---
    try:
        import ollama  
        try:
            resp = ollama.chat(model=os.getenv("LLAMA_MODEL", LLAMA_MODEL), messages=payload_messages)
            # try to extract content
            s = _extract_from_ollama_response(resp)
            if s:
                return _strip_code_fence(s)
            # fallback to string representation (try to extract JSON/markup inside)
            s = str(resp)
            # try to find a code-fenced JSON block in the repr
            m = re.search(r"```[\w+-]*\n([\s\S]*?)\n```", s)
            if m:
                return _strip_code_fence(m.group(0))
            # last resort: return stripped repr
            return _strip_code_fence(s)
        except Exception:
            # ollama lib call failed: fall through to HTTP fallback
            pass
    except Exception:
        # ollama lib not installed, continue to HTTP fallback
        pass

    # --- 2) HTTP one-shot fallback to /api/chat ---
    try:
        url = OLLAMA_URL.rstrip("/") + "/api/chat"
        http_payload = {"model": os.getenv("LLAMA_MODEL", LLAMA_MODEL), "messages": payload_messages}
        r = requests.post(url, json=http_payload, timeout=timeout)

        # fast-path: try JSON
        try:
            data = r.json()
            s = _extract_from_ollama_response(data)
            if s:
                return _strip_code_fence(s)
            # else stringify useful parts
            if isinstance(data, dict) and "choices" in data:
                try:
                    return _strip_code_fence(json.dumps(data["choices"]))
                except Exception:
                    pass
            return _strip_code_fence(json.dumps(data))
        except Exception:
            # not JSON: inspect lines for NDJSON / token blocks
            text = r.text or ""
            parts = []
            for ln in text.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                if ln.startswith("data:"):
                    ln = ln[len("data:"):].strip()
                try:
                    obj = json.loads(ln)
                    s = _extract_from_ollama_response(obj)
                    if s:
                        parts.append(s)
                        continue
                    for k in ("response", "content", "text", "output"):
                        v = obj.get(k)
                        if isinstance(v, str) and v:
                            parts.append(v)
                except Exception:
                    continue
            if parts:
                return _strip_code_fence("".join(parts))
            # final: try to capture a JSON/code block anywhere in body
            m = re.search(r"```[\w+-]*\n([\s\S]*?)\n```", text)
            if m:
                return _strip_code_fence(m.group(1))
            m = re.search(r"(\{[\s\S]*\})", text)
            if m:
                candidate = m.group(1)
                try:
                    parsed = json.loads(candidate)
                    s = _extract_from_ollama_response(parsed)
                    return _strip_code_fence(s or json.dumps(parsed))
                except Exception:
                    return _strip_code_fence(candidate)
            return _strip_code_fence(text)
    except Exception as e:
        return f"[OLLAMA_FALLBACK_ERROR] {e}"
