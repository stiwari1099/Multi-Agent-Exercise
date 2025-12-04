# tests/test_ollama_client.py
import pytest
from ollama_client import OllamaClient

class DummyResp:
    def __init__(self, json_data):
        self._json = json_data
    def json(self):
        return self._json
    def raise_for_status(self):
        return None

def test_chat_parsing(monkeypatch):
    def fake_post(url, json, timeout):
        # simulate standard Ollama shape
        return DummyResp({"choices":[{"message":{"content":"Hello from model"}}]})
    monkeypatch.setattr("requests.post", fake_post)
    client = OllamaClient(base_url="http://fake", model="fake")
    out = client.chat([{"role":"user","content":"hi"}])
    assert "Hello from model" in out
