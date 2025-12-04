# orchestrator.py
import time
from typing import Any, Dict
from ollama_client import OllamaClient
from agents.requirement_agent import RequirementAgent
from agents.coding_agent import CodingAgent
from agents.review_agent import ReviewAgent
from agents.doc_agent import DocAgent
from agents.testgen_agent import TestGenAgent
from agents.deploy_agent import DeployAgent

def _ensure_dict_or_empty(x: Any) -> dict:
    if isinstance(x, dict):
        return x
    return {}

class PipelineOrchestrator:
    def __init__(self, llm_client=None):
        self.llm = llm_client or OllamaClient()
        # pass llm to agents for compatibility (they may or may not use it)
        self.requirement_agent = RequirementAgent(self.llm)
        self.coding_agent = CodingAgent(self.llm)
        self.review_agent = ReviewAgent(self.llm)
        self.doc_agent = DocAgent(self.llm)
        self.testgen_agent = TestGenAgent(self.llm)
        self.deploy_agent = DeployAgent(self.llm)

    def run(self, free_text_requirement: str, max_iterations: int = 3):
        # Step 1: Requirements
        print("==> Running RequirementAgent")
        r = self.requirement_agent.run({"text": free_text_requirement})
        print("=======================")
        print("requirement agent result:", r)

        if not r.success:
            raise RuntimeError(f"RequirementAgent failed: {r.message}")
        req = r.data or {}

        iteration = 0
        code_files = {}
        review_data = {"pass": False, "issues": [], "suggested_changes": {}}

        while iteration < max_iterations:
            iteration += 1
            print(f"==> Coding iteration {iteration}")
            # pass previous files in requirement if present (helps coder to patch)
            coding_payload = {"requirement": req}
            if code_files:
                coding_payload["previous_files"] = code_files

            c = self.coding_agent.run(coding_payload)
            print("Coding agent iteration:", c)
            if not c.success:
                raise RuntimeError(f"CodingAgent failed: {c.message}")

            # normalize files
            cdata = c.data or {}
            code_files = _ensure_dict_or_empty(cdata.get("files", {}))

            print("==> Running ReviewAgent")
            review = self.review_agent.run({"files": code_files})
            print("Review result:", review)
            if not review.success:
                raise RuntimeError(f"ReviewAgent failed: {review.message}")

            review_data = (review.data or {}).get("review", {})
            # normalize fields
            if review_data.get("issues") is None:
                review_data["issues"] = []
            if review_data.get("suggested_changes") is None:
                review_data["suggested_changes"] = {}

            if review_data.get("pass"):
                print("Review passed.")
                break
            else:
                print("Review failed. Issues:", review_data.get("issues"))
                # Integrate suggested changes if provided
                suggested = review_data.get("suggested_changes", {})
                if isinstance(suggested, dict):
                    for fname, replacement in suggested.items():
                        code_files[fname] = replacement
                # Provide previous files to requirement for next iteration
                req["previous_files"] = code_files
                print("Sending suggested changes back to coder via prompt...")

        # After code accepted (or exhausted iterations)
        print("==> Generating docs")
        docs = self.doc_agent.run({"files": code_files})
        docs_out = docs.data if getattr(docs, "success", False) else {}

        print("==> Generating tests")
        tests = self.testgen_agent.run({"files": code_files})
        tests_out = tests.data if getattr(tests, "success", False) else {}

        print("==> Generating deployment config")
        deploy = self.deploy_agent.run({"project": {"entry": "streamlit_app.py", "files": list(code_files.keys())}})
        deploy_out = deploy.data if getattr(deploy, "success", False) else {}

        return {
            "requirement": req,
            "files": code_files,
            "review": review_data,
            "docs": docs_out,
            "tests": tests_out,
            "deploy": deploy_out,
        }

# if __name__ == "__main__":
    # pip = PipelineOrchestrator()
    # example_req = "Create a small Python module that provides a function to validate and format Indian phone numbers, plus a Streamlit UI."
    # out = pip.run(example_req)
    # print("Pipeline result keys:", out.keys())
