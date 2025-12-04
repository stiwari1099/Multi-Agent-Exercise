# streamlit_app.py
import streamlit as st
from orchestrator import PipelineOrchestrator
from ollama_client import OllamaClient
import io
import zipfile
import traceback
import time
import json
from typing import Any

st.set_page_config(page_title="Multi-Agent Pipeline", layout="wide")
st.title("Multi-Agent Coding Framework Exercise")

st.markdown("Type your requirement below and press **Run Pipeline**.")

# Simple single input area (user writes the requirement)
if "requirement" not in st.session_state:
    st.session_state.requirement = ""

req_text = st.text_area("Requirement", height=300, value=st.session_state.requirement)
st.session_state.requirement = req_text

max_iters = st.slider("Max iterations (review->fix cycles)", 1, 5, 3)

run_disabled = (not req_text or req_text.strip() == "")

def normalise_to_text(content: Any) -> str:
    """
    Convert content (which may be str, bytes, dict, list, etc.) into a string
    suitable for display and zipping.
    """
    # bytes -> decode
    if isinstance(content, (bytes, bytearray, memoryview)):
        try:
            return content.decode("utf-8")
        except Exception:
            return content.decode("latin-1", errors="ignore")
    # dict / list -> pretty JSON
    if isinstance(content, (dict, list)):
        try:
            return json.dumps(content, indent=2, ensure_ascii=False)
        except Exception:
            return str(content)
    # everything else -> str
    return str(content)

if st.button("Run Pipeline", disabled=run_disabled):
    client = OllamaClient()
    orchestrator = PipelineOrchestrator(llm_client=client)

    log_placeholder = st.empty()
    log_box = log_placeholder.container()

    def log(msg):
        now = time.strftime("%H:%M:%S")
        log_box.write(f"[{now}] {msg}")

    result = None
    try:
        log("Starting pipeline...")
        log("Requirement preview: " + (req_text if len(req_text) < 200 else req_text[:200] + "..."))
        result = orchestrator.run(req_text, max_iterations=max_iters)
        log("Pipeline finished.")
        st.success("Pipeline completed.")
        st.session_state.last_result = result
    except Exception as e:
        log("Pipeline failed.")
        log(traceback.format_exc())
        st.error(f"Pipeline failed: {e}")

st.markdown("---")

# Show results if any
if "last_result" in st.session_state and st.session_state.last_result:
    res = st.session_state.last_result

    st.header("Generated files")
    files = res.get("files") or {}
    if files:
        for fname, content in files.items():
            st.subheader(fname)
            st.code(normalise_to_text(content), language="python")
    else:
        st.info("No files were generated.")

    docs = res.get("docs", {}) or {}
    docs_map = docs.get("docs") if isinstance(docs, dict) and "docs" in docs else docs
    if docs_map and isinstance(docs_map, dict):
        st.header("Docs / README")
        for fname, content in docs_map.items():
            st.subheader(fname)
            st.code(normalise_to_text(content))

    tests = res.get("tests", {}) or {}
    tests_map = tests.get("tests") if isinstance(tests, dict) and "tests" in tests else tests
    if tests_map and isinstance(tests_map, dict):
        st.header("Generated tests")
        for fname, content in tests_map.items():
            st.subheader(fname)
            st.code(normalise_to_text(content))

    st.header("Review Summary")
    # Show review as JSON if it's a dict, else show text
    review = res.get("review")
    if isinstance(review, dict):
        st.json(review)
    else:
        st.text(normalise_to_text(review))

    # ZIP download - convert dicts/bytes to text before writing
    if files or (isinstance(docs_map, dict) and docs_map) or (isinstance(tests_map, dict) and tests_map):
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            # add files
            for fname, content in files.items():
                zf.writestr(fname, normalise_to_text(content))
            # add docs
            if isinstance(docs_map, dict):
                for fname, content in docs_map.items():
                    zf.writestr(fname, normalise_to_text(content))
            # add tests
            if isinstance(tests_map, dict):
                for fname, content in tests_map.items():
                    zf.writestr(fname, normalise_to_text(content))
        zip_buffer.seek(0)
        st.download_button("Download generated project as ZIP", data=zip_buffer, file_name="generated_project.zip", mime="application/zip")
else:
    st.info("No pipeline run yet. Type a requirement and press Run Pipeline.")
