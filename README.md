# Multi-Agent Coding Framework Exercise

## Overview
This project implements a multi-agent pipeline that:
- Analyzes requirements
- Generates code
- Reviews code and iterates until accepted
- Generates docs and tests
- Produces a simple deployment script
- Provides a Streamlit UI to run the pipeline

The pipeline is LLM-driven and uses a simple Ollama HTTP client for `llama3.2`. It is modular so you can swap in AutoGen agents later.


## Prerequisites
- Python 3.10+
- Ollama installed & running locally (default API at `http://127.0.0.1:11434`).
- Pull the LLM: `ollama pull llama3.2`

## Setup

1. Create venv and install:
   ```bash
   python3 -m venv venv
   . venv/bin/activate
   pip install -r requirements.txt
   
2. run streamlit_app
   ```bash
   streamlit run streamlit_app.py