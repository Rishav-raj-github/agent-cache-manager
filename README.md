# 📦 Agent Cache Manager: Caching-First Prompt Orchestrator

[![Gemini](https://img.shields.io/badge/API-Gemini_Context_Caching-red.svg?style=for-the-badge&logo=google&logoColor=white)](https://deepmind.google/technologies/gemini/)
[![Python Version](https://img.shields.io/badge/Python-3.10%2B-darkgreen.svg?style=for-the-badge&logo=python&logoColor=white)](https://python.org)

A Python framework designed to organize agent conversation history, manage token memory overhead, and integrate directly with Gemini’s **CachedContent Context Caching API** to save up to **90%** on token billing during long-context conversations.

---

## 💡 The Problem: Prompt Cache Expiration & Linear Context Bloat

When building conversational agents:
1. **Dynamic Shifts Invalidate Caches**: Adding user-assistant exchanges in a traditional thread changes the prompt prefix on every turn. This prevents LLM caching systems from reusing context, requiring full token re-processing fees on every single message.
2. **Context Window Inflation**: As discussions progress, reference documents, tool schemas, and logs are repeatedly sent to the API, ballooning costs.

This framework optimizes conversation graphs to enforce caching-alignment.

---

## ✨ Features & Architecture

### 1. `AgentContextSplitter`
- Splits prompt payloads into a **Static Prefix** (System Instructions, reference manuals, tool sets) and a **Dynamic Suffix** (the active query). 
- Ensures the static block is sent first and remains completely stable across queries, maximizing prompt caching efficiency.

### 2. `EpisodicSummaryCompactor`
- Constrains the dynamic context growth. 
- When the history grows past user-defined thresholds (e.g., 6 turns), it intercepts the conversation, summarizes older turns, and replaces them with a single consolidated summary block in the prefix.

### 3. `GeminiContextCacheManager`
- Direct interface with `google-generativeai` SDK's `CachedContent` API. 
- Creates, tracks, and manages long-lived server-side context caches for large documents (PDFs, source code files) with configurable Time-To-Live (TTL) cycles.

---

## 📂 Project Directory Structure
```
agent-cache-manager/
├── README.md               # Technical system manual (this file)
├── requirements.txt        # Core package dependencies
├── cache_manager.py        # Framework classes (Splitter, Compactor, Caching)
└── demo.py                 # Live scenarios simulation script
```

---

## ⚙️ Quick Start Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Add API Key
Add your `.env` configuration file:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Run the Demonstration
Execute the demo script to verify all splitter, compactor, and caching manager modules:
```bash
python demo.py
```
This simulation will demonstrate how chat logs are dynamically compacted and how files are registered with the Gemini CachedContent API.
