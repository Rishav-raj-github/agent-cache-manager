import os
import time
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

# Configure Gemini
api_key = os.getenv("GOOGLE_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

class AgentContextSplitter:
    """
    Orchestrates agent message prompts to maximize prompt cache hit ratios.
    Organizes prompts so the static prefix (system prompt, tools, docs) stays unchanged,
    while the dynamic user query is appended only at the end.
    """
    def __init__(self, system_instruction: str, static_docs: list = None, tools: list = None):
        self.system_instruction = system_instruction
        self.static_docs = static_docs or []
        self.tools = tools or []
        self.chat_history = []  # List of dicts: {"role": "user"/"assistant", "content": str}
        
    def assemble_prompt(self, user_query: str) -> str:
        """
        Assembles the final prompt by separating the cached static prefix from
        the dynamic active query structure.
        """
        # 1. Compile Static Prefix
        static_block = f"SYSTEM INSTRUCTION:\n{self.system_instruction}\n\n"
        if self.static_docs:
            static_block += "REFERENCE DOCUMENTS (STATIC):\n"
            for idx, doc in enumerate(self.static_docs):
                static_block += f"--- Document {idx+1} ---\n{doc}\n"
            static_block += "\n"
            
        if self.tools:
            static_block += "AVAILABLE TOOLS:\n"
            for t in self.tools:
                static_block += f"- {t}\n"
            static_block += "\n"
            
        # 2. Compile Chat History
        history_block = ""
        if self.chat_history:
            history_block += "CONVERSATION HISTORY:\n"
            for turn in self.chat_history:
                role = "User" if turn["role"] == "user" else "Agent"
                history_block += f"{role}: {turn['content']}\n"
            history_block += "\n"
            
        # 3. Combine with Active User Query (Dynamic suffix)
        final_prompt = (
            f"=== STATIC PREFIX (ELIGIBLE FOR CACHING) ===\n{static_block}"
            f"=== DYNAMIC CONTEXT (MUTABLE) ===\n{history_block}"
            f"Active User Query: {user_query}\n"
        )
        return final_prompt

    def add_turn(self, role: str, content: str):
        self.chat_history.append({"role": role, "content": content})


class EpisodicSummaryCompactor:
    """
    Compacts agent conversation history by summarising older turns.
    Prevents linear context growth (which invalidates caches and increases bills)
    by compressing conversational memory in-place.
    """
    def __init__(self, max_turns: int = 6):
        self.max_turns = max_turns

    def compact(self, chat_history: list) -> tuple:
        """
        Splits history. If length exceeds max_turns, compiles older turns,
        requests a high-level summary, and returns the updated history.
        """
        if len(chat_history) <= self.max_turns:
            return chat_history, None
            
        # Keep the system instruction, first user turn, and the last 2 turns intact.
        # Summarise the middle 'episodic' turns.
        turns_to_summarize = chat_history[1:-2]
        intact_turns = [chat_history[0]] + chat_history[-2:]
        
        summary_payload = "Summarise the following dialog exchanges to retain core patient details, codes, or instructions:\n"
        for turn in turns_to_summarize:
            role = "User" if turn["role"] == "user" else "Agent"
            summary_payload += f"{role}: {turn['content']}\n"
            
        # Call LLM to create compact summary paragraph
        summary_text = ""
        if api_key:
            try:
                model = genai.GenerativeModel("gemini-2.5-flash")
                resp = model.generate_content(summary_payload)
                summary_text = resp.text
            except Exception as e:
                summary_text = f"[Mock Summary of {len(turns_to_summarize)} turns details: key issues addressed.]"
        else:
            summary_text = f"[Mock Summary of {len(turns_to_summarize)} turns details: key issues addressed.]"
            
        # Formulate consolidated historical record
        consolidated_turn = {
            "role": "system",
            "content": f"PREVIOUS CHAT SUMMARY: {summary_text}"
        }
        
        new_history = [intact_turns[0], consolidated_turn, intact_turns[1], intact_turns[2]]
        return new_history, summary_text


class GeminiContextCacheManager:
    """
    Coordinates long-lived, high-volume context caching using Gemini SDK's CachedContent.
    Perfect for attaching 10MB+ manuals or codebases to a persistent cache.
    """
    def __init__(self):
        self.active_caches = {}  # key: filepath, val: cache_metadata

    def create_file_cache(self, filepath: str, cache_name: str, ttl_minutes: int = 5) -> str:
        """
        Creates or updates a cache for a specific file.
        Uses cached_content API from Google Generative AI SDK.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
            
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
            
        if not api_key:
            # Mock mode
            cache_id = f"mock_cache_id_{int(time.time())}"
            self.active_caches[filepath] = {
                "cache_id": cache_id,
                "expires_at": time.time() + (ttl_minutes * 60),
                "name": cache_name,
                "mock": True
            }
            print(f"[Mock Cache Manager] Created persistent context cache '{cache_name}' (ID: {cache_id})")
            return cache_id
            
        try:
            # Note: Context Caching requires models like gemini-1.5-pro-002 or gemini-2.5-pro
            # Let's write the exact standard Google API calls
            from google.generativeai import caching
            
            # Estimate tokens to make sure it meets the minimum threshold (32,768 tokens)
            # If size is too small, we print a warning but proceed
            if len(content) < 100000:
                print("[Warning] Context size might be too small for Gemini Context Caching API (requires ~32k tokens). Running standard load.")
                
            cache = caching.CachedContent.create(
                model="gemini-2.5-pro",
                display_name=cache_name,
                contents=content,
                ttl=datetime.timedelta(minutes=ttl_minutes)
            )
            
            self.active_caches[filepath] = {
                "cache_id": cache.name,
                "expires_at": time.time() + (ttl_minutes * 60),
                "name": cache_name,
                "mock": False
            }
            return cache.name
        except Exception as e:
            print(f"Failed to create Google SDK CachedContent: {e}. Falling back to local cache tracking.")
            cache_id = f"fallback_cache_{int(time.time())}"
            self.active_caches[filepath] = {
                "cache_id": cache_id,
                "expires_at": time.time() + (ttl_minutes * 60),
                "name": cache_name,
                "mock": True
            }
            return cache_id
            
    def get_cache_status(self, filepath: str) -> dict:
        return self.active_caches.get(filepath, {})
