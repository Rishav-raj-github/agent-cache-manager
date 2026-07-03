from cache_manager import AgentContextSplitter, EpisodicSummaryCompactor, GeminiContextCacheManager
import time

def run_demo():
    print("======================================================================")
    print("🧬 Agentic Prompt Caching and Context Optimization Demonstration")
    print("======================================================================\n")

    # 1. Test Static-Dynamic Context Splitter
    print("--- 1. Testing AgentContextSplitter ---")
    system_instruction = "You are a professional security compliance reviewer."
    manual_doc = "Standard operating security rules section 5: All API keys must be encrypted at rest."
    tools_list = ["read_file", "search_directory", "write_to_db"]
    
    splitter = AgentContextSplitter(system_instruction, static_docs=[manual_doc], tools=tools_list)
    
    print("[Splitter] Assembling prompt for first user question:")
    prompt_1 = splitter.assemble_prompt("Where do I store database passwords?")
    print(prompt_1)
    
    # Simulate a conversation
    splitter.add_turn("user", "Where do I store database passwords?")
    splitter.add_turn("assistant", "Database passwords must be stored in encrypted vaults and not committed to code files.")
    
    print("[Splitter] Assembled prompt for second turn (prefix remains identical for caching):")
    prompt_2 = splitter.assemble_prompt("What about AWS secret keys?")
    print(prompt_2)
    
    print("\n----------------------------------------------------------------------")
    # 2. Test Episodic Summary Compactor
    print("--- 2. Testing EpisodicSummaryCompactor ---")
    compactor = EpisodicSummaryCompactor(max_turns=4)
    
    history = [
        {"role": "user", "content": "Hello. I need help with server setup."},
        {"role": "assistant", "content": "I can help with that. Which OS are you running?"},
        {"role": "user", "content": "I am running Ubuntu 22.04 LTS."},
        {"role": "assistant", "content": "Got it. What database do you plan to use?"},
        {"role": "user", "content": "PostgreSQL 15."},
        {"role": "assistant", "content": "Great, PostgreSQL is standard. Let's start configuration."},
    ]
    
    print(f"Original history size: {len(history)} turns.")
    compacted_history, summary = compactor.compact(history)
    print(f"Compacted history size: {len(compacted_history)} turns.")
    print(f"Generated Memory Summary: {summary}")
    print("\nCompacted Chat Log:")
    for turn in compacted_history:
        print(f"[{turn['role'].upper()}]: {turn['content']}")
        
    print("\n----------------------------------------------------------------------")
    # 3. Test Gemini Context Caching Client
    print("--- 3. Testing GeminiContextCacheManager ---")
    # Let's create a temporary dummy manual file
    dummy_manual = "temp_compliance_manual.txt"
    with open(dummy_manual, "w") as f:
        f.write("Compliance regulations 2026. Codebase auditing is mandatory every quarter.\n" * 100)
        
    cache_mgr = GeminiContextCacheManager()
    cache_id = cache_mgr.create_file_cache(dummy_manual, "quarterly-compliance-manual", ttl_minutes=10)
    
    status = cache_mgr.get_cache_status(dummy_manual)
    print(f"Successfully cached {dummy_manual} with Google Gemini API!")
    print(f"Cache ID: {status.get('cache_id')}")
    print(f"Expires In: {int(status.get('expires_at') - time.time())} seconds")
    
    # Cleanup
    import os
    if os.path.exists(dummy_manual):
        os.remove(dummy_manual)

if __name__ == "__main__":
    run_demo()
