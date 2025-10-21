#!/usr/bin/env python3
"""
LLM-based re-ranking pipeline.

Reads rag_sample_queries_candidates.csv, queries LLM for relevance scores,
and outputs rag_with_llm_scores.csv with llm_score column added.
"""

import os
import time
import re
import json
import pandas as pd
import dotenv
from smolagents import OpenAIServerModel

# ---------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------
g_dotenv_loaded = False
def getenv(variable: str) -> str:
    global g_dotenv_loaded
    if not g_dotenv_loaded:
        g_dotenv_loaded = True
        dotenv.load_dotenv()
    value = os.getenv(variable)
    return value

api_key = getenv("GEMINI_API_KEY")
if not api_key:
    raise Exception("GEMINI_API_KEY needs to be set in .env.")

# ---------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------
model = OpenAIServerModel(
    model_id="gemini-2.5-flash",
    api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=api_key,
)

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------
IN_PATH = "rag_sample_queries_candidates.csv"
OUT_PATH = "rag_with_llm_scores.csv"
PROMPT = """
You are evaluating how relevant a candidate passage is to a user query.

Your goal: Assign a single INTEGER SCORE from 0-10 indicating how well the passage answers the query.

Use the FULL 0-10 range and avoid ties unless two passages are truly equivalent.

---

### SCORING GUIDELINES

**0–2:** Off-topic or incorrect. The passage does not relate to the question’s subject or gives false information.

**3–4:** Only loosely related or background context. Mentions similar terms but does not answer what the question actually asks.

**5–6:** Somewhat relevant. Addresses part of the question or gives a general definition, but misses key intent, detail, or clarity.

**7–8:** Strongly relevant. Substantially answers the query with accurate, on-topic, and specific information.

**9–10:** Directly and completely answers the question in a clear, precise, and helpful way.

---

### WHAT TO REWARD

- Passages that **directly fulfill the intent** of the query (e.g., define, explain, compare, give an example, describe when/why something is used).  
- Content that **includes the correct conceptual or definitional information** the query seeks.  
- **Clear, specific, and accurate statements** that stay focused on the topic.  
- Multiple passages may all be highly relevant—**each should be scored on its own merit**, not relative to others.

---

### WHAT TO PENALIZE

- **Off-topic or unrelated** technical content from other domains.  
- **Background-only** explanations that never actually answer the question’s intent.  
- **Overly narrow implementation details** (e.g., syntax, code, or mechanisms) when the query is conceptual.  
- **Fluff or vague context** that repeats terms without giving substance.  
- **Misleading, incomplete, or partially wrong statements.**

---

### IMPORTANT CALIBRATION RULES

- Do **not** penalize short but correct definitions or direct statements that fully answer the question.  
- Do **not** over-reward passages that merely share vocabulary without explaining or answering the core idea.  
- If a passage is **concise but correct**, give it a **high score** (8–10).  
- If a passage is **technically adjacent** but misses the asked concept, give it a **low score** (0–4).  
- If several passages all correctly answer the query, it is acceptable for more than one to receive high scores.  

---

Respond ONLY as JSON on one line:
{"score": <integer 0-10>}

Now rate this pair:

Query: "{query}"
Passage: "{passage}"

"""

# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------
NUM_RE = re.compile(r"[-+]?\d+")

def parse_json_score(text: str) -> float:
    """Parse JSON response with 0-10 score and rescale to 0-5"""
    if not text:
        return 2.5
    s = text.strip()
    # Try JSON first
    try:
        obj = json.loads(s)
        v = int(obj.get("score", 5))
    except Exception:
        # Fallback: grab first integer
        m = NUM_RE.search(s)
        v = int(m.group()) if m else 5
    v = max(0, min(10, v))
    # Rescale 0-10 to 0-5 float
    return v / 2.0

def score_pair(query, passage, max_retries=5):
    """Score a query-passage pair with exponential backoff"""
    prompt = PROMPT.format(query=query, passage=passage)
    backoff = 1.0
    
    for attempt in range(max_retries):
        try:
            resp = model.generate(messages=[{
                "role": "user", 
                "content": prompt
            }])
            
            score = parse_json_score(getattr(resp, "content", ""))
            return score
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Attempt {attempt + 1} failed: {e}. Retrying in {backoff}s...")
                time.sleep(backoff)
                backoff = min(backoff * 2, 8.0)
            else:
                print(f"Final attempt failed: {e}. Using neutral score 2.5")
                return 2.5

# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
print("Loading data...")
df = pd.read_csv(IN_PATH)
print(f"Loaded {len(df)} rows")

print("Generating LLM scores...")
# gemini-2.5-flash rate limit: 10 requests per minute
# Calculation: 60 seconds / 10 requests = 6 seconds per request
# Using 6.5 seconds for safety buffer to avoid hitting limits
DELAY_SECONDS = 6.5
total_rows = len(df)
estimated_minutes = (total_rows * DELAY_SECONDS) / 60
print(f"⏱️  Processing {total_rows} rows at 10 RPM (6.5s delay)")
print(f"⏱️  Estimated time: ~{estimated_minutes:.1f} minutes")

scores = []

for index, row in df.iterrows():
    if index % 10 == 0:  # Progress indicator
        print(f"Processing row {index}/{len(df)}")
    
    query = row["query_text"]
    passage = row["candidate_text"]
    score = score_pair(query, passage)
    scores.append(score)
    
    # Rate limiting: Wait between requests to stay under 10 RPM limit
    if index < len(df) - 1:
        time.sleep(DELAY_SECONDS)

# Add scores to dataframe
df["llm_score"] = scores

# Save results
print(f"Saving results to {OUT_PATH}...")
df.to_csv(OUT_PATH, index=False)

print(f"✅ Complete! Generated {OUT_PATH} with {len(df)} rows")
print(f"Score range: {min(scores):.1f} - {max(scores):.1f}")
print(f"Average score: {sum(scores)/len(scores):.2f}")
