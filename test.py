import asyncio
import json
import os
from google import genai
from google.genai import types

# 1. Setup Configuration
API_KEY = "YOUR_API_KEY"  # Ensure this is set
MODEL_NAME = "gemini-1.5-flash" # Recommended for high volume generation
OUTPUT_FILE = "math_questions.jsonl"
TOTAL_BATCHES = 1000 # 1000 batches * 10 questions = 10,000 total
CONCURRENT_LIMIT = 5 # Adjust based on your API Tier (Rate Limits)

client = genai.Client(api_key=API_KEY)

# 2. Define your varying parameters
# In a real scenario, you might load these from a CSV or generate them programmatically.
# Here is a generator to simulate 1000 variations.
def generate_parameters():
    topics = ["Exponents", "Equations", "Polynomials"]
    difficulties = ["Easy", "Medium", "Hard", "Challenge"]
    
    params_list = []
    for i in range(TOTAL_BATCHES):
        # This logic rotates through topics and difficulties
        topic = topics[i % len(topics)]
        diff = difficulties[i % len(difficulties)]
        
        params_list.append({
            "batch_id": i + 1,
            "topic": topic,
            "difficulty": diff,
            "sub_focus": "Negative Exponents" if topic == "Exponents" else "Standard Form"
        })
    return params_list

# 3. The Async Function to call Gemini
async def generate_batch(sem, param_set):
    async with sem: # This limits how many run at the exact same time
        try:
            # Dynamic Prompt Construction
            prompt_text = f"""
            You are a Maths tutor for Grade 8, Refer Text book Core Connections Algebra 1.
            Target: CCA Chapter-3.
            
            Please generate 10 {param_set['difficulty']} questions specifically regarding {param_set['topic']}.
            Focus Area: {param_set['sub_focus']}.
            
            Constraints:
            1. Simplify expressions with exponents.
            2. Handle positive, negative, and zero exponents.
            
            Return the output strictly as JSON in this format:
            [{{"question_id": 1, "question": "...", "answer": "..."}}, ...]
            """

            # NOTE: Using the async version of the generate_content call if supported, 
            # otherwise we offload the sync call to a thread.
            # The google-genai SDK is new, usually wrapping sync calls looks like this:
            response = await asyncio.to_thread(
                client.models.generate_content,
                model=MODEL_NAME,
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json" # Forces JSON output
                )
            )
            
            # Parse the response text to ensure it's valid JSON
            data = json.loads(response.text)
            
            # Tag the data with input parameters for tracking
            result = {
                "batch_id": param_set['batch_id'],
                "parameters": param_set,
                "questions": data
            }
            
            print(f"✅ Batch {param_set['batch_id']} completed.")
            return result

        except Exception as e:
            print(f"❌ Batch {param_set['batch_id']} failed: {e}")
            return None

# 4. The Main Runner
async def main():
    parameters = generate_parameters()
    
    # Semaphore limits concurrent tasks to avoid hitting Rate Limits
    sem = asyncio.Semaphore(CONCURRENT_LIMIT)
    
    tasks = []
    for param in parameters:
        task = asyncio.create_task(generate_batch(sem, param))
        tasks.append(task)
    
    # Open file to append results as they come in
    with open(OUTPUT_FILE, "a") as f:
        # as_completed yields tasks as they finish, regardless of order
        for future in asyncio.as_completed(tasks):
            result = await future
            if result:
                # Write to JSON Lines (JSONL) format
                f.write(json.dumps(result) + "\n")

if __name__ == "__main__":
    asyncio.run(main())