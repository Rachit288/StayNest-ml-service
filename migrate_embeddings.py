import os
import time
import math
from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne
from google import genai
from google.genai import types
from tqdm import tqdm

# 1. Setup
load_dotenv()
MONGO_URI = os.getenv("MONGO_ATLAS_URL") # Matches your env var name
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") # Ensure this is in your .env

DB_NAME = "test"
COLLECTION_NAME = "listings"
BATCH_SIZE = 100  # Google allows up to 100 texts per API call

if not GOOGLE_API_KEY:
    raise ValueError("❌ Missing GOOGLE_API_KEY in .env file")

def migrate():
    # 2. Connect to DB
    print("🔌 Connecting to MongoDB...")
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]
    
    # 3. Connect to Google AI
    print("🤖 Connecting to Google GenAI...")
    ai_client = genai.Client(api_key=GOOGLE_API_KEY)

    # 4. Fetch documents that need new embeddings
    # We look for docs that DON'T have the new 'embedding_google' field yet
    filter_query = {"embedding_google": {"$exists": False}}
    total_docs = collection.count_documents(filter_query)
    
    if total_docs == 0:
        print("✅ All documents already have Google embeddings!")
        return

    print(f"📊 Found {total_docs} documents to migrate.")
    
    # Cursor to fetch ID and Text only
    cursor = collection.find(filter_query, {"_id": 1, "text_for_ai": 1})
    
    # We fetch all at once into memory (36k ids is small RAM usage) for easier batching
    # If you had 1M+ docs, we would iterate the cursor directly.
    all_docs = list(cursor)
    num_batches = math.ceil(len(all_docs) / BATCH_SIZE)

    # 5. Iterate in Batches
    print(f"🚀 Starting migration in {num_batches} batches...")
    
    for i in tqdm(range(0, len(all_docs), BATCH_SIZE), total=num_batches, desc="Processing"):
        batch_docs = all_docs[i : i + BATCH_SIZE]
        
        # Prepare text for API
        # Handle cases where 'text_for_ai' might be missing or empty
        batch_texts = [doc.get("text_for_ai", "") or " " for doc in batch_docs]

        try:
            # --- API CALL ---
            response = ai_client.models.embed_content(
                model="models/text-embedding-004",
                contents=batch_texts,
                config=types.EmbedContentConfig(output_dimensionality=768)
            )
            
            # --- PREPARE DB UPDATES ---
            operations = []
            # zip() pairs the original doc with the returned embedding
            for doc, embedding_entry in zip(batch_docs, response.embeddings):
                operations.append(
                    UpdateOne(
                        {"_id": doc["_id"]},
                        {"$set": {"embedding_google": embedding_entry.values}} # Saving to NEW field
                    )
                )
            
            # --- BULK WRITE ---
            if operations:
                collection.bulk_write(operations)
            
            # Sleep briefly to avoid hitting rate limits (though they are high)
            time.sleep(0.5) 

        except Exception as e:
            print(f"\n❌ Error in batch starting at index {i}: {e}")
            # We continue to the next batch instead of crashing
            continue

    print("\n🎉 Migration Complete!")
    client.close()

if __name__ == "__main__":
    migrate()