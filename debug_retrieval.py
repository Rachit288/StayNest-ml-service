import os
import pymongo
from dotenv import load_dotenv
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()

MONGO_URI = os.getenv("MONGO_ATLAS_URL")
DB_NAME = "test"
COLLECTION_NAME = "listings"
INDEX_NAME = "vector_index"

def debug_midtown():
    print("🔍 DIAGNOSTIC MODE: Checking 'Midtown' Listings...")
    
    # 1. Connect to DB
    client = pymongo.MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]
    
    # 2. Check if MongoDB actually has them (Standard Text Search)
    # We look for 'Midtown' in location, title, or description
    filter_query = {
        "$or": [
            {"location": {"$regex": "Midtown", "$options": "i"}},
            {"title": {"$regex": "Midtown", "$options": "i"}},
            {"description": {"$regex": "Midtown", "$options": "i"}}
        ]
    }
    count = collection.count_documents(filter_query)
    print(f"✅ MongoDB Standard Find: Found {count} documents containing 'Midtown'.")
    
    if count == 0:
        print("❌ CRITICAL: The data is literally missing from MongoDB text fields.")
        return

    # 3. Check the 'text_for_ai' field (The field the Bot searches)
    sample = collection.find_one(filter_query)
    print(f"\nExample Listing Found: {sample.get('title', 'Unknown')}")
    print(f"ID: {sample['_id']}")
    
    text_for_ai = sample.get('text_for_ai', "MISSING")
    print(f"Content of 'text_for_ai':\n---\n{text_for_ai}\n---")
    
    if "Midtown" not in text_for_ai:
        print("❌ ISSUE FOUND: The word 'Midtown' is NOT in the 'text_for_ai' field.")
        print("   The bot searches this field. If the word isn't here, the bot is blind to it.")
        print("   FIX: Update your ingestion/embedding script to include 'location' in 'text_for_ai'.")
        return

    # 4. Check Vector Search (The Bot's Brain)
    print("\n🧠 Checking Vector Search...")
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    query_vec = embed_model.get_text_embedding("Midtown")
    
    pipeline = [
        {
            "$vectorSearch": {
                "index": INDEX_NAME,
                "path": "embedding",
                "queryVector": query_vec,
                "numCandidates": 50,
                "limit": 5
            }
        },
        {
            "$project": {
                "title": 1,
                "score": {"$meta": "vectorSearchScore"}
            }
        }
    ]
    
    results = list(collection.aggregate(pipeline))
    print(f"✅ Vector Search returned {len(results)} results.")
    
    for r in results:
        print(f" - {r.get('title')} (Score: {r.get('score'):.4f})")

    if len(results) == 0:
        print("\n❌ ISSUE FOUND: Vector Search returned 0 results.")
        print("   Possible Causes:")
        print("   1. Atlas Index is still building.")
        print("   2. The 'embedding' field is missing or null on these documents.")
        print("   3. Your Index Definition in Atlas does not match 'vector_index'.")

if __name__ == "__main__":
    debug_midtown()