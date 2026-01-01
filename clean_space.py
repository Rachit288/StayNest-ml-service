import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
MONGO_URI = os.getenv("MONGO_ATLAS_URL")
DB_NAME = "test"
COLLECTION_NAME = "listings"

def clean():
    print("🔌 Connecting to MongoDB...")
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    print("🧹 Cleaning up old embeddings to free space...")
    
    # Find documents that have BOTH fields (The ones causing the space issue)
    # We remove 'embedding' (old) from them.
    result = collection.update_many(
        {"embedding_google": {"$exists": True}}, 
        {"$unset": {"embedding": ""}}  # <--- Deletes the old field
    )
    
    print(f"✅ Freed space! Removed old 'embedding' from {result.modified_count} documents.")

if __name__ == "__main__":
    clean()