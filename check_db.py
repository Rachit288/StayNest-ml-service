import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()
MONGO_URI = os.getenv("MONGO_ATLAS_URL")   # or MONGO_ATLAS_URL — whatever you use

DB_NAME    = "test"
COL_NAME   = "listings"
EMBED_KEY  = "embedding"               # confirm this matches your vector store config

def check():
    print("🔌 Connecting to MongoDB Atlas...")
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=8000)
        client.admin.command('ping')                    # force connection + auth check
        print("✅ Connection & authentication successful")

        db = client[DB_NAME]
        print(f"\nTrying to access database: {DB_NAME!r}")

        cols = db.list_collection_names()
        print(f"   Collections found: {cols}")

        if COL_NAME not in cols:
            print(f"   ❌ Collection '{COL_NAME}' not found!")
            return

        coll = db[COL_NAME]
        count = coll.count_documents({})
        print(f"   📊 Total documents: {count:,}")

        missing = coll.count_documents({EMBED_KEY: {"$exists": False}})
        print(f"   🔍 Documents missing '{EMBED_KEY}': {missing:,}")

        if missing > 0 and count > 0:
            print(f"      → {missing / count * 100:.1f}% without embeddings")

    except Exception as e:
        print(f"❌ Error: {type(e).__name__}: {str(e)}")

if __name__ == "__main__":
    if not MONGO_URI:
        print("❌ No MONGO_URI found in .env")
    else:
        check()