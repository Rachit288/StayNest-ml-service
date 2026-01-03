import os
import pymongo
from dotenv import load_dotenv

load_dotenv()

client = pymongo.MongoClient(os.getenv("MONGO_ATLAS_URL"))
collection = client["test"]["listings"]

# Fetch one document
doc = collection.find_one({}, {"price": 1, "maxGuests": 1, "category": 1})

print("\n🔍 DATA TYPE CHECK:")
print(f"-------------------")
if doc:
    print(f"Sample ID: {doc['_id']}")
    print(f"Price Value: {doc.get('price')} | Type: {type(doc.get('price'))}")
    print(f"Guests Value: {doc.get('maxGuests')} | Type: {type(doc.get('maxGuests'))}")
    print(f"Category Value: {doc.get('category')} | Type: {type(doc.get('category'))}")
else:
    print("❌ No documents found in collection 'test.listings'")