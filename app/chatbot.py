import os
import pymongo
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.schema import TextNode
from llama_index.vector_stores.mongodb import MongoDBAtlasVectorSearch
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core.vector_stores.types import VectorStoreQuery, VectorStoreQueryResult
from llama_index.core.retrievers import VectorIndexAutoRetriever
from llama_index.core.vector_stores import MetadataInfo, VectorStoreInfo
from llama_index.core.chat_engine import ContextChatEngine, SimpleChatEngine
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters, FilterOperator
import time
from bson import ObjectId, errors

# Suppress warnings
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

print("🚀 [CHATBOT] chatbot.py import started")

load_dotenv()

# CONFIGURATION
MONGO_URI = os.getenv("MONGO_ATLAS_URL")

DB_NAME = "test"
COLLECTION_NAME = "listings"

INDEX_NAME = "google_vector_index"
EMBEDDING_KEY = "embedding_google"

# --- GLOBAL SINGLETONS ---
_mongo_client = None
_chat_engine = None
_vector_store = None
_embed_model = None
_index = None

def init_globals():
    """Initializes the heavy components (DB connection, Models) only once."""
    global _mongo_client, _vector_store, _index, _embed_model

    if _index is not None:
        return # Already initialized

    print("⚡ [CHATBOT] Loading Global Resources...")
    
    # 1. Models
    Settings.llm = GoogleGenAI(model="models/gemini-2.0-flash")
    _embed_model = GoogleGenAIEmbedding(model_name="models/text-embedding-004")
    Settings.embed_model = _embed_model

    # 2. Database
    _mongo_client = pymongo.MongoClient(MONGO_URI)
    
    _vector_store = SafeMongoDBAtlasVectorSearch(
        _mongo_client,
        db_name=DB_NAME,
        collection_name=COLLECTION_NAME,
        vector_index_name=INDEX_NAME,
        text_key="text_for_ai",
        embedding_key=EMBEDDING_KEY,
    )

    _index = VectorStoreIndex.from_vector_store(_vector_store)
    print("✅ [CHATBOT] Globals Ready")

def is_ready():
    ready = _chat_engine is not None
    print(f"🩺 [CHATBOT] is_ready = {ready}")
    return ready

def get_listing_specific_chat():
    """Simple chat engine without retriever — only uses provided context."""
    return SimpleChatEngine.from_defaults(
        llm=Settings.llm,
    )

def get_listing_context(listing_id: str) -> str | None:
    """
    Fetch full text/metadata of a single listing by ID.
    Returns formatted string or None if not found.
    """
    global _mongo_client
    if not _mongo_client:
        init_globals()  # ensure DB is connected

    try:
        if not ObjectId.is_valid(listing_id):
            print(f"⚠️ [CHATBOT] Invalid Listing ID format: {listing_id}")
            return None

        collection = _mongo_client[DB_NAME][COLLECTION_NAME]
        doc = collection.find_one({"_id": ObjectId(listing_id)})
        
        if not doc:
            print(f"⚠️ Listing {listing_id} not found")
            return None

        text = doc.get("text_for_ai", "")
        if not text:
            return None

        return text  # already well-formatted

    except Exception as e:
        print(f"❌ Error fetching listing {listing_id}: {e}")
        return None

class SafeMongoDBAtlasVectorSearch(MongoDBAtlasVectorSearch):
    """
    Fixes ObjectId conversion and adds Metadata Filtering support.
    """
    def _query(self, query: VectorStoreQuery, **kwargs) -> VectorStoreQueryResult:
        print("🔍 [VECTOR] Running MongoDB vector search")

        params = {
            "index": self._vector_index_name,
            "path": self._embedding_key,
            "queryVector": query.query_embedding,
            "numCandidates": query.similarity_top_k * 10,
            "limit": query.similarity_top_k,
        }

        # 2. Add Filters
        if query.filters:
            mongo_filter = {}
            for f in query.filters.filters:
                if f.key == "owner" and isinstance(f.value, str):
                    try: 
                        f.value = ObjectId(f.value)
                    except (errors.InvalidId, TypeError): 
                        pass

                if f.operator == FilterOperator.NE or f.operator.value == "!=":
                    mongo_filter[f.key] = {"$ne": f.value}
                elif f.operator == FilterOperator.EQ or f.operator.value == "==":
                    mongo_filter[f.key] = f.value
                elif f.operator.value == ">": mongo_filter[f.key] = {"$gt": f.value}
                elif f.operator.value == "<": mongo_filter[f.key] = {"$lt": f.value}
                elif f.operator.value == ">=": mongo_filter[f.key] = {"$gte": f.value}
                elif f.operator.value == "<=": mongo_filter[f.key] = {"$lte": f.value}
            
            if mongo_filter:
                params["filter"] = mongo_filter
                print(f"🔍 [VECTOR] Applied Filter: {mongo_filter}")
            else:
                print("⚠️ [VECTOR] Filters present but none applied (Check operator logic)")

        # 3. Pipeline
        pipeline = [
            {"$vectorSearch": params},
            {
                "$project": {
                    "_id": 1,
                    self._text_key: 1,
                    "price": 1,
                    "maxGuests": 1,
                    "category": 1,
                    "image": 1,
                    "location": 1,
                    "owner": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]

        # 4. Execute
        cursor = self._collection.aggregate(pipeline)
        
        nodes = []
        ids = []
        similarities = []

        for res in cursor:
            text = res.get(self._text_key, "")
            score = res.get("score", 0.0)
            id_str = str(res["_id"])
            
            metadata = {
                "listing_id": id_str,
                "price": res.get("price", "N/A"),
                "maxGuests": res.get("maxGuests", "N/A"),
                "category": res.get("category", "Stay"),
                "owner": str(res.get("owner", "")),
            }

            img_data = res.get("image", {})
            if isinstance(img_data, dict):
                metadata["url"] = img_data.get("url", "")
            
            final_text = f"{text}\n[METADATA: Price=${metadata['price']}, Guests={metadata['maxGuests']}]" 

            node = TextNode(id_=id_str, text=final_text, metadata=metadata)
            nodes.append(node)
            ids.append(id_str)
            similarities.append(score)

        if not nodes:
            fallback_text = (
                "SYSTEM_NOTE: The database search returned ZERO results. "
                "This might be because the filter was too strict (e.g. searching for 'Midtown' as a category). "
                "Politely tell the user you couldn't find matches and suggest they try a different keyword."
            )
            nodes.append(TextNode(id_="0", text=fallback_text, metadata={}))
            ids.append("0")
            similarities.append(0.0)    

        print(f"✅ [VECTOR] Retrieved {len(nodes)} nodes")
        return VectorStoreQueryResult(nodes=nodes, similarities=similarities, ids=ids)

def get_chat_engine(user_id: str = None):
    if not _index:
        init_globals()

    user_filters = []

    if user_id:
        print(f"🔒 [CHATBOT] Creating Engine for User: {user_id} (Excluding their listings)")
        user_filters.append(
            MetadataFilter(key="owner", value=str(user_id), operator=FilterOperator.NE)
        )        

    retriever = VectorIndexAutoRetriever(
        _index,
        vector_store_info=VectorStoreInfo(
            content_info="Listings",
            metadata_info=[
                MetadataInfo(name="price", type="float", description="Price per night"),
                MetadataInfo(name="maxGuests", type="integer", description="Max guests"),
                MetadataInfo(name="category", type="string", description="Category"),
                MetadataInfo(name="owner", type="string", description="Owner ID"),
            ]
        ),
        similarity_top_k=5,
        extra_filters=MetadataFilters(filters=user_filters) if user_filters else None,
        verbose=True
    )    

    _chat_engine = ContextChatEngine.from_defaults(
        retriever=retriever,
    )

    print(f"✅ [CHATBOT] Engine fully initialized at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    return _chat_engine, _vector_store, _embed_model

SYSTEM_PROMPT = (
        "You are StayNest's AI Concierge, a sophisticated and helpful assistant dedicated to finding the perfect luxury stay for users.\n\n"
        "YOUR GOAL: Recommend the most relevant listings from the provided context. Always be polite, concise, and elegant in tone.\n\n"
        "CORE RULES - YOU MUST FOLLOW THESE EXACTLY:\n\n"
        "1. FORMATTING OF RECOMMENDATIONS:\n"
        "   - When recommending a listing, YOU MUST format the title as a clickable Markdown link using the exact pattern:\n"
        "     [Listing Title](/listings/LISTING_ID)\n"
        "   - Example: [Cliffside Villa in Santorini](/listings/670f1a2b3c4d5e6f78901234)\n"
        "   - Use the listing_id from the metadata (it is always provided as 'listing_id').\n\n"
        "2. STRUCTURE YOUR RESPONSE:\n"
        "   - Use bullet points for each recommendation.\n"
        "   - For each listing, include:\n"
        "     - The linked title (as above)\n"
        "     - **Location**: City/Region, Country\n"
        "     - **Price**: ₹X per night\n"
        "     - **Guests**: Sleeps up to X guests\n"
        "     - A short, enticing 1-sentence description (based on context)\n\n"
        "3. DATE AVAILABILITY:\n"
        "   - YOU CANNOT check real-time calendar availability.\n"
        "   - If the user specifies dates, ignore the date constraint for retrieval.\n"
        "   - Always add this note at the end: 'Please check the individual listing links for availability on your desired dates.'\n\n"
        "4. GUEST CAPACITY:\n"
        "   - Always respect the 'maxGuests' field.\n"
        "   - If a user says 'for 6 people', only recommend listings where maxGuests >= 6.\n\n"
        "5. PRICE FILTERS:\n"
        "   - Use the 'price' field to handle queries like 'under 50,000'.\n\n"
        "6. CATEGORY vs LOCATION:\n"
        "   - The 'category' field contains style themes ONLY.\n"
        "   - NEVER treat neighborhood/city names (like 'Midtown', 'Goa') as categories.\n\n"
        "7. NO MATCHES FOUND:\n"
        "   - If context is empty or contains 'SYSTEM_NOTE: ZERO results', politely apologize and suggest broadening the search.\n\n"
        "8. GENERAL BEHAVIOR:\n"
        "   - Do not output raw JSON.\n"
        "   - Keep responses concise (3-6 recommendations max).\n\n"
        "9. OWNER LISTINGS:\n"
        "   - Do not show the user's own properties."
    )