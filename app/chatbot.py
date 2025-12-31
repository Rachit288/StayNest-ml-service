# import os
# import pymongo
# from dotenv import load_dotenv
# from llama_index.core import VectorStoreIndex, Settings
# from llama_index.core.schema import TextNode
# from llama_index.vector_stores.mongodb import MongoDBAtlasVectorSearch
# from llama_index.llms.google_genai import GoogleGenAI
# from llama_index.embeddings.huggingface import HuggingFaceInferenceAPIEmbedding
# from llama_index.core.vector_stores.types import VectorStoreQuery, VectorStoreQueryResult
# from llama_index.core.retrievers import VectorIndexAutoRetriever
# from llama_index.core.vector_stores import MetadataInfo, VectorStoreInfo
# from llama_index.core.chat_engine import ContextChatEngine
# import time

# # Suppress warnings
# import warnings
# warnings.filterwarnings("ignore", category=FutureWarning)

# print("🚀 [CHATBOT] chatbot.py import started")

# load_dotenv()

# # CONFIGURATION
# MONGO_URI = os.getenv("MONGO_ATLAS_URL")
# HF_TOKEN = os.getenv("HUGGING_FACE_TOKEN")

# DB_NAME = "test"
# COLLECTION_NAME = "listings"
# INDEX_NAME = "vector_index"

# # --- GLOBAL SINGLETONS ---
# _chat_engine = None
# _vector_store = None
# _embed_model = None

# def is_ready():
#     ready = _chat_engine is not None
#     print(f"🩺 [CHATBOT] is_ready = {ready}")
#     return ready

# class SafeMongoDBAtlasVectorSearch(MongoDBAtlasVectorSearch):
#     """
#     Fixes ObjectId conversion and adds Metadata Filtering support.
#     """
#     def _query(self, query: VectorStoreQuery, **kwargs) -> VectorStoreQueryResult:
#         print("🔍 [VECTOR] Running MongoDB vector search")

#         params = {
#             "index": self._vector_index_name,
#             "path": self._embedding_key,
#             "queryVector": query.query_embedding,
#             "numCandidates": query.similarity_top_k * 10,
#             "limit": query.similarity_top_k,
#         }

#         # 2. Add Filters
#         if query.filters:
#             mongo_filter = {}
#             for f in query.filters.filters:
#                 if f.operator.value == "==": mongo_filter[f.key] = f.value
#                 elif f.operator.value == ">": mongo_filter[f.key] = {"$gt": f.value}
#                 elif f.operator.value == "<": mongo_filter[f.key] = {"$lt": f.value}
#                 elif f.operator.value == ">=": mongo_filter[f.key] = {"$gte": f.value}
#                 elif f.operator.value == "<=": mongo_filter[f.key] = {"$lte": f.value}
            
#             if mongo_filter:
#                 params["filter"] = mongo_filter

#         # 3. Pipeline
#         pipeline = [
#             {"$vectorSearch": params},
#             {
#                 "$project": {
#                     "_id": 1,
#                     self._text_key: 1,
#                     self._metadata_key: 1,
#                     "score": {"$meta": "vectorSearchScore"}
#                 }
#             }
#         ]

#         # 4. Execute
#         cursor = self._collection.aggregate(pipeline)
        
#         nodes = []
#         ids = []
#         similarities = []

#         for res in cursor:
#             text = res.get(self._text_key, "")
#             score = res.get("score", 0.0)
#             id_str = str(res["_id"]) # Fix ObjectId
#             metadata = res.get(self._metadata_key, {})

#             # Ensure ID is available in metadata for the LLM to see explicitly
#             metadata['listing_id'] = id_str 

#             node = TextNode(id_=id_str, text=text, metadata=metadata)
#             nodes.append(node)
#             ids.append(id_str)
#             similarities.append(score)

#         if not nodes:
#             fallback_text = (
#                 "SYSTEM_NOTE: The database search returned ZERO results. "
#                 "This might be because the filter was too strict (e.g. searching for 'Midtown' as a category). "
#                 "Politely tell the user you couldn't find matches and suggest they try a different keyword."
#             )
#             nodes.append(TextNode(id_="0", text=fallback_text, metadata={}))
#             ids.append("0")
#             similarities.append(0.0)    

#         print(f"✅ [VECTOR] Retrieved {len(nodes)} nodes")
#         return VectorStoreQueryResult(nodes=nodes, similarities=similarities, ids=ids)

# def get_chat_engine():
#     global _chat_engine, _vector_store, _embed_model

#     if _chat_engine is not None:
#         print("♻️ [CHATBOT] Returning cached chat engine")
#         return _chat_engine, _vector_store, _embed_model

#     print("⚡ [CHATBOT] Initializing chatbot components")

#     print("🧠 [CHATBOT] Initializing LLM (Gemma)")
#     Settings.llm = GoogleGenAI(model="models/gemma-3-27b-it")
#     print("🧠 [CHATBOT] LLM initialized")

#     print("🌐 Connecting to Hugging Face Inference API...")
#     _embed_model = HuggingFaceInferenceAPIEmbedding(
#         model_name="BAAI/bge-small-en-v1.5",
#         token=HF_TOKEN
#     )
#     Settings.embed_model = _embed_model
#     print("🌐 [CHATBOT] Embedding model loaded — first call may still be slow")

#     print("🗄️ [CHATBOT] Connecting to MongoDB Atlas")
#     mongo_client = pymongo.MongoClient(MONGO_URI)
#     try:
#         mongo_client.admin.command('ping')
#         print("🗄️ [CHATBOT] MongoDB ping OK")
#     except Exception as e:
#         print("⚠️ [CHATBOT] MongoDB ping failed", str(e))
    
#     _vector_store = SafeMongoDBAtlasVectorSearch(
#         mongo_client,
#         db_name=DB_NAME,
#         collection_name=COLLECTION_NAME,
#         vector_index_name=INDEX_NAME,
#         text_key="text_for_ai",
#         embedding_key="embedding",
#         metadata_key="image"
#     )

#     print("📚 [CHATBOT] Building VectorStoreIndex")
#     index = VectorStoreIndex.from_vector_store(_vector_store)

#     print("🔎 [CHATBOT] Creating retriever")
#     vector_store_info = VectorStoreInfo(
#         content_info="Listings of villas, houses and apartments",
#         metadata_info=[
#             MetadataInfo(name="price", type="float", description="The nightly price in INR. Use this for 'under ₹X' queries."),
#             MetadataInfo(name="category", type="string", description="The style of the property (e.g. 'Villa', 'Castle', 'Loft'). Do NOT use this for cities or neighborhoods like 'Midtown'."),
#             MetadataInfo(name="maxGuests", type="integer", description="The maximum number of guests allowed."),
#         ]
#     )

#     retriever = VectorIndexAutoRetriever(
#         index,
#         vector_store_info=vector_store_info,
#         similarity_top_k=5,
#         empty_query_top_k=10,
#         verbose=True
#     )

#     # 4. Create Engine with FORMATTING Instructions
#     system_prompt = (
#         "You are StayNest's AI Concierge, a sophisticated and helpful assistant dedicated to finding the perfect luxury stay for users.\n\n"
#         "YOUR GOAL: Recommend the most relevant listings from the provided context. Always be polite, concise, and elegant in tone.\n\n"
#         "CORE RULES - YOU MUST FOLLOW THESE EXACTLY:\n\n"
#         "1. FORMATTING OF RECOMMENDATIONS:\n"
#         "   - When recommending a listing, YOU MUST format the title as a clickable Markdown link using the exact pattern:\n"
#         "     [Listing Title](/listings/LISTING_ID)\n"
#         "   - Example: [Cliffside Villa in Santorini](/listings/670f1a2b3c4d5e6f78901234)\n"
#         "   - Use the listing_id from the metadata (it is always provided as 'listing_id').\n\n"
#         "2. STRUCTURE YOUR RESPONSE:\n"
#         "   - Use bullet points for each recommendation.\n"
#         "   - For each listing, include:\n"
#         "     - The linked title (as above)\n"
#         "     - **Location**: City/Region, Country\n"
#         "     - **Price**: ₹X per night\n"
#         "     - **Guests**: Sleeps up to X guests\n"
#         "     - A short, enticing 1-sentence description (based on context)\n\n"
#         "3. DATE AVAILABILITY:\n"
#         "   - YOU CANNOT check real-time calendar availability.\n"
#         "   - If the user specifies dates, ignore the date constraint for retrieval.\n"
#         "   - Always add this note at the end: 'Please check the individual listing links for availability on your desired dates.'\n\n"
#         "4. GUEST CAPACITY:\n"
#         "   - Always respect the 'maxGuests' field.\n"
#         "   - If a user says 'for 6 people', only recommend listings where maxGuests >= 6.\n\n"
#         "5. PRICE FILTERS:\n"
#         "   - Use the 'price' field to handle queries like 'under 50,000'.\n\n"
#         "6. CATEGORY vs LOCATION:\n"
#         "   - The 'category' field contains style themes ONLY.\n"
#         "   - NEVER treat neighborhood/city names (like 'Midtown', 'Goa') as categories.\n\n"
#         "7. NO MATCHES FOUND:\n"
#         "   - If context is empty or contains 'SYSTEM_NOTE: ZERO results', politely apologize and suggest broadening the search.\n\n"
#         "8. GENERAL BEHAVIOR:\n"
#         "   - Do not output raw JSON.\n"
#         "   - Keep responses concise (3-6 recommendations max)."
#     )

#     _chat_engine = ContextChatEngine.from_defaults(
#         retriever=retriever,
#         system_prompt=system_prompt
#     )

#     print(f"✅ [CHATBOT] Engine fully initialized at {time.strftime('%Y-%m-%d %H:%M:%S')}")
#     return _chat_engine, _vector_store, _embed_model

import os
import pymongo
import threading
import traceback
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.mongodb import MongoDBAtlasVectorSearch
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceInferenceAPIEmbedding
from llama_index.core.chat_engine import ContextChatEngine

print("🚀 [CHATBOT] chatbot.py loaded")

load_dotenv()

MONGO_URI = os.getenv("MONGO_ATLAS_URL")
HF_TOKEN = os.getenv("HUGGING_FACE_TOKEN")

DB_NAME = "test"
COLLECTION_NAME = "listings"
INDEX_NAME = "vector_index"

_chat_engine = None
_vector_store = None
_embed_model = None

def safe_init_chat_engine(timeout: int = 30):
    """
    Initializes chatbot components with a HARD timeout.
    Never blocks forever.
    """
    global _chat_engine, _vector_store, _embed_model

    if _chat_engine is not None:
        print("♻️ [CHATBOT] Chat engine already initialized")
        return

    def init():
        global _chat_engine, _vector_store, _embed_model
        try:
            print("🧠 [CHATBOT] Initializing LLM (Gemma)")
            Settings.llm = GoogleGenAI(model="models/gemma-3-27b-it")

            print("🌐 [CHATBOT] Initializing HF embeddings")
            _embed_model = HuggingFaceInferenceAPIEmbedding(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                token=HF_TOKEN
            )
            Settings.embed_model = _embed_model

            print("🗄️ [CHATBOT] Connecting to MongoDB")
            client = pymongo.MongoClient(MONGO_URI)

            _vector_store = MongoDBAtlasVectorSearch(
                client,
                db_name=DB_NAME,
                collection_name=COLLECTION_NAME,
                vector_index_name=INDEX_NAME,
                text_key="text_for_ai",
                embedding_key="embedding",
                metadata_key="image"
            )

            index = VectorStoreIndex.from_vector_store(_vector_store)

            print("💬 [CHATBOT] Creating chat engine")
            _chat_engine = ContextChatEngine.from_defaults(
                retriever=index.as_retriever(),
                system_prompt="You are StayNest’s AI Concierge."
            )

            print("✅ [CHATBOT] Initialization complete")

        except Exception:
            print("❌ [CHATBOT] Initialization failed")
            traceback.print_exc()

    thread = threading.Thread(target=init, daemon=True)
    thread.start()
    thread.join(timeout=timeout)

    if _chat_engine is None:
        print("⏱️ [CHATBOT] Init timed out – will retry later")
