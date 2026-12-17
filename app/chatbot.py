import os
import pymongo
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.schema import TextNode
from llama_index.vector_stores.mongodb import MongoDBAtlasVectorSearch
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.core.vector_stores.types import VectorStoreQuery, VectorStoreQueryResult
from llama_index.core.retrievers import VectorIndexAutoRetriever
from llama_index.core.vector_stores import MetadataInfo, VectorStoreInfo
from llama_index.core.chat_engine import ContextChatEngine, SimpleChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters, FilterOperator
from llama_index.core.embeddings import MockEmbedding
import time
from bson import ObjectId, errors
import logging
import re

# Suppress warnings
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

print("🚀 [CHATBOT] chatbot.py import started")

load_dotenv()

logger = logging.getLogger(__name__)

# CONFIGURATION
MONGO_URI = os.getenv("MONGO_ATLAS_URL")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

DB_NAME = "test"
COLLECTION_NAME = "listings"

INDEX_NAME = "listings_auto_index"
EMBEDDING_KEY = "embedding_google"  # required by the vector store constructor; unused with autoEmbed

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
        return 

    print("⚡ [CHATBOT] Loading Global Resources...")
    
    # 1. Models - Gemini 2.5 Flash
    Settings.llm = GoogleGenAI(
        model="models/gemini-2.5-flash",
        api_key=GOOGLE_API_KEY,
    )

    # ---- Embeddings ----
    # Atlas generates the embeddings (autoEmbed index on text_for_ai).
    # LlamaIndex still wants an embed model object, so we give it a placeholder.
    _embed_model = MockEmbedding(embed_dim=1024)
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

def extract_price_filter(message: str) -> tuple[MetadataFilter | None, str]:
    """
    Extract price constraints from natural language queries.
    Returns (filter, cleaned_message)
    """
    message_lower = message.lower()
    
    # Pattern: "under X", "below X", "less than X", "max X"
    under_match = re.search(r'(?:under|below|less than|max|maximum)\s+(\d+(?:,\d+)?)', message_lower)
    if under_match:
        price = float(under_match.group(1).replace(',', ''))
        filter_obj = MetadataFilter(key="price", value=price, operator=FilterOperator.LTE)
        return filter_obj, message
    
    # Pattern: "over X", "above X", "more than X", "min X"
    over_match = re.search(r'(?:over|above|more than|min|minimum)\s+(\d+(?:,\d+)?)', message_lower)
    if over_match:
        price = float(over_match.group(1).replace(',', ''))
        filter_obj = MetadataFilter(key="price", value=price, operator=FilterOperator.GTE)
        return filter_obj, message
    
    # Pattern: "between X and Y"
    between_match = re.search(r'between\s+(\d+(?:,\d+)?)\s+and\s+(\d+(?:,\d+)?)', message_lower)
    if between_match:
        min_price = float(between_match.group(1).replace(',', ''))
        max_price = float(between_match.group(2).replace(',', ''))
        # Return min filter, we'll add max in create_chat_engine
        filter_obj = MetadataFilter(key="price", value=min_price, operator=FilterOperator.GTE)
        return filter_obj, message
    
    # Pattern: "around X", "approximately X" - use range of ±20%
    around_match = re.search(r'(?:around|approximately|about)\s+(\d+(?:,\d+)?)', message_lower)
    if around_match:
        price = float(around_match.group(1).replace(',', ''))
        min_price = price * 0.8
        max_price = price * 1.2
        filter_obj = MetadataFilter(key="price", value=max_price, operator=FilterOperator.LTE)
        return filter_obj, message
    
    return None, message

def extract_guest_filter(message: str) -> MetadataFilter | None:
    """Extract guest count from queries like 'for 6 people', '8 guests'"""
    message_lower = message.lower()
    
    # Pattern: "for X people/guests", "X people/guests", "sleeps X"
    guest_match = re.search(r'(?:for\s+)?(\d+)\s+(?:people|guests|person)', message_lower)
    if guest_match:
        guest_count = int(guest_match.group(1))
        return MetadataFilter(key="maxGuests", value=guest_count, operator=FilterOperator.GTE)
    
    sleeps_match = re.search(r'sleeps?\s+(\d+)', message_lower)
    if sleeps_match:
        guest_count = int(sleeps_match.group(1))
        return MetadataFilter(key="maxGuests", value=guest_count, operator=FilterOperator.GTE)
    
    return None

class SearchRateLimited(Exception):
    """Atlas automated-embedding query rejected for exceeding the rate limit."""

class SafeMongoDBAtlasVectorSearch(MongoDBAtlasVectorSearch):
    """
    Fixes ObjectId conversion, handles Filters robustly, and ensures Type Safety.
    Includes AUTOMATIC FALLBACK that preserves owner filter.
    Queries Atlas with TEXT (automated embedding), not with a query vector.
    """
    def _query(self, query: VectorStoreQuery, **kwargs) -> VectorStoreQueryResult:
        try:
            return self._search_with_fallback(query)
        except SearchRateLimited:
            # Atlas rejected the query for exceeding the per-minute limit. Tell the chat LLM
            # (and the recommender, which ignores this node) instead of pretending nothing matched.
            print("⏳ [VECTOR] Rate limit hit, returning SEARCH_BUSY note")
            busy_node = TextNode(
                id_="search_busy",
                text="SYSTEM_NOTE: SEARCH_BUSY. The search service is temporarily rate limited.",
                metadata={},
            )
            return VectorStoreQueryResult(nodes=[busy_node], similarities=[0.0], ids=["search_busy"])

    def _search_with_fallback(self, query: VectorStoreQuery) -> VectorStoreQueryResult:
        print("🔍 [VECTOR] Query Start...")
        
        # 1. Try Strict Search (With Filters)
        result = self._execute_mongo_search(query, use_filters=True)
        
        # 2. Fallback: If 0 results, try Relaxed Search (Drop non-owner filters)
        if not result.nodes or len(result.nodes) == 0:
            print("⚠️ [VECTOR] Strict search returned 0 results. Attempting Fallback (Relaxed Search)...")
            result = self._execute_mongo_search(query, use_filters=False)
            
            # Add a system note to the first node so the LLM knows what happened
            if result.nodes:
                original_text = result.nodes[0].text
                warning = "SYSTEM_NOTE: Exact filter match failed. Showing similar listings that might be outside the exact price/category range.\n\n"
                result.nodes[0].text = warning + original_text
        
        # 3. If still no results, return empty with helpful message
        if not result.nodes or len(result.nodes) == 0:
            print("❌ [VECTOR] No results found even with relaxed search")
            dummy_node = TextNode(
                id_="no_results",
                text="SYSTEM_NOTE: ZERO results found. The database might not contain listings matching these criteria.",
                metadata={}
            )
            return VectorStoreQueryResult(nodes=[dummy_node], similarities=[0.0], ids=["no_results"])

        return result

    def _execute_mongo_search(self, query: VectorStoreQuery, use_filters: bool = True) -> VectorStoreQueryResult:
        query_text = (query.query_str or "").strip()
        if not query_text:
            print("⚠️ [VECTOR] Empty query_str, using a generic query")
            query_text = "luxury vacation rental"

        params = {
            "index": self._vector_index_name,
            "path": self._text_key,          # "text_for_ai", the autoEmbed field
            "query": query_text,
            "numCandidates": query.similarity_top_k * 10,
            "limit": query.similarity_top_k,
        }

        mongo_filter = {}
        owner_filter = None

        if query.filters:
            for f in query.filters.filters:
                key = f.key
                val = f.value
                
                # ALWAYS preserve owner filter (Security - never drop this)
                if key == "owner":
                    # Convert string to ObjectId for MongoDB comparison
                    if isinstance(val, str):
                        try: 
                            val = ObjectId(val)
                        except (errors.InvalidId, TypeError): 
                            print(f"⚠️ [VECTOR] Invalid ObjectId string for owner: {val}")
                            pass
                    owner_filter = {"owner": {"$ne": val}}
                    continue

                # Skip other filters if we are in "Relaxed Mode"
                if not use_filters:
                    continue

                # --- TYPE SAFETY FIXES ---
                if key == "price":
                    try: 
                        val = float(val)
                    except: 
                        print(f"⚠️ [VECTOR] Could not convert price to float: {val}")
                        continue
                elif key == "maxGuests":
                    try: 
                        val = int(val)
                    except: 
                        print(f"⚠️ [VECTOR] Could not convert maxGuests to int: {val}")
                        continue

                # --- OPERATOR MAPPING ---
                op_symbol = f.operator.value if hasattr(f.operator, "value") else str(f.operator)

                if op_symbol == "!=" or f.operator == FilterOperator.NE:
                    mongo_filter[key] = {"$ne": val}
                elif op_symbol == "==" or f.operator == FilterOperator.EQ:
                    mongo_filter[key] = val
                elif op_symbol == ">" or f.operator == FilterOperator.GT:
                    mongo_filter[key] = {"$gt": val}
                elif op_symbol == "<" or f.operator == FilterOperator.LT:
                    mongo_filter[key] = {"$lt": val}
                elif op_symbol == ">=" or f.operator == FilterOperator.GTE:
                    mongo_filter[key] = {"$gte": val}
                elif op_symbol == "<=" or f.operator == FilterOperator.LTE:
                    mongo_filter[key] = {"$lte": val}
                elif op_symbol == "in" or f.operator == FilterOperator.IN:
                    mongo_filter[key] = {"$in": val}

        # Always add owner filter back if it exists
        if owner_filter:
            mongo_filter.update(owner_filter)

        if mongo_filter:
            params["filter"] = mongo_filter
            print(f"🔍 [VECTOR] Mode={'STRICT' if use_filters else 'RELAXED'} | Filter: {mongo_filter}")
        
        # Pipeline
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

        try:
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

                final_text = f"{text}\n[METADATA: Price=₹{metadata['price']}, Guests={metadata['maxGuests']}]" 

                node = TextNode(id_=id_str, text=final_text, metadata=metadata)
                nodes.append(node)
                ids.append(id_str)
                similarities.append(score)

            print(f"✅ [VECTOR] Retrieved {len(nodes)} nodes")
            return VectorStoreQueryResult(nodes=nodes, similarities=similarities, ids=ids)
            
        except Exception as e:
            if "rate limit" in str(e).lower():
                raise SearchRateLimited(str(e)) from e
            print(f"❌ [VECTOR] Aggregation failed: {e}")
            import traceback
            traceback.print_exc()
            return VectorStoreQueryResult(nodes=[], similarities=[], ids=[])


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

def create_chat_engine(user_id: str | None = None, user_message: str = ""):
    """Create fresh engine per request with intelligent filter extraction"""
    if not _index:
        init_globals()

    filters = []
    
    # 1. Owner filter (security - always apply)
    if user_id:
        try:
            # Convert to string for MetadataFilter (it expects string/int/float)
            # The SafeMongoDBAtlasVectorSearch will convert it to ObjectId internally
            user_id_str = str(user_id) if not isinstance(user_id, str) else user_id
            
            # Validate it's a proper ObjectId format (24 hex chars)
            if len(user_id_str) == 24 and all(c in '0123456789abcdefABCDEF' for c in user_id_str):
                filters.append(
                    MetadataFilter(key="owner", value=user_id_str, operator=FilterOperator.NE)
                )
                print(f"✅ [CHATBOT] Applied owner filter for user: {user_id_str}")
            else:
                logger.warning(f"Invalid user_id format (not 24 hex chars): {user_id_str}")
        except Exception as e:
            logger.warning(f"Error processing user_id {user_id}: {e}")
    
    # 2. Extract price filter from message
    price_filter, _ = extract_price_filter(user_message)
    if price_filter:
        filters.append(price_filter)
        print(f"💰 [CHATBOT] Applied price filter: {price_filter.key} {price_filter.operator.value} {price_filter.value}")
    
    # 3. Extract guest filter from message
    guest_filter = extract_guest_filter(user_message)
    if guest_filter:
        filters.append(guest_filter)
        print(f"👥 [CHATBOT] Applied guest filter: {guest_filter.key} {guest_filter.operator.value} {guest_filter.value}")

    retriever = VectorIndexAutoRetriever(
        index=_index,
        vector_store_info=VectorStoreInfo(
            content_info="Luxury vacation rental listings",
            metadata_info=[
                MetadataInfo(name="price", type="float", description="Price per night in INR (Indian Rupees)"),
                MetadataInfo(name="maxGuests", type="integer", description="Maximum number of guests"),
                MetadataInfo(name="category", type="string", description="Property category (e.g. Tropical, Pool)"),
                MetadataInfo(name="owner", type="string", description="Owner user ID"),
            ],
        ),
        similarity_top_k=6,  # Increased from 5 to get more options
        extra_filters=MetadataFilters(filters=filters) if filters else None,
        verbose=True, 
    )

    memory = ChatMemoryBuffer.from_defaults(token_limit=4000)

    engine = ContextChatEngine.from_defaults(
        retriever=retriever,
        memory=memory,
    )

    return engine, _vector_store, _embed_model
    
# System Prompt defined but used in main.py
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
        "   - Use the 'price' field to handle queries like 'under 1000'.\n"
        "   - Price is always in INR (Indian Rupees).\n\n"
        "6. CATEGORY vs LOCATION:\n"
        "   - The 'category' field contains style themes ONLY.\n"
        "   - NEVER treat neighborhood/city names (like 'Midtown', 'Goa') as categories.\n\n"
        "7. NO MATCHES FOUND:\n"
        "   - If context contains 'SYSTEM_NOTE: ZERO results', politely inform the user that no exact matches were found.\n"
        "   - Suggest broadening the search (e.g., 'try a higher budget' or 'consider nearby areas').\n\n"
        "8. GENERAL BEHAVIOR:\n"
        "   - Do not output raw JSON.\n"
        "   - Keep responses concise (3-6 recommendations max).\n"
        "   - Be conversational and helpful.\n\n"
        "9. OWNER LISTINGS:\n"
        "   - Do not show the user's own properties.\n\n"
        "10. SEARCH BUSY:\n"
        "   - If context contains 'SYSTEM_NOTE: SEARCH_BUSY', apologise briefly and ask the user to try again in about a minute.\n"
        "   - Do not recommend any listings and do not claim that no listings exist."
    )