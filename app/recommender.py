from typing import List, Dict
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterOperator
from bson import ObjectId
import traceback
import time
import hashlib

print("🚀 [RECOMMENDER] recommender.py import started")

# --- Tiny in-process cache ----------------------------------------------------------
# M0 without a payment method allows only ~3 automated-embedding queries per minute for the
# whole cluster, so identical recommendation requests are served from memory instead.
CACHE_TTL_SECONDS = 3600
CACHE_MAX_ENTRIES = 500
_cache: Dict[str, tuple] = {}


def _cache_key(query_text, top_k, exclude_ids, exclude_owner) -> str:
    raw = f"{query_text}|{top_k}|{sorted(exclude_ids or [])}|{exclude_owner}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(key: str):
    entry = _cache.get(key)
    if not entry:
        return None
    stored_at, value = entry
    if time.time() - stored_at > CACHE_TTL_SECONDS:
        _cache.pop(key, None)
        return None
    return value


def _cache_set(key: str, value) -> None:
    if len(_cache) >= CACHE_MAX_ENTRIES:
        oldest = min(_cache, key=lambda k: _cache[k][0])
        _cache.pop(oldest, None)
    _cache[key] = (time.time(), value)

# With Atlas automated embedding, vectors live inside Atlas (not in our documents),
# so every recommendation is a TEXT query that Atlas embeds for us.
HISTORY_MAX_ITEMS = 5          # how many recently viewed/saved listings feed the query
HISTORY_SNIPPET_CHARS = 400    # per-listing text taken into the combined query


class RecommendationEngine:
    def __init__(self, vector_store, embed_model=None):
        """
        vector_store: SafeMongoDBAtlasVectorSearch (queries Atlas with text).
        embed_model: unused now (Atlas embeds queries); kept so main.py does not change.
        """
        print("🛠️ [RECOMMENDER] Engine initialized")
        self.vector_store = vector_store
        self.embed_model = embed_model

    def recommend_by_id(self, listing_id: str, top_k: int = 5, user_id: str = None) -> List[Dict]:
        print(f"🔎 [RECOMMENDER] recommend_by_id: {listing_id}, User: {user_id}")

        if not ObjectId.is_valid(listing_id):
            print(f"❌ [RECOMMENDER] Invalid ObjectId format: {listing_id}")
            return []
        try:
            if not hasattr(self.vector_store, "_collection"):
                print("❌ [RECOMMENDER] Vector store does not support direct collection access")
                return []
            listing = self.vector_store._collection.find_one(
                {"_id": ObjectId(listing_id)}, {"text_for_ai": 1}
            )
        except Exception as e:
            print("❌ [RECOMMENDER] Lookup failed", e)
            return []

        if not listing or not listing.get("text_for_ai"):
            print("⚠️ [RECOMMENDER] Listing not found or has no text_for_ai")
            return []

        return self._perform_search(
            listing["text_for_ai"],
            top_k,
            exclude_ids=[listing_id],
            exclude_owner=user_id,
        )

    def recommend_by_text(self, description: str, top_k: int = 5, user_id: str = None) -> List[Dict]:
        print("✍️ [RECOMMENDER] recommend_by_text")
        return self._perform_search(description, top_k, exclude_owner=user_id)

    def recommend_by_history(self, listing_ids: List[str], top_k: int = 5, user_id: str = None) -> List[Dict]:
        print("📜 [RECOMMENDER] recommend_by_history")

        valid_ids = [i for i in listing_ids if ObjectId.is_valid(i)]
        if not valid_ids:
            print("⚠️ [RECOMMENDER] No valid IDs")
            return []

        # Assumes newer items are at the END of the list; check how the backend orders history.
        recent_ids = valid_ids[-HISTORY_MAX_ITEMS:]
        docs = list(
            self.vector_store._collection.find(
                {"_id": {"$in": [ObjectId(i) for i in recent_ids]}}, {"text_for_ai": 1}
            )
        )
        by_id = {str(d["_id"]): d.get("text_for_ai", "") for d in docs}

        # Atlas can't average vectors for us, so blend the listings' text into one query instead.
        snippets = [by_id[i][:HISTORY_SNIPPET_CHARS] for i in recent_ids if by_id.get(i)]
        if not snippets:
            print("⚠️ [RECOMMENDER] No listing text found for history")
            return []

        return self._perform_search(
            "\n\n".join(snippets),
            top_k,
            exclude_ids=listing_ids,
            exclude_owner=user_id,
        )

    def _perform_search(
        self,
        query_text: str,
        top_k: int,
        exclude_ids: List[str] = None,
        exclude_owner: str = None,
    ) -> List[Dict]:
        print("🔍 [RECOMMENDER] Performing vector search")

        if exclude_ids is None:
            exclude_ids = []

        key = _cache_key(query_text, top_k, exclude_ids, exclude_owner)
        cached = _cache_get(key)
        if cached is not None:
            print("⚡ [RECOMMENDER] Cache hit, no Atlas query used")
            return cached

        filters_list = []

        # CRITICAL: Always exclude owner's listings (as string for MetadataFilter)
        if exclude_owner:
            if isinstance(exclude_owner, str) and len(exclude_owner) == 24:
                filters_list.append(
                    MetadataFilter(key="owner", value=exclude_owner, operator=FilterOperator.NE)
                )
                print(f"🚫 [RECOMMENDER] Excluding owner: {exclude_owner}")
            else:
                print(f"⚠️ [RECOMMENDER] Invalid owner format: {exclude_owner}")

        llama_filters = MetadataFilters(filters=filters_list) if filters_list else None

        # Fetch extra candidates to account for excluded items
        fetch_k = max(top_k * 20, 100)

        query = VectorStoreQuery(
            query_str=query_text,
            similarity_top_k=fetch_k,
            filters=llama_filters,
        )

        try:
            result = self.vector_store.query(query)
            print(f"📊 [RECOMMENDER] Vector search returned {len(result.nodes)} candidates")
        except Exception as e:
            print(f"❌ [RECOMMENDER] Query failed: {e}")
            traceback.print_exc()
            return []

        recommendations = []

        for i, node in enumerate(result.nodes):
            # Placeholder nodes exist for the chat LLM; they are not real listings
            if node.id_ in ("no_results", "search_busy"):
                continue

            if node.id_ in exclude_ids:
                print(f"⏭️ [RECOMMENDER] Skipping excluded ID: {node.id_}")
                continue

            # DOUBLE-CHECK: manual owner verification (defense in depth)
            node_owner = node.metadata.get("owner")
            if exclude_owner and node_owner:
                if str(node_owner) == str(exclude_owner):
                    print(f"⚠️ [RECOMMENDER] SAFETY CHECK: Blocked own listing {node.id_}")
                    continue

            self._add_node_to_list(node, result.similarities[i], recommendations)

            if len(recommendations) >= top_k:
                break

        if len(recommendations) == 0:
            print("❌ [RECOMMENDER] WARNING: No recommendations found after filtering!")
        elif len(recommendations) < top_k:
            print(f"⚠️ [RECOMMENDER] Only found {len(recommendations)}/{top_k} recommendations")
        else:
            print(f"✅ [RECOMMENDER] Returning {len(recommendations)} recommendations")

        # Only cache real results: an empty list can also mean the query was rate-limited
        if recommendations:
            _cache_set(key, recommendations)

        return recommendations

    def _add_node_to_list(self, node, score, list_ref):
        """Helper to format and add a node to the results list"""
        title = node.metadata.get("title") or node.metadata.get("name")
        if not title and node.text:
            title = node.text.split("\n")[0][:50]

        recommendation = {
            "id": node.id_,
            "title": title or "Untitled Listing",
            "image": node.metadata.get("url", ""),
            "location": node.metadata.get("location", "Unknown"),
            "match_score": f"{score:.2f}",
            "price": node.metadata.get("price", "N/A"),
            "maxGuests": node.metadata.get("maxGuests", "N/A"),
        }

        list_ref.append(recommendation)
        print(f"✅ [RECOMMENDER] Added: {recommendation['title']} (score: {score:.2f})")