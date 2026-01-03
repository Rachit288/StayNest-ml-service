import numpy as np
from typing import List, Dict
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterOperator
from bson import ObjectId
import traceback

print("🚀 [RECOMMENDER] recommender.py import started")

class RecommendationEngine:
    def __init__(self, vector_store, embed_model):
        """
        Initialize with the connected Database (vector_store) 
        and the AI Brain (embed_model) for generating vectors.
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
            if hasattr(self.vector_store, "_collection"):
                listing = self.vector_store._collection.find_one({"_id": ObjectId(listing_id)})
            else:
                print("❌ [RECOMMENDER] Vector store does not support direct collection access")
                return []
        except Exception as e:
            print("❌ [RECOMMENDER] Invalid ObjectId", e)
            return []

        if not listing or "embedding_google" not in listing:
            print("⚠️ [RECOMMENDER] Listing not found or missing embedding")
            return []

        return self._perform_search(listing["embedding_google"], top_k, exclude_ids=[listing_id], exclude_owner=user_id)

    def recommend_by_text(self, description: str, top_k: int = 5, user_id: str = None) -> List[Dict]:        
        print("✍️ [RECOMMENDER] recommend_by_text")
        query_vector = self.embed_model.get_text_embedding(description)
        return self._perform_search(query_vector, top_k, exclude_owner=user_id)
    
    def recommend_by_history(self, listing_ids: List[str], top_k: int = 5, user_id: str = None) -> List[Dict]:
        print("📜 [RECOMMENDER] recommend_by_history")

        object_ids = [ObjectId(i) for i in listing_ids if ObjectId.is_valid(i)]
        if not object_ids:
            print("⚠️ [RECOMMENDER] No valid IDs")
            return []

        docs = list(self.vector_store._collection.find({"_id": {"$in": object_ids}}))
        vectors = [d["embedding_google"] for d in docs if "embedding_google" in d]

        if not vectors:
            print("⚠️ [RECOMMENDER] No embeddings found")
            return []

        avg_vector = np.mean(vectors, axis=0).tolist()
        return self._perform_search(avg_vector, top_k, exclude_ids=listing_ids, exclude_owner=user_id)        

    def _perform_search(self, query_vector: List[float], top_k: int, exclude_ids: List[str] = [], exclude_owner: str = None) -> List[Dict]:        
        print("🔍 [RECOMMENDER] Performing vector search")

        if exclude_ids is None:
            exclude_ids = []

        filters_list = []

        if exclude_owner:
            filters_list.append(
                MetadataFilter(key="owner", value=str(exclude_owner), operator=FilterOperator.NE)
            )

        llama_filters = MetadataFilters(filters=filters_list) if filters_list else None

        fetch_k = 100

        query = VectorStoreQuery(
            query_embedding=query_vector,
            similarity_top_k=fetch_k,
            filters=llama_filters
        )

        try:
            result = self.vector_store.query(query)
        except Exception as e:
            print(f"❌ [RECOMMENDER] Query failed: {e}")
            traceback.print_exc()
            return []

        recommendations = []
        
        # 1. First Pass: Try to find strictly new items
        for i, node in enumerate(result.nodes):
            if node.id_ in exclude_ids:
                continue # Skip seen items

            # Manual Owner Check (Safety)
            node_owner = node.metadata.get("owner")
            if exclude_owner and node_owner and str(node_owner) == str(exclude_owner):
                continue

            self._add_node_to_list(node, result.similarities[i], recommendations)
            if len(recommendations) >= top_k:
                break

        # 2. Fallback: If we have ZERO or very few results, relax the history filter.
        # It's better to show a "Recently Viewed" favorite than an empty screen.
        if len(recommendations) < top_k:
            print(f"⚠️ [RECOMMENDER] Only found {len(recommendations)} new items. Filling with high-scoring history items.")
            
            for i, node in enumerate(result.nodes):
                if len(recommendations) >= top_k: break
                
                # Check if we already added this node in the first pass
                is_already_added = any(r["id"] == node.id_ for r in recommendations)
                if is_already_added: continue

                # STILL enforce the Owner check (Never show own listings)
                node_owner = node.metadata.get("owner")
                if exclude_owner and node_owner and str(node_owner) == str(exclude_owner):
                    continue
                
                # Add it, but maybe mark it? (Optional)
                self._add_node_to_list(node, result.similarities[i], recommendations)

        print(f"✅ [RECOMMENDER] Returning {len(recommendations)} results")
        return recommendations

    def _add_node_to_list(self, node, score, list_ref):
        """Helper to format and add a node to the results list"""
        title = node.metadata.get("title") or node.metadata.get("name")
        if not title and node.text:
            title = node.text.split("\n")[0][:50]
        
        list_ref.append({
            "id": node.id_,
            "title": title or "Untitled Listing",
            "image": node.metadata.get("url", ""), 
            "location": node.metadata.get("location", "Unknown"),
            "match_score": f"{score:.2f}"
        })