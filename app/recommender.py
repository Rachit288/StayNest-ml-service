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

        return self._perform_search(
            listing["embedding_google"], 
            top_k, 
            exclude_ids=[listing_id], 
            exclude_owner=user_id
        )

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
        return self._perform_search(
            avg_vector, 
            top_k, 
            exclude_ids=listing_ids, 
            exclude_owner=user_id
        )

    def _perform_search(
        self, 
        query_vector: List[float], 
        top_k: int, 
        exclude_ids: List[str] = None, 
        exclude_owner: str = None
    ) -> List[Dict]:        
        print("🔍 [RECOMMENDER] Performing vector search")

        if exclude_ids is None:
            exclude_ids = []

        filters_list = []

        # CRITICAL: Always exclude owner's listings (as string for MetadataFilter)
        if exclude_owner:
            # Validate it's a proper ObjectId format
            if isinstance(exclude_owner, str) and len(exclude_owner) == 24:
                filters_list.append(
                    MetadataFilter(
                        key="owner", 
                        value=exclude_owner,  # Keep as string
                        operator=FilterOperator.NE
                    )
                )
                print(f"🚫 [RECOMMENDER] Excluding owner: {exclude_owner}")
            else:
                print(f"⚠️ [RECOMMENDER] Invalid owner format: {exclude_owner}")

        llama_filters = MetadataFilters(filters=filters_list) if filters_list else None

        # Fetch more candidates to account for excluded items
        # Increase fetch_k significantly to ensure we get enough non-owner results
        fetch_k = max(top_k * 20, 100)  # At least 100, or 20x the requested amount

        query = VectorStoreQuery(
            query_embedding=query_vector,
            similarity_top_k=fetch_k,
            filters=llama_filters
        )

        try:
            result = self.vector_store.query(query)
            print(f"📊 [RECOMMENDER] Vector search returned {len(result.nodes)} candidates")
        except Exception as e:
            print(f"❌ [RECOMMENDER] Query failed: {e}")
            traceback.print_exc()
            return []

        recommendations = []
        
        # Process results with strict filtering
        for i, node in enumerate(result.nodes):
            # Skip items in exclude_ids list
            if node.id_ in exclude_ids:
                print(f"⏭️ [RECOMMENDER] Skipping excluded ID: {node.id_}")
                continue

            # DOUBLE-CHECK: Manual Owner verification (defense in depth)
            node_owner = node.metadata.get("owner")
            if exclude_owner and node_owner:
                # Normalize both to string for comparison
                node_owner_str = str(node_owner)
                exclude_owner_str = str(exclude_owner)
                
                if node_owner_str == exclude_owner_str:
                    print(f"⚠️ [RECOMMENDER] SAFETY CHECK: Blocked own listing {node.id_}")
                    continue

            # Add valid recommendation
            self._add_node_to_list(node, result.similarities[i], recommendations)
            
            # Stop when we have enough
            if len(recommendations) >= top_k:
                break

        # Log results
        if len(recommendations) == 0:
            print("❌ [RECOMMENDER] WARNING: No recommendations found after filtering!")
        elif len(recommendations) < top_k:
            print(f"⚠️ [RECOMMENDER] Only found {len(recommendations)}/{top_k} recommendations")
        else:
            print(f"✅ [RECOMMENDER] Returning {len(recommendations)} recommendations")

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