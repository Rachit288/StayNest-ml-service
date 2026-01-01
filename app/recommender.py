import numpy as np
from typing import List, Dict
from llama_index.core.vector_stores.types import VectorStoreQuery
from bson import ObjectId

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

    def recommend_by_id(self, listing_id: str, top_k: int = 5) -> List[Dict]:  
        print(f"🔎 [RECOMMENDER] recommend_by_id: {listing_id}")
        try:
            listing = self.vector_store._collection.find_one({"_id": ObjectId(listing_id)})
        except Exception as e:
            print("❌ [RECOMMENDER] Invalid ObjectId", e)
            return []

        if not listing or "embedding_google" not in listing:
            print("⚠️ [RECOMMENDER] Listing not found or missing embedding")
            return []

        return self._perform_search(listing["embedding_google"], top_k, exclude_ids=[listing_id])

    def recommend_by_text(self, description: str, top_k: int = 5) -> List[Dict]:        
        print("✍️ [RECOMMENDER] recommend_by_text")
        query_vector = self.embed_model.get_text_embedding(description)
        return self._perform_search(query_vector, top_k)
    
    def recommend_by_history(self, listing_ids: List[str], top_k: int = 5) -> List[Dict]:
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
        return self._perform_search(avg_vector, top_k, exclude_ids=listing_ids)        

    def _perform_search(self, query_vector: List[float], top_k: int, exclude_ids: List[str] = []) -> List[Dict]:        
        print("🔍 [RECOMMENDER] Performing vector search")

        query = VectorStoreQuery(
            query_embedding=query_vector,
            similarity_top_k=top_k + len(exclude_ids)
        )

        result = self.vector_store.query(query)

        recommendations = []
        for i, node in enumerate(result.nodes):
            if node.id_ in exclude_ids:
                continue

            recommendations.append({
                "id": node.id_,
                "title": node.text.split("\n")[0] if node.text else "Untitled",
                "image": node.metadata.get("url", ""),
                "match_score": f"{result.similarities[i]:.2f}"
            })

            if len(recommendations) >= top_k:
                break

        print(f"✅ [RECOMMENDER] Returning {len(recommendations)} results")
        return recommendations