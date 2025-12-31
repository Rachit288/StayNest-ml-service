from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import traceback
import os
import uvicorn

print("🚀 main.py import started")

app = FastAPI()

# Note: We initialize this inside the endpoints or a startup event
# to prevent import-time crashes.

class ChatRequest(BaseModel):
    message: str
    page_context: Optional[str] = "general"
    listing_id: Optional[str] = None

class RecommendationRequest(BaseModel):
    listing_id: Optional[str] = None
    description: Optional[str] = None

class UserHistoryRequest(BaseModel):
    history_ids: List[str]
    
class EmbeddingRequest(BaseModel):
    text: str

@app.get("/")
def home():
    return {"status": "active"}

@app.post("/chat")
def chat_with_ai(payload: ChatRequest):
    try:
        print("➡️ /chat hit")
        from app.chatbot import get_chat_engine 
        print("✅ chatbot import done")
        # Lazy Load Here
        chat_engine, _, _ = get_chat_engine()
        print("✅ chat engine loaded")

        print(f"📩 Chat: {payload.message} | Context: {payload.page_context}")

        if payload.page_context == "listing" and payload.listing_id:
            prompt = f"CONTEXT: User is viewing listing {payload.listing_id}. Answer relative to this if asked. \nQuery: {payload.message}"
            response = chat_engine.chat(prompt)
        elif payload.page_context == "booking":
            prompt = f"CONTEXT: User is at checkout. Standard policy: Free cancel 48h. \nQuery: {payload.message}"
            response = chat_engine.chat(prompt)
        else:
            response = chat_engine.chat(payload.message)
        
        print("✅ response generated")
        return {"response": str(response)}

    except Exception as e:
        print("❌ Chat Error:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/recommend")
def recommend_listings(payload: RecommendationRequest):
    try:
        from app.chatbot import get_chat_engine  # ✅ LAZY
        from app.recommender import RecommendationEngine  # ✅ LAZY
        # Lazy Load Here
        _, vector_store, embed_model = get_chat_engine()
        rec_engine = RecommendationEngine(vector_store, embed_model)

        results = []
        if payload.listing_id:
            results = rec_engine.recommend_by_id(payload.listing_id)
        elif payload.description:
            results = rec_engine.recommend_by_text(payload.description)
        
        return {"recommendations": results}
    except Exception as e:
        print("❌ Rec Error:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/recommend-for-user")
def recommend_for_user(payload: UserHistoryRequest):
    try:
        from app.chatbot import get_chat_engine  # ✅ LAZY
        from app.recommender import RecommendationEngine  # ✅ LAZY
        # Lazy Load Here
        _, vector_store, embed_model = get_chat_engine()
        rec_engine = RecommendationEngine(vector_store, embed_model)
        
        results = rec_engine.recommend_by_history(payload.history_ids)
        return {"recommendations": results}          
    except Exception as e:
        print("❌ User Rec Error:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/get-embedding")
def get_embedding(payload: EmbeddingRequest):
    try:
        from app.chatbot import get_chat_engine  # ✅ LAZY
        _, _, embed_model = get_chat_engine()
        vector = embed_model.get_text_embedding(payload.text)
        return {"embedding": vector}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        reload=False
    )