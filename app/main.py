from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import traceback
import os
import uvicorn
import asyncio

print("🚀 main.py import started")

app = FastAPI()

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

@app.get("/health")
def health():
    try:
        from app import chatbot
        ready = chatbot._chat_engine is not None
    except Exception:
        ready = False

    print(f"🩺 [HEALTH] ai_ready = {ready}")
    return {
        "status": "ok",
        "ai_ready": ready
    }

@app.post("/chat")
async def chat_with_ai(payload: ChatRequest):
    print("➡️ [CHAT] Request received")

    try:
        from app import chatbot

        if chatbot._chat_engine is None:
            print("⏳ [CHAT] Initializing chat engine...")
            chatbot.safe_init_chat_engine(timeout=30)

        if chatbot._chat_engine is None:
            return {
                "status": "warming_up",
                "message": "AI is warming up. Try again in 30 seconds."
            }

        loop = asyncio.get_running_loop()

        prompt = payload.message
        if payload.page_context == "listing" and payload.listing_id:
            prompt = f"Listing {payload.listing_id}: {payload.message}"

        print("🧠 [CHAT] Sending prompt to LLM")
        response = await loop.run_in_executor(
            None, lambda: chatbot._chat_engine.chat(prompt)
        )

        print("✅ [CHAT] Response generated")
        return {"response": str(response)}

    except Exception:
        print("❌ [CHAT] Error")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Chat failed")


@app.post("/recommend")
async def recommend(payload: RecommendationRequest):
    print("➡️ [RECOMMEND] Request received")

    try:
        from app import chatbot
        from app.recommender import RecommendationEngine

        if chatbot._vector_store is None or chatbot._embed_model is None:
            print("⏳ [RECOMMEND] Initializing components...")
            chatbot.safe_init_chat_engine(timeout=30)

        if chatbot._vector_store is None:
            return {
                "status": "warming_up",
                "message": "Recommender warming up. Try again shortly."
            }

        engine = RecommendationEngine(
            chatbot._vector_store,
            chatbot._embed_model
        )

        loop = asyncio.get_running_loop()

        if payload.listing_id:
            results = await loop.run_in_executor(
                None, lambda: engine.recommend_by_id(payload.listing_id)
            )
        elif payload.description:
            results = await loop.run_in_executor(
                None, lambda: engine.recommend_by_text(payload.description)
            )
        else:
            results = []

        print(f"✅ [RECOMMEND] {len(results)} results")
        return {"recommendations": results}

    except Exception:
        print("❌ [RECOMMEND] Error")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Recommendation failed")

@app.post("/recommend-for-user")
async def recommend_for_user(payload: UserHistoryRequest):
    print("➡️ [USER-REC] Request received")

    try:
        from app.chatbot import get_chat_engine
        from app.recommender import RecommendationEngine
        print("📦 [USER-REC] Imports done")

        loop = asyncio.get_running_loop()

        print("⏳ [USER-REC] Loading engine")
        _, vector_store, embed_model = await loop.run_in_executor(
            None, get_chat_engine
        )

        rec_engine = RecommendationEngine(vector_store, embed_model)

        print("📊 [USER-REC] Computing recommendations")
        results = await loop.run_in_executor(
            None, lambda: rec_engine.recommend_by_history(payload.history_ids)
        )

        print(f"✅ [USER-REC] Returned {len(results)} results")
        return {"recommendations": results}

    except Exception as e:
        print("❌ [USER-REC] Error occurred")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/get-embedding")
async def get_embedding(payload: EmbeddingRequest):
    print("➡️ [EMBED] Request received")

    try:
        from app.chatbot import get_chat_engine

        loop = asyncio.get_running_loop()

        print("⏳ [EMBED] Getting embedding model")
        _, _, embed_model = await loop.run_in_executor(
            None, get_chat_engine
        )

        print("🧮 [EMBED] Generating embedding")
        vector = await loop.run_in_executor(
            None, lambda: embed_model.get_text_embedding(payload.text)
        )

        print(f"✅ [EMBED] Generated vector of length {len(vector)}")
        return {"embedding": vector}

    except Exception as e:
        print("❌ [EMBED] Error occurred")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    
if __name__ == "__main__":
    # This block is now only used for local development
    port = int(os.environ.get("PORT", 8000))
    print(f"🚀 [MAIN] Starting Uvicorn locally on port {port}")
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        reload=True   # better for local dev
    )