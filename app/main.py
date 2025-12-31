from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import traceback
import os
import uvicorn
import asyncio
import threading
from contextlib import asynccontextmanager

print("🚀 main.py import started")

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🟢 [LIFESPAN] Application startup")

    # Synchronous warmup — blocks until finished or fails loudly
    try:
        print("🔥 [LIFESPAN] Warming up AI components (synchronous)...")
        from app.chatbot import get_chat_engine
        engine, vs, emb = get_chat_engine()  # this should now complete before proceeding
        print("✅ [LIFESPAN] AI warmup complete")
    except Exception as e:
        print("❌ [LIFESPAN] Warmup failed — service will still start but first requests may fail")
        traceback.print_exc()
        # We don't raise → we want the service to stay alive even if warmup fails

    yield  # --- application is running ---

    print("🔴 [LIFESPAN] Application shutdown")

app = FastAPI(lifespan=lifespan)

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
    print("🩺 [MAIN] /health hit")
    try:
        from app.chatbot import is_ready, _chat_engine  # import only when needed
        ready = is_ready()
    except Exception:
        ready = False  # fallback — don't crash health check

    return {
        "status": "ok",
        "ai_ready": ready,
        "globals_set": _chat_engine is not None if '_chat_engine' in globals() else False
    }

@app.post("/chat")
async def chat_with_ai(payload: ChatRequest):
    print("➡️ [CHAT] Request received")

    try:
        from app.chatbot import get_chat_engine
        print("📦 [CHAT] Imported get_chat_engine")

        loop = asyncio.get_running_loop()

        print("⏳ [CHAT] Fetching chat engine (should be already warmed)")
        chat_engine, _, _ = await loop.run_in_executor(None, get_chat_engine)
        print("✅ [CHAT] Chat engine ready")

        if payload.page_context == "listing" and payload.listing_id:
            prompt = f"Listing {payload.listing_id}: {payload.message}"
        elif payload.page_context == "booking":
            prompt = f"Booking context: {payload.message}"
        else:
            prompt = payload.message

        print("🧠 [CHAT] Sending prompt to LLM")
        response = await loop.run_in_executor(
            None, lambda: chat_engine.chat(prompt)
        )

        print("✅ [CHAT] Response generated")
        return {"response": str(response)}

    except Exception as e:
        print("❌ [CHAT] Error occurred")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend")
async def recommend_listings(payload: RecommendationRequest):
    print("➡️ [RECOMMEND] Request received")

    try:
        from app.chatbot import get_chat_engine
        from app.recommender import RecommendationEngine
        print("📦 [RECOMMEND] Imports done")

        loop = asyncio.get_running_loop()

        print("⏳ [RECOMMEND] Getting engine + models")
        _, vector_store, embed_model = await loop.run_in_executor(
            None, get_chat_engine
        )

        print("🛠️ [RECOMMEND] Creating RecommendationEngine")
        rec_engine = RecommendationEngine(vector_store, embed_model)

        if payload.listing_id:
            print("🔎 [RECOMMEND] Recommending by listing_id")
            results = await loop.run_in_executor(
                None, lambda: rec_engine.recommend_by_id(payload.listing_id)
            )
        elif payload.description:
            print("🔎 [RECOMMEND] Recommending by text")
            results = await loop.run_in_executor(
                None, lambda: rec_engine.recommend_by_text(payload.description)
            )
        else:
            print("⚠️ [RECOMMEND] Empty payload")
            results = []

        print(f"✅ [RECOMMEND] Returned {len(results)} results")
        return {"recommendations": results}

    except Exception as e:
        print("❌ [RECOMMEND] Error occurred")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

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