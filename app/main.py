from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import traceback
import os
import uvicorn
import asyncio
import logging
from contextlib import asynccontextmanager

import nest_asyncio
nest_asyncio.apply()

from app import chatbot

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan events: Code before yield runs on startup.
    Code after yield runs on shutdown.
    """
    logger.info("🚀 [MAIN] Starting up... Initializing Chat Engine")
    try:
        # Initialize the singleton engine once on startup
        chatbot.get_chat_engine()
        logger.info("✅ [MAIN] Chat Engine ready!")
    except Exception as e:
        logger.error(f"❌ [MAIN] Startup failed: {e}")
    
    yield  # The application runs here
    
    # (Optional) Shutdown logic goes here
    logger.info("🛑 [MAIN] Shutting down...")

app = FastAPI()

class ChatRequest(BaseModel):
    message: str
    listing_id: Optional[str] = None
    user_id: str = None

class RecommendationRequest(BaseModel):
    listing_id: Optional[str] = None
    description: Optional[str] = None
    user_id: Optional[str] = None

class UserHistoryRequest(BaseModel):
    history_ids: List[str]
    user_id: Optional[str] = None
    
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
async def chat_with_ai(request: ChatRequest):    
    target_listing_id = request.listing_id
    user_id = request.user_id
    message = request.message.lower()

    logger.info(f"➡️ [CHAT] Request: {request.message} | Listing: {target_listing_id} | User: {user_id}")

    try:
        is_recommendation_intent = any(
            kw in message
            for kw in ["recommend", "suggest", "find me", "show me", "listings under", "cheaper", "better", "alternatives", "similar"]
        )
        user_message = request.message

        full_prompt = chatbot.SYSTEM_PROMPT + "\n\n"

        if target_listing_id and not is_recommendation_intent:

            context_text = chatbot.get_listing_context(target_listing_id)
            
            if not context_text:
                return {"response": "Sorry, I couldn't find that listing. Please try again or ask about general recommendations."}
            
            full_prompt += (
                f"CONTEXT: The user is asking about this specific listing:\n"
                f"\"\"\"\n{context_text}\n\"\"\"\n\n"
                f"USER QUESTION: {request.message}\n"
                f"INSTRUCTION: Answer only using the information in the CONTEXT above. "
                f"Do NOT recommend other listings. If the answer is not in the context, "
                f"politely say you don't have that information."
            )

            chat_engine = chatbot.get_listing_specific_chat()
        else:
            chat_engine, _, _ = chatbot.get_chat_engine(user_id=user_id)

            if target_listing_id and is_recommendation_intent:
                context_text = chatbot.get_listing_context(target_listing_id)
                if context_text:
                    full_prompt += (
                        f"The user is currently viewing this listing (can be used as reference):\n"
                        f"\"\"\"\n{context_text[:800]}...\n\"\"\"\n\n"
                    )

            full_prompt += user_message
        
        response = chat_engine.chat(full_prompt)
        logger.info("✅ [CHAT] Response generated")

        return {"response": str(response)}
    except Exception as e:
        logger.error(f"❌ [CHAT] Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend")
async def recommend(payload: RecommendationRequest):
    print("➡️ [RECOMMEND] Request received")

    try:
        from app import chatbot
        from app.recommender import RecommendationEngine

        loop = asyncio.get_running_loop()        
        
        _, vector_store, embed_model = await loop.run_in_executor(
            None, lambda: chatbot.get_chat_engine(user_id=payload.user_id)
        )
        engine = RecommendationEngine(vector_store, embed_model)

        if payload.listing_id:
            results = await loop.run_in_executor(
                None, lambda: engine.recommend_by_id(payload.listing_id, user_id=payload.user_id)
            )
        elif payload.description:
            results = await loop.run_in_executor(
                None, lambda: engine.recommend_by_text(payload.description, user_id=payload.user_id)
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
            None, lambda: get_chat_engine(user_id=payload.user_id)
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