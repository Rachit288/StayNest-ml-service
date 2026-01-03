from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import traceback
import os
import uvicorn
import asyncio
import logging
from contextlib import asynccontextmanager
from llama_index.core import Settings

import nest_asyncio
nest_asyncio.apply()

from app import chatbot

try:
    from app.recommender import RecommendationEngine
except ImportError:
    pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan events: Code before yield runs on startup.
    Code after yield runs on shutdown.
    """
    logger.info("[MAIN] Starting up — warming up chatbot globals")
    try:
        chatbot.init_globals()
        logger.info("[MAIN] Globals ready")
    except Exception as e:
        logger.error(f"[MAIN] Startup failed: {e}")
    yield  # The application runs here
    
    # (Optional) Shutdown logic goes here
    logger.info("🛑 [MAIN] Shutting down...")

app = FastAPI(lifespan=lifespan)

class ChatRequest(BaseModel):
    message: str
    listing_id: Optional[str] = None
    user_id: Optional[str] = None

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
        ready = chatbot._index is not None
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
    message = request.message

    logger.info(f"➡️ [CHAT] Request: {request.message} | Listing: {target_listing_id} | User: {user_id}")

    try:
        chatbot.init_globals()  # idempotent

        user_message = request.message.strip()

        # Check if this is a listing-specific query
        if target_listing_id:
            # Get specific listing context
            ctx = chatbot.get_listing_context(target_listing_id)
            if not ctx:
                raise HTTPException(404, "Listing not found")
            
            # Build enhanced prompt for listing-specific questions
            full_prompt = (
                f"You are StayNest's AI Concierge. Answer questions about this specific listing concisely.\n\n"
                f"LISTING DETAILS:\n{ctx}\n\n"
                f"USER QUESTION: {user_message}\n\n"
                f"INSTRUCTIONS:\n"
                f"- Answer the question directly based on the listing details above\n"
                f"- For yes/no questions, start with Yes or No, then briefly explain\n"
                f"- Don't repeat the full listing description unless asked\n"
                f"- If the information isn't in the listing details, say so politely\n"
                f"- Keep responses brief and conversational"
            )
            
            response = await Settings.llm.acomplete(full_prompt)
            return {"response": response.text.strip()}
        
        else:
            # General search - use chat engine with retriever
            chat_engine, _, _ = chatbot.create_chat_engine(
                user_id=user_id, 
                user_message=user_message
            )
            
            # Retrieve relevant documents first
            retriever = chat_engine._retriever
            retrieved_nodes = await asyncio.get_event_loop().run_in_executor(
                None, 
                lambda: retriever.retrieve(user_message)
            )
            
            logger.info(f"📚 [CHAT] Retrieved {len(retrieved_nodes)} nodes from vector search")
            
            # Check if we got results
            if not retrieved_nodes or len(retrieved_nodes) == 0:
                return {
                    "response": (
                        "I apologize, but I couldn't find any listings matching your criteria. "
                        "Please try:\n"
                        "- Increasing your budget\n"
                        "- Reducing the number of guests\n"
                        "- Broadening your search terms\n\n"
                        "Feel free to ask me for recommendations with different preferences!"
                    )
                }
            
            # Build context from retrieved nodes
            context_parts = []
            for i, node in enumerate(retrieved_nodes[:6], 1):  # Top 6 results
                metadata = node.metadata
                listing_id = metadata.get('listing_id', 'unknown')
                price = metadata.get('price', 'N/A')
                guests = metadata.get('maxGuests', 'N/A')
                category = metadata.get('category', 'Stay')
                
                context_parts.append(
                    f"Listing {i}:\n"
                    f"ID: {listing_id}\n"
                    f"Price: ₹{price} per night\n"
                    f"Max Guests: {guests}\n"
                    f"Category: {category}\n"
                    f"Description: {node.text}\n"
                )
            
            context_snippet = "\n---\n".join(context_parts)
            
            # Build full prompt with system instructions and context
            full_prompt = (
                f"{chatbot.SYSTEM_PROMPT}\n\n"
                f"RETRIEVED LISTINGS:\n{context_snippet}\n\n"
                f"User request: {user_message}\n\n"
                f"Based on the retrieved listings above, provide recommendations in the specified format."
            )
            
            # Generate response
            response = await Settings.llm.acomplete(full_prompt)
            
            return {"response": response.text.strip()}

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[CHAT] Failed")
        if "429" in str(e) or "quota" in str(e).lower():
            raise HTTPException(429, "Rate limit reached — try again in a minute")
        raise HTTPException(500, f"Chat failed: {str(e)}")


@app.post("/recommend")
async def recommend(payload: RecommendationRequest):
    print("➡️ [RECOMMEND] Request received")

    try:
        loop = asyncio.get_running_loop()        
        
        _, vector_store, embed_model = await loop.run_in_executor(
            None, lambda: chatbot.create_chat_engine(user_id=payload.user_id)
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

        loop = asyncio.get_running_loop()

        print("⏳ [USER-REC] Loading engine")
        _, vector_store, embed_model = await loop.run_in_executor(
            None, lambda: chatbot.create_chat_engine(user_id=payload.user_id)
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
        loop = asyncio.get_running_loop()

        print("⏳ [EMBED] Getting embedding model")
        _, _, embed_model = await loop.run_in_executor(
            None, chatbot.create_chat_engine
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