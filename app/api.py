from functools import lru_cache

from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.models import ChatRequest, ChatResponse
from app.services.rag import RAGService

router = APIRouter(prefix="/api")


@lru_cache
def get_rag() -> RAGService:
    return RAGService(get_settings())


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        return get_rag().answer(request.question, request.history, request.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="The assistant could not complete the request. Check server logs.",
        ) from exc
