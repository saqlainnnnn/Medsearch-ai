from fastapi import APIRouter

from app.api.documents import router as documents_router
from app.api.query import router as query_router
from app.api.routes import router as base_router

api_router = APIRouter()

api_router.include_router(base_router)
api_router.include_router(query_router)
api_router.include_router(documents_router)
