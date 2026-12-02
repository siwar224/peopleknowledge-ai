"""Entry point of the PeopleKnowledge API.

Start it from the project root:
    python -m uvicorn peopleknowledge.api.main:app --port 8000
then open http://localhost:8000 for the employee assistant and
http://localhost:8000/dashboard for the evaluation dashboard.
Set RAG_MODE=integration before startup to serve only the HR integration and health routes.
"""

from pathlib import Path

from fastapi import APIRouter, FastAPI
from fastapi.responses import FileResponse

from ..config import get_settings
from .answer import router as answer_router
from .history import router as history_router
from .hr_answer import router as hr_answer_router
from .hr_route import router as hr_route_router
from .search import router as search_router

STATIC_DIR = Path(__file__).parent / "static"
demo_pages = APIRouter(include_in_schema=False)


def health_check() -> dict[str, str]:
    """Check that the API responds."""

    return {"status": "ok"}


@demo_pages.get("/")
def assistant_page() -> FileResponse:
    """Employee page: ask a question, read the answer and its documents."""

    return FileResponse(STATIC_DIR / "assistant.html", media_type="text/html")


@demo_pages.get("/pipeline")
def pipeline_page() -> FileResponse:
    """Live pipeline view: every step of one answer, its model, duration and findings."""

    return FileResponse(STATIC_DIR / "pipeline.html", media_type="text/html")


@demo_pages.get("/dashboard")
def dashboard_page() -> FileResponse:
    """Evaluation dashboard: every gold question and every saved answer."""

    return FileResponse(STATIC_DIR / "dashboard.html", media_type="text/html")


def create_app() -> FastAPI:
    integration = get_settings().rag_mode == "integration"
    application = FastAPI(
        title="PeopleKnowledge API",
        version="0.1.0",
        docs_url=None if integration else "/docs",
        redoc_url=None if integration else "/redoc",
        openapi_url=None if integration else "/openapi.json",
    )
    application.add_api_route("/health", health_check, methods=["GET"], tags=["system"])
    application.include_router(hr_answer_router)
    application.include_router(hr_route_router)
    if not integration:
        application.include_router(demo_pages)
        application.include_router(search_router)
        application.include_router(answer_router)
        application.include_router(history_router)
    return application


app = create_app()
