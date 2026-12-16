from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.database import load_index
from app.api.api import router as api_router
from app.engine.embedding import get_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load heavy resources once at startup instead of on the first request.
    get_model()
    load_index()
    yield


app = FastAPI(
    title="Khmer Document Retrieval API",
    description="An API for retrieving Khmer documents based on user queries.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(api_router)


@app.get("/health")
async def read_health():
    return {"status": "healthy"}


# Vue build output: run `npm run build` in app/web.
STATIC_DIR = Path(__file__).parent / "web" / "dist"

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR, html=True), name="static")

@app.get("/", include_in_schema=False)
async def index():
    # Redirect so the page's relative style.css/app.js resolve under /static/.
    return RedirectResponse("/static/")
