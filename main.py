import os
import uvicorn
from fastapi import FastAPI

from app.api.endpoints import router as api_router

app = FastAPI(
    title="magicpin Vera AI Bot",
    description="Hybrid deterministic + LLM candidate bot for the magicpin Vera AI Challenge.",
    version="2.0.0",
)

app.include_router(api_router)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    reload_enabled = os.environ.get("DEV_RELOAD", "false").lower() == "true"
    uvicorn.run("main:app", host=host, port=port, reload=reload_enabled)
