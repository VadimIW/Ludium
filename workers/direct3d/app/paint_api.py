"""Standalone CPU entry point for the same durable paint routes as the geometry worker."""

from fastapi import FastAPI

from .paint_sessions import router

app = FastAPI(title="Ludium mesh painting")
app.include_router(router)


@app.get("/health")
def health():
    return {"status": "ok", "device": "cpu"}
