from fastapi import FastAPI
from app.api import chat

app = FastAPI(title="Fitness Agent - Local")

app.include_router(chat.router, prefix="/api")
