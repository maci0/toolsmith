import requests
from fastapi import FastAPI
from .retry import with_retry

app = FastAPI()

@app.get("/weather/{city}")
def weather(city: str):
    return with_retry(lambda: requests.get(f"https://api.example.com/wx/{city}").json())

@app.get("/health")
def health():
    return {"ok": True}
