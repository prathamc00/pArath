from fastapi import FastAPI

app = FastAPI(title="Deepfake Detection API")


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok"}
