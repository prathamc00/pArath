from fastapi import APIRouter

router = APIRouter(prefix="/video", tags=["video"])


@router.get("/ping")
def ping_video() -> dict:
    return {"message": "video route ready"}
