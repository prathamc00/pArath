from fastapi import APIRouter

router = APIRouter(prefix="/image", tags=["image"])


@router.get("/ping")
def ping_image() -> dict:
    return {"message": "image route ready"}
