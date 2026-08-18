from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Deepfake Detection"
    debug: bool = True
    MAX_IMAGE_MB: int = 10
    MAX_VIDEO_MB: int = 200


settings = Settings()
