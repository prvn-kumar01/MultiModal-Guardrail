import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    groq_api_key: str = ""
    gemini_api_key: str = ""
    langchain_api_key: str = ""
    langchain_tracing_v2: str = "true"
    langchain_project: str = "multimodel-guardrail"
    chroma_persist_dir: str = "./chroma_db"
    max_window_size: int = 5

    # Model Configuration
    gemini_vision_model: str = "gemini-3.5-flash-lite"
    groq_text_model: str = "openai/gpt-oss-120b"

    # Scoring Weights (must sum to 1.0)
    spatial_weight: float = 0.4
    temporal_weight: float = 0.6
    combined_threshold: float = 0.7
    veto_threshold: float = 0.5
    max_history_items: int = 200

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()

# Export LangSmith env vars so LangChain/LangSmith can pick them up
os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
os.environ["LANGCHAIN_TRACING_V2"] = settings.langchain_tracing_v2
os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
