from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = ""
    llm_model: str = ""
    groq_api_key: str = ""

    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    chroma_dir: str = "data/vectorstore"
    raw_data_dir: str = "data/raw"

    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_k: int = 20
    rerank_top_n: int = 6
    questions_per_chapter: int = 10


settings = Settings()