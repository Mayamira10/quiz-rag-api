from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = ""
   #new
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.3
    max_context_chars: int = 14000      # ≈ 4000 tokens de cours envoyés au LLM
    max_generation_attempts: int = 4
    min_doc_chars: int = 1500 
   
    #new
    groq_api_key: str = ""

    embedding_model: str = "intfloat/multilingual-e5-small"
    chroma_dir: str = "data/vectorstore"
    raw_data_dir: str = "data/raw"

    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_k: int = 20 #
    rerank_top_n: int = 6
    questions_per_chapter: int = 10
    
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    use_reranker: bool = True
    
    min_rerank_score: float = 0.0
    max_vector_distance: float = 0.17
    
    judge_model: str = "openai/gpt-oss-20b"
    benchmark_dir: str = "data/benchmark"

settings = Settings()
NO_ANSWER_MESSAGE = "Je ne trouve pas cette information dans les documents fournis."