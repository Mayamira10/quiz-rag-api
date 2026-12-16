from functools import lru_cache

from langchain_chroma import Chroma

from app.config import settings

COLLECTION = "courses"


@lru_cache
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings  # import lourd, fait au 1er usage

    class E5Embeddings(HuggingFaceEmbeddings):
        def embed_documents(self, texts):
            return super().embed_documents([f"passage: {t}" for t in texts])

        def embed_query(self, text):
            return super().embed_query(f"query: {text}")

    return E5Embeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(with_embeddings: bool = True) -> Chroma:
    """with_embeddings=False : lecture des métadonnées sans charger le modèle d'embedding."""
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings() if with_embeddings else None,
        persist_directory=settings.chroma_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )