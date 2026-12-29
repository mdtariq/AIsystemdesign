from langchain_huggingface import HuggingFaceEmbeddings

from app.config import Settings


def get_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    """The embedding model used everywhere in DocuMind (text → vector). Runs locally, no API key."""
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)
