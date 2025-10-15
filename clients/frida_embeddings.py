from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer

class FRIDAEmbeddingsLC(Embeddings):
    def __init__(self, model_name: str, device: str = "cpu"):
        self.model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text):
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()
