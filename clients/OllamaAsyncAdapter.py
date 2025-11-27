import numpy as np
from typing import List

from langchain_ollama import OllamaEmbeddings
from ollama import AsyncClient

class OllamaAsyncAdapter:
    def __init__(self, model: OllamaEmbeddings):
        self.model = model

    async def embed_text(self, text):
        return await asyncio.to_thread(self.model.embed_query, text)

    async def embed_texts(self, texts):
        return await asyncio.to_thread(self.model.embed_documents, texts)

    async def embed_query(self, text):
        return await self.embed_text(text)

    async def embed_documents(self, texts):
        return await self.embed_texts(texts)