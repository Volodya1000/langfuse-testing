
import asyncio
from datetime import datetime

from config import OLLAMA_MODEL, EMB_MODEL, DATASET_NAME, EMB_DEVICE, OLLAMA_URL
from clients.langfuse_client import langfuse

from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings, OllamaEmbeddings
from ragas.llms import LangchainLLMWrapper
from metrics.ragas_initializer import init_ragas_metrics, get_default_metrics
from experiment.dataset_runner import run_experiment
from utils.test_ollama import test_ollama
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.embeddings.base import embedding_factory
from ragas.embeddings import LiteLLMEmbeddings

def main():
    #ragas_emb = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=OLLAMA_MODEL))
    #ragas_emb = OllamaAsyncAdapter(model=OLLAMA_MODEL, base_url=OLLAMA_URL)

    model_kwargs = {'device': EMB_DEVICE}
    encode_kwargs = {'normalize_embeddings': True}
    lc_embed_model = HuggingFaceEmbeddings(
        model_name=EMB_MODEL,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    ragas_emb = LangchainEmbeddingsWrapper(embeddings=lc_embed_model)

    #ragas_emb = LangchainEmbeddingsWrapper(embedder=AsyncOllamaWrapper(OllamaEmbeddings(model=OLLAMA_MODEL)))

    ollama_llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        verbose=False,
        timeout=600,
        num_ctx=8192,
        disable_streaming=False
    )
    
    #asyncio.run(test_ollama(ollama_llm))
    
    ragas_llm = LangchainLLMWrapper(langchain_llm=ollama_llm)

  
    metrics = get_default_metrics()
    init_ragas_metrics(metrics, ragas_llm, ragas_emb)


    # Основной эксперимент
    system_prompt ="""
    Отвечай только фактом из текста, максимально кратко (1–5 слов или одно короткое предложение).
Никаких пояснений, рассуждений, перефразирования или лишних слов.
Формулировка ответа должна точно совпадать с документом."""

    run_name = datetime.now().strftime("run_%Y-%m-%d_%H-%M")
    run_experiment(run_name, system_prompt, metrics, DATASET_NAME)

    # Завершение трассировки
    langfuse.flush()


if __name__ == "__main__":
    main()
