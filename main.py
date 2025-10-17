import asyncio
from datetime import datetime
from config import OLLAMA_MODEL, EMB_MODEL, DATASET_NAME, EMB_DEVICE, OLLAMA_URL
from clients.langfuse_client import langfuse
from logger_config import get_logger

from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings, OllamaEmbeddings
from ragas.llms import LangchainLLMWrapper
from metrics.ragas_initializer import init_ragas_metrics, get_default_metrics
from experiment.dataset_runner import run_experiment

logger = get_logger(__name__)

async def test_ollama():
    """Простейший тестовый запрос к Ollama LLM."""
    try:
        ollama_llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_URL, verbose=False, timeout=600)
        # Асинхронный вызов LLM
        response = await ollama_llm.ainvoke("Почему небо голубое?")
        logger.info("Тестовый ответ Ollama LLM: %s", response)
    except Exception as e:
        logger.error("Ошибка при тесте Ollama LLM: %s", e)


def main():
    # Настройка embedding
    model_kwargs = {'device': EMB_DEVICE}  
    encode_kwargs = {'normalize_embeddings': True}
    lc_embed_model = HuggingFaceEmbeddings(
        model_name=EMB_MODEL,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    # Можно использовать OllamaEmbeddings, если нужно
    ragas_emb = OllamaEmbeddings(model=OLLAMA_MODEL)

    # Настройка LLM
    ollama_llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_URL,
        verbose=False,
        timeout=600,
        num_ctx=8192,
        disable_streaming=False
    )
    ragas_llm = LangchainLLMWrapper(langchain_llm=ollama_llm)

    # Настройка метрик
    metrics = get_default_metrics()
    init_ragas_metrics(metrics, ragas_llm, ragas_emb)

    

    # Основной эксперимент
    system_prompt = "Ответь кратко на основании материалов."
    run_name = datetime.now().strftime("run_%Y-%m-%d_%H-%M")
    run_experiment(run_name, system_prompt, metrics, DATASET_NAME)

    # Завершение трассировки
    langfuse.flush()


if __name__ == "__main__":
    main()
