import warnings
import asyncio

warnings.filterwarnings("ignore", message=".*LangchainEmbeddingsWrapper is deprecated.*")
warnings.filterwarnings("ignore", message=".*LangchainLLMWrapper is deprecated.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas.*")

# Импорты проекта
from config import settings  # Убедитесь, что config.py лежит рядом
from logger_config import logger
from clients.langfuse_client import langfuse

# Langchain & Ragas
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from metrics.ragas_initializer import init_ragas_metrics, get_default_metrics
from experiment.dataset_runner import run_experiment_async


async def async_main():
    # Генерируем имя запуска один раз через логику в конфиге
    run_name = settings.generated_run_name

    logger.info(f"🚀 STARTING RUN: {run_name}")
    logger.info(f"📝 Description: {settings.current.description}")
    logger.info(f"🤖 OpenWebUI Model: {settings.current.openwebui_model}")

    # 1. Настройка Embeddings
    logger.info("⚙️  Loading Embeddings...")
    lc_embed_model = HuggingFaceEmbeddings(
        model_name=settings.infra.emb_model,
        model_kwargs={'device': settings.infra.emb_device},
        encode_kwargs={'normalize_embeddings': True}
    )
    ragas_emb = LangchainEmbeddingsWrapper(embeddings=lc_embed_model)

    # 2. Настройка LLM для Оценки (Ragas)
    logger.info(f"⚙️  Connecting to Evaluation LLM ({settings.current.ollama_model})...")
    ollama_llm = ChatOllama(
        model=settings.current.ollama_model,
        base_url=settings.infra.ollama_url,
        verbose=False,
        timeout=600,
        num_ctx=8192,
        temperature=0,
        format="json"
    )
    ragas_llm = LangchainLLMWrapper(langchain_llm=ollama_llm)

    # 3. Инициализация метрик
    metrics = get_default_metrics()
    init_ragas_metrics(metrics, ragas_llm, ragas_emb)

    # 4. Запуск эксперимента
    # System prompt и датасет берутся из текущего сценария
    await run_experiment_async(
        experiment_name=run_name,
        system_prompt=settings.current.system_prompt,
        metrics=metrics,
        dataset_name=settings.current.dataset_name
    )

    logger.info("💾 Flushing Langfuse...")
    langfuse.flush()
    logger.info("🏁 Done!")


def main():
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        logger.info("⛔ Скрипт остановлен пользователем (Ctrl+C)")
    except Exception as e:
        logger.exception(f"❌ Критическая ошибка при запуске: {e}")


if __name__ == "__main__":
    main()