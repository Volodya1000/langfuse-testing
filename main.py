import warnings

# ==========================================
# 1. БЛОК ПОДАВЛЕНИЯ ПРЕДУПРЕЖДЕНИЙ (СТАВИМ В САМОЕ НАЧАЛО)
# ==========================================
# Мы игнорируем конкретные сообщения о Deprecation от Ragas,
# так как нам НЕОБХОДИМО использовать Wrapper'ы для работы с Ollama и кастомными эмбеддингами.
warnings.filterwarnings("ignore", message=".*LangchainEmbeddingsWrapper is deprecated.*")
warnings.filterwarnings("ignore", message=".*LangchainLLMWrapper is deprecated.*")
# На случай, если текст изменится, давим все Deprecation от ragas
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas.*")

import asyncio
from datetime import datetime

# Импортируем конфиг и логгер
from config import settings
from logger_config import logger
from clients.langfuse_client import langfuse

# --- ИМПОРТЫ LANGCHAIN ---
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

# --- ИМПОРТЫ RAGAS ---
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from metrics.ragas_initializer import init_ragas_metrics, get_default_metrics
from experiment.dataset_runner import run_experiment_async


async def async_main():
    # Логируем инфо о текущем сценарии
    logger.info(f"🚀 SCENARIO: {settings.scenario_name}")
    logger.info(f"📝 Description: {settings.current.description}")
    logger.info(f"📊 Dataset: {settings.current.dataset_name}")
    logger.info(f"🤖 OpenWebUI Model: {settings.current.openwebui_model}")
    logger.info(f"⚖️  Ragas Evaluator: {settings.current.ollama_model}")

    # 1. Настройка Embeddings
    logger.info("⚙️  Loading Embeddings...")

    # Настраиваем модель через LangChain (поддержка GPU/CPU)
    lc_embed_model = HuggingFaceEmbeddings(
        model_name=settings.infra.emb_model,
        model_kwargs={'device': settings.infra.emb_device},
        encode_kwargs={'normalize_embeddings': True}
    )
    # Оборачиваем (предупреждение теперь подавлено)
    ragas_emb = LangchainEmbeddingsWrapper(embeddings=lc_embed_model)

    # 2. Настройка LLM для Оценки (Ragas -> Ollama)
    logger.info("⚙️  Connecting to Evaluation LLM...")
    ollama_llm = ChatOllama(
        model=settings.current.ollama_model,
        base_url=settings.infra.ollama_url,
        verbose=False,
        timeout=600,
        num_ctx=8192,
        # format="json" обязателен для стабильной работы метрик Ragas с Ollama
        temperature=0,
        format="json"
    )

    # Оборачиваем (предупреждение теперь подавлено)
    ragas_llm = LangchainLLMWrapper(langchain_llm=ollama_llm)

    # 3. Инициализация метрик
    metrics = get_default_metrics()
    init_ragas_metrics(metrics, ragas_llm, ragas_emb)

    # 4. Параметры эксперимента
    run_name = datetime.now().strftime(f"{settings.scenario_name}_%Y-%m-%d_%H-%M")
    system_prompt = settings.current.system_prompt

    # 5. Запуск
    await run_experiment_async(
        experiment_name=run_name,
        system_prompt=system_prompt,
        metrics=metrics,
        dataset_name=settings.current.dataset_name
    )

    # Сброс данных в Langfuse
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