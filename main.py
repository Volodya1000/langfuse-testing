import asyncio
import warnings

# --- Подавление предупреждений Ragas/Langchain ---
warnings.filterwarnings("ignore", message=".*LangchainEmbeddingsWrapper is deprecated.*")
warnings.filterwarnings("ignore", message=".*LangchainLLMWrapper is deprecated.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)

from settings import settings
from settings.logger_config import logger

from clients.langfuse_client import langfuse
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from metrics.ragas_initializer import init_ragas_metrics, get_default_metrics
from experiment.dataset_runner import run_experiment_async


async def async_main():
    settings.set_scenario("weaviate")  # <--- МЕНЯТЬ СЦЕНАРИЙ ТУТ

    # Генерируем красивое имя автоматически: Дата__Модель__Описание
    run_name = settings.generated_run_name
    scenario = settings.current

    logger.info(f"🚀 STARTING RUN: {run_name}")
    logger.info(f"📝 Description:  {scenario.description}")
    logger.info(f"🤖 Model:        {scenario.openwebui_model}")
    logger.info(f"📊 Dataset:      {scenario.dataset_name}")

    # 1. Настройка Embeddings
    logger.info(f"⚙️  Loading Embeddings ({settings.infra.emb_model})...")
    lc_embed_model = HuggingFaceEmbeddings(
        model_name=settings.infra.emb_model,
        model_kwargs={'device': settings.infra.emb_device},
        encode_kwargs={'normalize_embeddings': True}
    )
    ragas_emb = LangchainEmbeddingsWrapper(embeddings=lc_embed_model)

    # 2. Настройка LLM для Ragas (Ollama)
    logger.info(f"⚙️  Connecting to Evaluator LLM ({scenario.ollama_model})...")
    ollama_llm = ChatOllama(
        model=scenario.ollama_model,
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
    await run_experiment_async(
        experiment_name=run_name,
        system_prompt=scenario.system_prompt,
        metrics=metrics,
        dataset_name=scenario.dataset_name
    )

    logger.info("💾 Flushing Langfuse...")
    langfuse.flush()
    logger.info("🏁 Done!")


def main():
    try:
        asyncio.run(async_main())
    except ValueError as ve:
        logger.error(str(ve))
    except KeyboardInterrupt:
        logger.warning("⛔ Скрипт остановлен пользователем (Ctrl+C)")
    except Exception as e:
        logger.exception(f"❌ Критическая ошибка: {e}")


if __name__ == "__main__":
    main()