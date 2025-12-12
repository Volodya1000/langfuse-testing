import asyncio
import warnings
import sys

from dotenv import load_dotenv

from settings.logger_config import logger

# --- Подавление предупреждений Ragas/Langchain ---
warnings.filterwarnings("ignore", message=".*LangchainEmbeddingsWrapper is deprecated.*")
warnings.filterwarnings("ignore", message=".*LangchainLLMWrapper is deprecated.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Импорты проекта
from settings import settings
from clients.langfuse_client import langfuse

# Импорты библиотек
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# Импорты метрик и эксперимента
from metrics.ragas_initializer import init_ragas_metrics, get_default_metrics
from experiment.dataset_runner import run_experiment_async


async def async_main():
    # 1. Настройка сценария
    # Указываем имя сценария из SCENARIO_REGISTRY
    target_scenario = "weaviate_local" #"weaviate_cloud"  # или "weaviate_local"
    settings.set_scenario(target_scenario)

    run_name = settings.generated_run_name
    scenario = settings.current

    logger.info(f"🚀 STARTING RUN: {run_name}")
    logger.info(f"📝 Description:  {scenario.description}")
    logger.info(f"🤖 Target Model: {scenario.openwebui_model}")
    logger.info(f"📊 Dataset:      {scenario.dataset_name}")

    # 2. Настройка Embeddings (HuggingFace)
    logger.info(f"⚙️  Loading Embeddings ({settings.infra.emb_model})...")
    lc_embed_model = HuggingFaceEmbeddings(
        model_name=settings.infra.emb_model,
        model_kwargs={'device': settings.infra.emb_device},
        encode_kwargs={'normalize_embeddings': True}
    )
    ragas_emb = LangchainEmbeddingsWrapper(embeddings=lc_embed_model)

    # 3. Настройка LLM для Ragas (Ollama Unified)
    # ЛОГИКА ВЫБОРА КОНФИГУРАЦИИ:

    # А. URL: Если сценарий задает свой URL, берем его. Иначе берем из настроек инфраструктуры.
    effective_ollama_url = scenario.ollama_url if scenario.ollama_url else settings.infra.ollama_url

    # Б. Headers: Если есть API ключ в настройках, формируем заголовки.
    # LangchainOllama позволяет передавать headers.
    ollama_headers = {}
    if settings.infra.ollama_api_key:
        ollama_headers["Authorization"] = f"Bearer {settings.infra.ollama_api_key}"
        logger.info("🔐 Detected OLLAMA_API_KEY, injecting Authorization header.")

    logger.info(f"⚙️  Connecting to Evaluator LLM ({scenario.ollama_model}) at {effective_ollama_url}...")

    ollama_llm = ChatOllama(
        model=scenario.ollama_model,
        base_url=effective_ollama_url,
        headers=ollama_headers,  # Передаем заголовки (пустые или с токеном)

        verbose=False,
        timeout=600,
        num_ctx=8192,
        temperature=0,
        format="json"
    )
    ragas_llm = LangchainLLMWrapper(langchain_llm=ollama_llm)

    # 4. Инициализация метрик
    metrics = get_default_metrics()
    init_ragas_metrics(metrics, ragas_llm, ragas_emb)

    # 5. Запуск эксперимента
    try:
        await run_experiment_async(
            experiment_name=run_name,
            system_prompt=scenario.system_prompt,
            metrics=metrics,
            dataset_name=scenario.dataset_name
        )
        logger.info("✅ Эксперимент завершен успешно")

    except Exception as e:
        logger.error(f"⚠️ Ошибка во время выполнения эксперимента: {e}")
        raise e

    finally:
        logger.info("💾 Сохранение данных в Langfuse (Flush & Shutdown)...")
        try:
            langfuse.shutdown()
            logger.info("🏁 Langfuse worker остановлен корректно.")
        except Exception as e:
            logger.error(f"❌ Ошибка при отправке данных в Langfuse: {e}")


def main():
    try:
        asyncio.run(async_main())

    except ValueError as ve:
        logger.error(f"⚙️ Ошибка настройки: {str(ve)}")

    except KeyboardInterrupt:
        logger.warning("\n⛔ Скрипт остановлен пользователем (Ctrl+C)")
        try:
            langfuse.flush()
        except:
            pass
        sys.exit(0)

    except Exception as e:
        logger.exception(f"❌ Критическая ошибка программы: {e}")
        sys.exit(1)


if __name__ == "__main__":
    load_dotenv()
    main()