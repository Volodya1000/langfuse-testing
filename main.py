import asyncio
import warnings
import sys

from settings.logger_config import logger

# --- Подавление предупреждений Ragas/Langchain ---
# Ragas и Langchain часто выводят предупреждения о депрекации, которые засоряют логи
warnings.filterwarnings("ignore", message=".*LangchainEmbeddingsWrapper is deprecated.*")
warnings.filterwarnings("ignore", message=".*LangchainLLMWrapper is deprecated.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Импорты проекта
from settings import settings
from clients.langfuse_client import langfuse  # Ваш настроенный клиент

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
    # ВАЖНО: Убедитесь, что сценарий 'weaviate' существует в settings/scenarios.py
    settings.set_scenario("weaviate")  # <--- МЕНЯТЬ СЦЕНАРИЙ ТУТ

    run_name = settings.generated_run_name
    scenario = settings.current

    logger.info(f"🚀 STARTING RUN: {run_name}")
    logger.info(f"📝 Description:  {scenario.description}")
    logger.info(f"🤖 Model:        {scenario.openwebui_model}")
    logger.info(f"📊 Dataset:      {scenario.dataset_name}")

    # 2. Настройка Embeddings (HuggingFace)
    logger.info(f"⚙️  Loading Embeddings ({settings.infra.emb_model})...")
    lc_embed_model = HuggingFaceEmbeddings(
        model_name=settings.infra.emb_model,
        model_kwargs={'device': settings.infra.emb_device},
        encode_kwargs={'normalize_embeddings': True}
    )
    ragas_emb = LangchainEmbeddingsWrapper(embeddings=lc_embed_model)

    # 3. Настройка LLM для Ragas (Ollama)
    logger.info(f"⚙️  Connecting to Evaluator LLM ({scenario.ollama_model})...")
    ollama_llm = ChatOllama(
        model=scenario.ollama_model,
        base_url=settings.infra.ollama_url,
        verbose=False,
        timeout=600,  # Увеличенный тайм-аут для тяжелых моделей
        num_ctx=8192,  # Контекстное окно
        temperature=0,  # Температура 0 для стабильности оценок
        format="json"
    )
    ragas_llm = LangchainLLMWrapper(langchain_llm=ollama_llm)

    # 4. Инициализация метрик
    metrics = get_default_metrics()
    init_ragas_metrics(metrics, ragas_llm, ragas_emb)

    # 5. Запуск эксперимента с гарантированной отправкой логов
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
        # Мы пробрасываем ошибку дальше, чтобы main() знал о провале,
        # но сначала сработает блок finally
        raise e

    finally:
        # Этот блок выполнится ВСЕГДА: при успехе, ошибке или выходе
        logger.info("💾 Сохранение данных в Langfuse (Flush & Shutdown)...")
        try:
            # shutdown() делает flush() и ждет завершения фоновых потоков
            langfuse.shutdown()
            logger.info("🏁 Langfuse worker остановлен корректно.")
        except Exception as e:
            logger.error(f"❌ Ошибка при отправке данных в Langfuse: {e}")


def main():
    try:
        asyncio.run(async_main())

    except ValueError as ve:
        # Ошибки конфигурации (например, неверный сценарий)
        logger.error(f"⚙️ Ошибка настройки: {str(ve)}")

    except KeyboardInterrupt:
        logger.warning("\n⛔ Скрипт остановлен пользователем (Ctrl+C)")
        logger.info("Попытка экстренной отправки данных...")
        try:
            langfuse.flush()
        except:
            pass
        sys.exit(0)

    except Exception as e:
        # Ловим любые другие непредвиденные ошибки
        logger.exception(f"❌ Критическая ошибка программы: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()