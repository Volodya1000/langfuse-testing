
from langchain_community.chat_models import ChatOllama
from settings.logger_config import logger

async def test_ollama(ollama_llm: ChatOllama):
    """Проверка работоспособности Ollama перед запуском тестов."""
    try:
        response = await ollama_llm.ainvoke("Почему небо голубое?")
        
        text = response.content
        
        # Проверяем, что ответ не пустой
        if not text.strip():
            logger.warning("Ollama вернула пустой ответ!")
            return
        
        logger.info("Получен успешно ответ от ollama")
        # Ограничиваем длину ответа
        max_len = 100
        short_text = text[:max_len] + ("..." if len(text) > max_len else "")
        
        # Логируем в debug
        logger.debug("Тестовый ответ Ollama LLM : %s", short_text)
        
    except Exception as e:
        logger.error("Ошибка при тесте Ollama LLM: %s", e)
