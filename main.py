
import asyncio
from datetime import datetime
from config import OLLAMA_MODEL, EMB_MODEL, DATASET_NAME, EMB_DEVICE, OLLAMA_URL
from clients.langfuse_client import langfuse
from logger_config import logger

from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings, OllamaEmbeddings
from ragas.llms import LangchainLLMWrapper
from metrics.ragas_initializer import init_ragas_metrics, get_default_metrics
from experiment.dataset_runner import run_experiment
from utils.test_ollama import test_ollama


def main():
    ragas_emb = OllamaEmbeddings(model=OLLAMA_MODEL)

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
    system_prompt = "Ответь кратко на основании материалов."
    run_name = datetime.now().strftime("run_%Y-%m-%d_%H-%M")
    run_experiment(run_name, system_prompt, metrics, DATASET_NAME)

    # Завершение трассировки
    langfuse.flush()


if __name__ == "__main__":
    main()
