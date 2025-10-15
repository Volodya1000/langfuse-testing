import asyncio
from datetime import datetime
from config import *
from logger_config import logger
from clients.frida_embeddings import FRIDAEmbeddingsLC
from clients.ollama_client import LangchainLikeOllama
from metrics.ragas_initializer import init_ragas_metrics, get_default_metrics
from ragas.llms import LangchainLLMWrapper
from experiment.dataset_runner import run_experiment_async
from clients.langfuse_client import langfuse

async def main():
    embeddings = FRIDAEmbeddingsLC(FRIDA_MODEL, FRIDA_DEVICE)
    llm_adapter = LangchainLikeOllama(OLLAMA_API_KEY, OLLAMA_CLOUD_MODEL)
    evaluator_llm = LangchainLLMWrapper(langchain_llm=llm_adapter)

    metrics = get_default_metrics()
    init_ragas_metrics(metrics, evaluator_llm, embeddings)

    system_prompt = "Ответь кратко на основании материалов."
    run_name = datetime.now().strftime("run_%Y-%m-%d_%H-%M")
    await run_experiment_async(run_name, system_prompt, metrics, DATASET_NAME, max_workers=1)
    langfuse.flush()

if __name__ == "__main__":
    asyncio.run(main())
