import asyncio
from datetime import datetime
from config import OLLAMA_MODEL,EMB_MODEL,DATASET_NAME,EMB_DEVICE
from clients.frida_embeddings import FRIDAEmbeddingsLC
from clients.ollama_client import LangchainLikeOllama
from metrics.ragas_initializer import init_ragas_metrics, get_default_metrics
from ragas.llms import LangchainLLMWrapper
from experiment.dataset_runner import run_experiment_async
from clients.langfuse_client import langfuse


# Libraries to customize ragas critic model.
from ragas.llms import LangchainLLMWrapper
from langchain_ollama import ChatOllama
from ragas.llms.base import llm_factory

# Libraries to customize ragas embedding model.
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper

async def main():
    #embeddings = FRIDAEmbeddingsLC(FRIDA_MODEL, FRIDA_DEVICE)
    #llm_adapter = LangchainLikeOllama(OLLAMA_API_KEY, OLLAMA_CLOUD_MODEL)
    #evaluator_llm = LangchainLLMWrapper(langchain_llm=llm_adapter)

    ollama_llm = ChatOllama(model=OLLAMA_MODEL)
    ragas_llm = LangchainLLMWrapper(langchain_llm=ollama_llm)

    model_kwargs = {'device': EMB_DEVICE}  
    encode_kwargs = {'normalize_embeddings': True}

    lc_embed_model = HuggingFaceEmbeddings(
        model_name=EMB_MODEL,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    ragas_emb = LangchainEmbeddingsWrapper(embeddings=lc_embed_model)


    metrics = get_default_metrics()
    #init_ragas_metrics(metrics, evaluator_llm, embeddings)
    init_ragas_metrics(metrics, ragas_llm, ragas_emb)

    system_prompt = "Ответь кратко на основании материалов."
    run_name = datetime.now().strftime("run_%Y-%m-%d_%H-%M")
    await run_experiment_async(run_name, system_prompt, metrics, DATASET_NAME, max_workers=1)
    langfuse.flush()

if __name__ == "__main__":
    asyncio.run(main())
