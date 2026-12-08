import os
from math import ceil

import httpx

from settings import Settings


def get_default_metrics():
    from ragas.metrics import (
        AnswerCorrectness,
        AnswerRelevancy,
        AnswerSimilarity,
        ContextPrecision,
        ContextRecall,
        FactualCorrectness,
        Faithfulness,
    )

    classes = (ContextPrecision, ContextRecall, Faithfulness, AnswerSimilarity, FactualCorrectness,
               AnswerCorrectness, AnswerRelevancy)
    return {metric.__name__: metric() for metric in classes}


def build_metrics(settings: Settings, http: httpx.AsyncClient):
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_openai import ChatOpenAI
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics.base import MetricWithEmbeddings, MetricWithLLM
    from ragas.run_config import RunConfig

    lc_llm = ChatOpenAI(
        model=settings.judge_model,
        base_url=str(settings.judge_base_url),
        api_key=settings.judge_api_key.get_secret_value() or "unused",
        temperature=0,
        max_tokens=settings.judge_max_tokens,
        timeout=settings.metric_timeout_seconds,
        max_retries=0,
        use_responses_api=False,
        extra_body=settings.judge_extra_body_json,
        http_async_client=http,
    )
    # Requests for multiple candidate questions use independent completions. The wrapper
    # never mutates the shared ChatOpenAI instance's temperature or choice count.
    judge = LangchainLLMWrapper(langchain_llm=lc_llm, bypass_temperature=True, bypass_n=True)
    model_kwargs = {"device": settings.emb_device}
    if settings.emb_revision:
        model_kwargs["revision"] = settings.emb_revision
    embeddings = LangchainEmbeddingsWrapper(embeddings=HuggingFaceEmbeddings(
        model_name=settings.emb_model,
        model_kwargs=model_kwargs,
        encode_kwargs={"normalize_embeddings": True},
    ))

    run_config = RunConfig(timeout=ceil(settings.metric_timeout_seconds), max_retries=2)
    metrics = get_default_metrics()
    for metric in metrics.values():
        if isinstance(metric, MetricWithLLM):
            metric.llm = judge
        if isinstance(metric, MetricWithEmbeddings):
            metric.embeddings = embeddings
        metric.init(run_config)
    return metrics
