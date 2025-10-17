import os
import json
import logging
import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime

import requests
from dotenv import load_dotenv

from langfuse import get_client, observe
from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer

# ---- RAGAS imports ----
from ragas import SingleTurnSample
from ragas.run_config import RunConfig
from ragas.metrics.base import MetricWithLLM, MetricWithEmbeddings
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall
)
from ragas.metrics._factual_correctness import FactualCorrectness

from ragas.llms import LangchainLLMWrapper
from langchain_ollama import ChatOllama

# ============ Load .env ============
load_dotenv()

# ============ Logging ============
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ============ Langfuse (конфиг через .env) ============
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST")

if not (LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY and LANGFUSE_HOST):
    logger.error("Не найдены переменные LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST в окружении.")
    raise SystemExit(1)

os.environ.setdefault("LANGFUSE_PUBLIC_KEY", LANGFUSE_PUBLIC_KEY)
os.environ.setdefault("LANGFUSE_SECRET_KEY", LANGFUSE_SECRET_KEY)
os.environ.setdefault("LANGFUSE_HOST", LANGFUSE_HOST)
# отключаем прокси для локальных вызовов
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)

langfuse = get_client()
if not langfuse.auth_check():
    logger.error("Langfuse auth failed. Проверьте переменные окружения LANGFUSE_*.")
    raise SystemExit(1)
logger.info("Langfuse authenticated")

DATASET_NAME = os.getenv("DATASET_NAME", "beltehosmotr_anticorruption_policy")

# ============ OpenWebUI config (через .env) ============
OPENWEBUI_URL = os.getenv("OPENWEBUI_URL", "http://192.168.201.9:3003/api/chat/completions")
OPENWEBUI_MODEL = os.getenv("OPENWEBUI_MODEL", "gtotestmodel")
OPENWEBUI_TOKEN = os.getenv("OPENWEBUI_TOKEN")

if not OPENWEBUI_TOKEN:
    logger.error("OPENWEBUI_TOKEN не задан в .env")
    raise SystemExit(1)

proxies = {"http": None, "https": None}

# ============ Embeddings (FRIDA) ============
class FRIDAEmbeddingsLC(Embeddings):
    """
    Embeddings-класс для модели FRIDA, совместимый с LangChain / ragas.
    """
    def __init__(self, model_name: str = "ai-forever/FRIDA", device: str = "cpu"):
        self.model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Создаёт эмбеддинги для списка текстов (для документов)"""
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        """Создаёт эмбеддинг для одного текста (для запроса)"""
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()

# создаём генератор эмбеддингов
#generator_embeddings = FRIDAEmbeddingsLC(model_name=os.getenv("FRIDA_MODEL", "ai-forever/FRIDA"), device=os.getenv("FRIDA_DEVICE", "cpu"))
from langchain_community.embeddings import HuggingFaceEmbeddings, OllamaEmbeddings
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-r1:8b")
generator_embeddings = OllamaEmbeddings(model=OLLAMA_MODEL)
# ============ Helper utilities ============

def safe_top_level_info(obj: Any, max_preview_chars: int = 200) -> str:
    try:
        if isinstance(obj, dict):
            keys = list(obj.keys())
            return f"dict(keys={keys})"
        if isinstance(obj, list):
            return f"list(len={len(obj)}, first_item_preview={safe_top_level_info(obj[0]) if obj else 'empty'})"
        s = str(obj)
        return (s[:max_preview_chars] + "...") if len(s) > max_preview_chars else s
    except Exception:
        return "unserializable_object"


def log_unexpected_structure(context: str, obj: Any):
    logger.error("Unexpected structure for %s — top info: %s", context, safe_top_level_info(obj))
    logger.debug("Full content preview for %s: %s", context, (json.dumps(obj, ensure_ascii=False)[:1000] + "...") if not isinstance(obj, (bytes, bytearray)) else "<bytes>")

# ============ OpenWebUI caller ============

def call_openwebui(question: str, system_prompt: str) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {OPENWEBUI_TOKEN}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": OPENWEBUI_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
    }
    try:
        r = requests.post(OPENWEBUI_URL, headers=headers, json=payload, proxies=proxies, timeout=1000)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logger.exception("Ошибка при вызове OpenWebUI: %s", e)
        raise

@observe()
def run_my_custom_llm_app(input_data: Dict[str, Any], system_prompt: str) -> Dict[str, Any]:
    try:
        question = input_data["question"]
    except Exception:
        log_unexpected_structure("item.input", input_data)
        raise RuntimeError("item.input не имеет ожидаемой структуры: ожидается dict с ключом 'question'")

    logger.info("→ Запрос к OpenWebUI: %s", question)
    data = call_openwebui(question, system_prompt)

    try:
        completion = data["choices"][0]["message"]["content"].strip()
    except Exception:
        log_unexpected_structure("openwebui_response", data)
        raise RuntimeError("OpenWebUI response не имеет ожидаемой структуры: ожидается choices[0]['message']['content']")

    langfuse.update_current_trace(input=input_data, output=completion)
    logger.info("← Ответ OpenWebUI (текст): %s", completion)
    return {"full": data, "text": completion}

# ---- извлечение retrieved_contexts (строгое) ----

def extract_retrieved_contexts(openwebui_json: Dict[str, Any]) -> List[str]:
    try:
        sources = openwebui_json["sources"]
        if not isinstance(sources, list):
            raise ValueError("sources is not list")
    except Exception:
        log_unexpected_structure("openwebui_json['sources']", openwebui_json.get("sources", None))
        return []

    contexts: List[str] = []
    for src in sources:
        try:
            docs = src["document"]
            meta_list = src["metadata"]
            meta_names = [m["name"] for m in meta_list]
            prefix = f"Source: {', '.join(meta_names)}. " if meta_names else ""
            for frag in docs:
                contexts.append(prefix + str(frag))
        except Exception:
            log_unexpected_structure("source (one of openwebui_json['sources'])", src)
            continue

    return contexts

# ================== RAGAS init и Ollama evaluator ==================
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "saiga_llama3_8b")

try:
    langchain_llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_URL)
    evaluator_llm = LangchainLLMWrapper(langchain_llm=langchain_llm)
    logger.info("Evaluator LLM (Ollama) инициализирован: model=%s base_url=%s", OLLAMA_MODEL, OLLAMA_URL)
except Exception as e:
    logger.exception("Не удалось инициализировать Ollama evaluator LLM: %s", e)
    raise SystemExit(1)

# ---- helper to init ragas metrics ----

def init_ragas_metrics(metrics: List[Any], llm: Any, embedding: Any) -> None:
    """Инициализирует переданные экземпляры метрик: подставляет llm/embeddings и вызывает init(run_config)."""
    run_config = RunConfig()
    for metric in metrics:
        try:
            if isinstance(metric, MetricWithLLM):
                metric.llm = llm
            if isinstance(metric, MetricWithEmbeddings):
                metric.embeddings = embedding
            metric.init(run_config)
        except Exception as e:
            logger.exception("Не удалось инициализировать метрику %s: %s", metric.__class__.__name__, e)

# ---- metrics you chose ----
metrics_instances = [
    Faithfulness(),
    ResponseRelevancy(),
    LLMContextPrecisionWithReference(),
    LLMContextRecall(),
    FactualCorrectness(),
    #SemanticSimilarity(),
]

# инициализируем метрики (вставляем evaluator_llm и generator_embeddings)
init_ragas_metrics(metrics_instances, evaluator_llm, generator_embeddings)

async def score_sample_with_metrics(sample: SingleTurnSample, metrics_list: List) -> Dict[str, Optional[float]]:
    results: Dict[str, Optional[float]] = {}

    # Логирование reference для отладки
    if sample.reference is None:
        logger.warning("sample.reference отсутствует для question='%s'", sample.user_input)
    elif not isinstance(sample.reference, str):
        logger.warning(
            "sample.reference имеет неправильный тип для question='%s': %s — будет приведено к строке",
            sample.user_input,
            type(sample.reference)
        )
        # приводим к строке для теста
        sample.reference = str(sample.reference)
    else:
        logger.debug("sample.reference корректна: %s", sample.reference[:200])  # первые 200 символов

    for metric in metrics_list:
        metric_name = metric.__class__.__name__
        try:
            logger.debug(
                "Вычисляем метрику %s для sample: question='%s', response='%s', retrieved_contexts=%s",
                metric_name,
                sample.user_input,
                sample.response,
                [c[:200] for c in sample.retrieved_contexts]  # первые 200 символов контекста
            )
            score = await metric.single_turn_ascore(sample)
            if score is None or score == 0:
                logger.warning(
                    "Метрика %s вернула None или 0. Sample: question='%s', response='%s', reference='%s', retrieved_contexts=%s",
                    metric_name,
                    sample.user_input,
                    sample.response,
                    sample.reference[:200] if sample.reference else None,
                    [c[:200] for c in sample.retrieved_contexts]
                )
            results[metric_name] = float(score) if score is not None else None
            logger.debug("Metric %s -> %s", metric_name, score)
        except Exception as e:
            logger.warning("Не удалось посчитать metric %s: %s", metric_name, e)
            results[metric_name] = None
    return results


# ============ MAIN experiment ============

def run_experiment(experiment_name: str, system_prompt: str):
    logger.info("=== Эксперимент '%s' ===", experiment_name)
    dataset = langfuse.get_dataset(DATASET_NAME)

    if not dataset.items:
        logger.warning("Датасет пустой: %s", DATASET_NAME)
        return

    async def _run():
        for item in dataset.items:
            with item.run(run_name=experiment_name) as root_span:
                try:
                    question = item.input["question"]
                except Exception:
                    log_unexpected_structure("dataset.item.input", getattr(item, "input", None))
                    continue

                expected = getattr(item, "expected_output", None)

                try:
                    resp = run_my_custom_llm_app({"question": question}, system_prompt)
                except Exception as e:
                    logger.error("Ошибка при вызове LLM для вопроса '%s': %s", question, e)
                    continue

                openwebui_response = resp.get("full", "")
                completion_text = resp.get("text", "")

                retrieved_contexts = extract_retrieved_contexts(openwebui_response)

                sample = SingleTurnSample(
                    user_input=question,
                    response=completion_text,
                    retrieved_contexts=retrieved_contexts,
                    reference=expected
                )

                try:
                    scores = await score_sample_with_metrics(sample, metrics_instances)
                except Exception as e:
                    logger.exception("Ошибка при вычислении метрик для вопроса '%s': %s", question, e)
                    continue

                for mname, mval in scores.items():
                    if mval is not None:
                        root_span.score_trace(name=mname, value=mval)

                logger.info(
                    "Item question=%s -> scores=%s",
                    question,
                    scores
                )

    asyncio.run(_run())
    logger.info("Эксперимент '%s' завершён.", experiment_name)



if __name__ == "__main__":
    experiments = [
        "Ответь на вопрос по Антикоррупционной политике УП «Белтехосмотр». Отвечай на русском. Дай только точный ответ кратко на основании предоставленных тебе материалов.",
    ]

    for prompt in experiments:
        run_name = datetime.now().strftime("run_%Y-%m-%d_%H-%M")
        run_experiment(run_name, prompt)

    langfuse.flush()
    logger.info("Все события отправлены в Langfuse.")