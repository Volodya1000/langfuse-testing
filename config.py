import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

print(f"Путь {Path(__file__).parent}")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

LOG_TO_FILE =  os.getenv("LOG_TO_FILE")
LOG_FILE_PATH =  os.getenv("LOG_FILE_PATH")

LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")

BASE_HOST = os.getenv("BASE_HOST")
LANGFUSE_PORT = os.getenv("LANGFUSE_PORT")
LANGFUSE_HOST = f"http://{BASE_HOST}:{LANGFUSE_PORT}"
OPENWEBUI_URL = f"http://{BASE_HOST}:3003/api/chat/completions"


OPENWEBUI_MODEL = os.getenv("OPENWEBUI_MODEL", "gtotestmodel")
OPENWEBUI_TOKEN = os.getenv("OPENWEBUI_TOKEN")

OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-r1:8b")

EMB_MODEL = os.getenv("EMB_MODEL", "ai-forever/FRIDA")
EMB_DEVICE = os.getenv("EMB_DEVICE", "cpu")

DATASET_NAME = os.getenv("DATASET_NAME", "beltehosmotr_anticorruption_policy")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")