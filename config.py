import os
from dotenv import load_dotenv

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST")

OPENWEBUI_URL = os.getenv("OPENWEBUI_URL", "http://127.0.0.1:3003/api/chat/completions")
OPENWEBUI_MODEL = os.getenv("OPENWEBUI_MODEL", "gtotestmodel")
OPENWEBUI_TOKEN = os.getenv("OPENWEBUI_TOKEN")

OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")
OLLAMA_CLOUD_MODEL = os.getenv("OLLAMA_CLOUD_MODEL", "gpt-oss:120b-cloud")

FRIDA_MODEL = os.getenv("FRIDA_MODEL", "ai-forever/FRIDA")
FRIDA_DEVICE = os.getenv("FRIDA_DEVICE", "cpu")

DATASET_NAME = os.getenv("DATASET_NAME", "beltehosmotr_anticorruption_policy")
