import asyncio
from ollama import Client
from logger_config import get_logger 

logger = get_logger(__name__)

class LangchainLikeOllama:
    def __init__(self, api_key: str, model_name: str):
        self.client = Client(
            host="https://ollama.com",
            headers={"Authorization": f"Bearer {api_key}"}
        )
        self.model_name = model_name

    async def _chat_async(self, messages):
        def _call():
            resp = self.client.chat(self.model_name, messages=messages)
            if hasattr(resp, "__iter__"):
                last = None
                for part in resp:
                    last = part
                return last.get("message", {}).get("content", "") if last else ""
            return str(resp)
        return await asyncio.to_thread(_call)

    async def agenerate(self, prompts):
        results = []
        for p in prompts:
            messages = [{"role": "user", "content": p}]
            text = await self._chat_async(messages)
            results.append([{"text": text}])
        return {"generations": results}
