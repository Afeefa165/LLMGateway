import httpx
from .base import BaseProvider
from .errors import ProviderError

class GroqProvider(BaseProvider):
    def __init__(self, client: httpx.AsyncClient, api_key: str):
        self.client = client
        self.api_key = api_key
        self.base_url = "https://api.groq.com/openai/v1"

    async def chat(self, request):
        payload = {
            "model": request.model,
            "messages": [
                message.model_dump(exclude_none=True)
                for message in request.messages
            ],
            "stream": False
        }

        try:
            response = await self.client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={
                    "Authorization": f"Bearer {self.api_key}"
                }
            )

            response.raise_for_status()
            
        except httpx.HTTPStatusError as e:
            raise ProviderError(provider="groq", message=f"Provider returned an error", status_code=e.response.status_code) from e
        except httpx.RequestError as e:
            raise ProviderError(provider="groq", message=f"Could not connect to Groq", status_code=None) from e
        data = response.json()

        return self.normalize_response(data)

    def normalize_response(self, data):
        usage = data.get("usage", {})

        return {
            "choices": [
                {
                    "message": data["choices"][0]["message"]
                }
            ],
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0)
            }
        }