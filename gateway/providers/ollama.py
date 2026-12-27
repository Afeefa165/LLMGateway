import httpx
from .base import BaseProvider
from .errors import ProviderError

class OllamaProvider(BaseProvider):
    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self.base_url = "http://localhost:11434"
        
    async def chat(self, request):
        payload = {
            "model":request.model,
            "messages":[
                message.model_dump(exclude_none = True)
                for message in request.messages
            ],
            "stream": request.stream,
            "think": False,
            "options": {
                "num_predict": 128
            }
        }
        
        try:
            response = await self.client.post(
                f"{self.base_url}/api/chat",
                json=payload
            )
        
            response.raise_for_status()
            
        except httpx.HTTPStatusError as e:
            raise ProviderError(provider="ollama", message=f"Provider returned an error", status_code=e.response.status_code) from e
        except httpx.RequestError as e:
            raise ProviderError(provider="ollama", message=f"Could not connect to Ollama", status_code= None) from e
        data = response.json()
        return self.normalize_response(data)
    
    def normalize_response(self, data):
        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)

        return {
            "choices": [
                {
                    "message": data["message"]
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        }