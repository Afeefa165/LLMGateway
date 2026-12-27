from .base import BaseProvider
import httpx
from .errors import ProviderError

class MockProvider(BaseProvider):
    def __init__(self, client:httpx.AsyncClient):
        self.client = client
        self.base_url = "http://127.0.0.1:8000"
        
    async def chat(self, request):
        payload = request.model_dump(exclude_none =True)
        
        try:
            response = await self.client.post(
                f"{self.base_url}/v1/chat/completions", 
                json = payload
            )
            response.raise_for_status()
            
        except httpx.HTTPStatusError as e:
            raise ProviderError(
                provider = "mock", 
                message = "Mock provider returned an error", 
                status_code = e.response.status_code
            ) from e
            
        except httpx.RequestError as e:
            raise ProviderError(
                provider = "mock", 
                message = "Could not connect to mock provider", 
                status_code = None
            ) from e
            
        return response.json()
