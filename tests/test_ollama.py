import pytest
import httpx

from gateway.providers.ollama import OllamaProvider
from gateway.main import ChatCompletionRequest, ChatMessage

@pytest.mark.asyncio
async def test_ollama_chat():
    async def handler(request):
        assert request.url.path == "/api/chat"

        payload = __import__("json").loads(request.content)
        assert payload["model"] == "qwen3:4b"
        assert payload["stream"] is False

        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "Hello from Ollama!"
                },
                "prompt_eval_count": 10,
                "eval_count": 5
            }
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://localhost:11434"
    ) as client:
        provider = OllamaProvider(client)

        request = ChatCompletionRequest(
            model="qwen3:4b",
            messages=[
                ChatMessage(role="user", content="Hello")
            ],
            # stream=False
        )

        result = await provider.chat(request)

        assert result["choices"][0]["message"]["content"] == "Hello from Ollama!"

        assert result["usage"]["prompt_tokens"] == 10
        assert result["usage"]["completion_tokens"] == 5
        assert result["usage"]["total_tokens"] == 15
        
@pytest.mark.asyncio
async def test_real_ollama_chat():
    async with httpx.AsyncClient(
        base_url="http://localhost:11434",
        timeout=120.0,
        trust_env = False
    ) as client:
        provider = OllamaProvider(client)

        request = ChatCompletionRequest(
            model="qwen3:4b",
            messages=[
                ChatMessage(
                    role="user",
                    content="Say hello. Keep it very short."
                )
            ],
            stream=False
        )

        result = await provider.chat(request)

        assert result["choices"][0]["message"]["role"] == "assistant"
        assert len(result["choices"][0]["message"]["content"]) > 0
        assert result["usage"]["total_tokens"] > 0