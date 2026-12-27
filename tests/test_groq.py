import httpx
import pytest

from gateway.providers.groq import GroqProvider
from gateway.main import ChatCompletionRequest, ChatMessage


@pytest.mark.asyncio
async def test_groq_chat():
    def mock_handler(request):
        assert request.url.path == "/openai/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"

        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Hello from Groq!"
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15
                }
            }
        )

    transport = httpx.MockTransport(mock_handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GroqProvider(client, "test-key")

        request = ChatCompletionRequest(
            model="test-model",
            messages=[
                ChatMessage(role="user", content="Say hello")
            ]
        )

        result = await provider.chat(request)

    assert result["choices"][0]["message"]["content"] == "Hello from Groq!"
    assert result["usage"]["total_tokens"] == 15
    
    
import os
from dotenv import load_dotenv

load_dotenv()


@pytest.mark.asyncio
async def test_real_groq_chat():
    api_key = os.getenv("GROQ_API_KEY")
    assert api_key is not None

    async with httpx.AsyncClient(timeout=60.0) as client:
        provider = GroqProvider(client, api_key)

        request = ChatCompletionRequest(
            model="openai/gpt-oss-20b",
            messages=[
                ChatMessage(
                    role="user",
                    content="Say hello in one short sentence."
                )
            ]
        )

        result = await provider.chat(request)

    assert result["choices"][0]["message"]["role"] == "assistant"
    assert result["choices"][0]["message"]["content"]
    assert result["usage"]["total_tokens"] > 0