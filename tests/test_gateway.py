import pytest
import httpx
from httpx import ASGITransport, AsyncClient
from asgi_lifespan import LifespanManager
from gateway.main import app
from gateway.providers.errors import ProviderError

class FakeProvider:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error

    async def chat(self, request):
        if self.error:
            raise self.error

        return self.response

def mock_success(request):
    return httpx.Response(
        200,
        json={
            "id": "mock_id",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello from mock!"
                    },
                    "finish_reason": "stop",
                    "logprobs": None
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30
            }
        }
    )

def mock_failure(request):
    return httpx.Response(
        500,
        json={"detail": "Mock provider failure"}
    )

def mock_stream(request):
    return httpx.Response(
        200,
        content=(
            'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"there"}}]}\n\n'
            'data: [DONE]\n\n'
        ),
        headers={"content-type": "text/event-stream"}
    )
       
@pytest.mark.anyio
async def test_gateway_health():
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            response = await client.get("/health")

    assert response.status_code == 200
    
@pytest.mark.anyio
async def test_gateway_forwarded_successfully():
    async with LifespanManager(app):
        app.state.providers["groq"] = FakeProvider(
            response={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Hello from mock!"
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30
                }
            }
        )

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ]
                }
            )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hello from mock!"    
@pytest.mark.anyio
async def test_gateway_forwarded_failure():
    error = ProviderError(
        provider="groq",
        message="Provider returned an error",
        status_code=500
    )

    async with LifespanManager(app):
        app.state.providers["groq"] = FakeProvider(error=error)

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fast",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ]
                }
            )

    assert response.status_code == 502
    assert response.json()["detail"] == "groq: Provider returned an error"
# @pytest.mark.anyio
# async def test_gateway_streaming():
#     async with LifespanManager(app):
#         await app.state.client.aclose()

#         app.state.client = httpx.AsyncClient(
#             transport=httpx.MockTransport(mock_stream)
#         )

#         async with AsyncClient(
#             transport=ASGITransport(app=app),
#             base_url="http://test"
#         ) as client:
#             response = await client.post(
#                 "/v1/chat/completions",
#                 json={
#                     "model": "gpt-4",
#                     "messages": [
#                         {"role": "user", "content": "Hello"}
#                     ],
#                     "stream": True
#                 }
#             )

#     assert response.status_code == 200
#     assert "text/event-stream" in response.headers["content-type"]
#     assert "Hello" in response.text
#     assert "there" in response.text
#     assert "data: [DONE]" in response.text
    
@pytest.mark.anyio
async def test_gateway_routes_to_ollama():
    async with LifespanManager(app):
        fake_ollama = FakeProvider(
            response={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Hello from local!"
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 5,
                    "total_tokens": 10
                }
            }
        )

        app.state.providers["ollama"] = fake_ollama

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "local",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ]
                }
            )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hello from local!"
    
@pytest.mark.anyio
async def test_unknown_model_alias():
    async with LifespanManager(app):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "unknown-model",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ]
                }
            )

    assert response.status_code == 400
    assert response.json()["detail"] == "Unknown model alias: unknown-model"