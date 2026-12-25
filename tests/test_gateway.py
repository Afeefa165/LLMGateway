import pytest
import httpx
from httpx import ASGITransport, AsyncClient
from asgi_lifespan import LifespanManager
from gateway.main import app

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
        await app.state.client.aclose() #close the existing client to replace it with a mock transport
        app.state.client = httpx.AsyncClient(
        transport=httpx.MockTransport(mock_success)
        )
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ]
                }
            )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hello from mock!"
    
@pytest.mark.anyio
async def test_gateway_forwarded_failure():
    async with LifespanManager(app):
        await app.state.client.aclose() #close the existing client to replace it with a mock transport
        app.state.client = httpx.AsyncClient(
        transport=httpx.MockTransport(mock_failure)
        )
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ]
                }
            )
    assert response.status_code == 502
    assert response.json()["detail"] == "Mock provider returned an error: 500"
    
@pytest.mark.anyio
async def test_gateway_streaming():
    async with LifespanManager(app):
        await app.state.client.aclose()

        app.state.client = httpx.AsyncClient(
            transport=httpx.MockTransport(mock_stream)
        )

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4",
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ],
                    "stream": True
                }
            )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "Hello" in response.text
    assert "there" in response.text
    assert "data: [DONE]" in response.text