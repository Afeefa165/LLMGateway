from dotenv import load_dotenv

load_dotenv()
from fastapi import FastAPI, HTTPException, status,Request
from pydantic import BaseModel
import httpx
from contextlib import asynccontextmanager
from fastapi.responses import StreamingResponse
import os
from gateway.providers.ollama import OllamaProvider
from gateway.providers.groq import GroqProvider
from gateway.model_registry import resolve_model
from gateway.providers.errors import ProviderError
from gateway.providers.mock import MockProvider

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

class HealthCheck(BaseModel):
    status: str = "OK"
    
class ChatMessage(BaseModel):
    role: str
    content: str
    
class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    stream: bool = False
    
class AssistantMessage(BaseModel):
    role: str = "assistant"
    content: str
    
    
class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int  
    total_tokens: int
    
class Choice(BaseModel):
    index: int
    message: AssistantMessage
    finish_reason: str
    logprobs:  bool | None = None
    
class ChatCompletionResponse(BaseModel):
    id: str
    object: str
    created: int
    model: str
    choices: list[Choice]
    usage: Usage
    
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(120.0, connect=10.0)
    )

    app.state.providers = {
        "ollama": OllamaProvider(app.state.client),
        "groq": GroqProvider(app.state.client, GROQ_API_KEY), 
        "mock": MockProvider(app.state.client)
    }

    yield

    await app.state.client.aclose()

app = FastAPI(lifespan=lifespan)
@app.get(
    "/health",
    tags=["healthcheck"],
    status_code=status.HTTP_200_OK,
    response_model=HealthCheck,
)

def get_health() -> HealthCheck:
    return HealthCheck(status="OK")

async def stream_from_mock(client, payload):
    async with client.stream(
        "POST",
        "http://127.0.0.1:8000/v1/chat/completions",
        json=payload
    ) as response:
        
        if response.status_code >= 400:
            print(await response.aread())
            response.raise_for_status()

        async for line in response.aiter_lines():
            yield line + "\n"

@app.post("/v1/chat/completions",
          tags=["chat"],
          status_code=200,
          response_model=None)

@app.post(
    "/v1/chat/completions",
    tags=["chat"],
    status_code=200,
    response_model=None
)
async def forward_request(request: Request, chatRequest: ChatCompletionRequest):

    try:
        model_config = resolve_model(chatRequest.model)

        provider_name = model_config["provider"]
        provider = request.app.state.providers[provider_name]

        chatRequest.model = model_config["model"]

        result = await provider.chat(chatRequest)

        return result

    except ValueError as exc:
        raise(HTTPException(status_code=status.HTTP_400_BAD_REQUEST,detail=str(exc))) from exc
    
    except ProviderError as exc:
        status_code = 503 if exc.status_code is None else 502
        raise (HTTPException(status_code=status_code,detail=f"{exc.provider}: {exc.message}")) from exc