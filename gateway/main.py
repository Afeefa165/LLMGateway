from fastapi import FastAPI, HTTPException, status,Request
from pydantic import BaseModel
import httpx
from contextlib import asynccontextmanager
from fastapi.responses import StreamingResponse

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
    app.state.client = httpx.AsyncClient(timeout=5.0)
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

async def forward_request(request: Request, chatRequest: ChatCompletionRequest):
    
    payload = chatRequest.model_dump()
    try:
        if chatRequest.stream:
                 return StreamingResponse(
                    stream_from_mock(request.app.state.client, payload),
                    media_type="text/event-stream"
        )
        else:
            response = await request.app.state.client.post(
            "http://127.0.0.1:8000/v1/chat/completions",
            json=payload
            )
            response.raise_for_status()
            return response.json()

    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Mock provider returned an error: {exc.response.status_code}"
        )