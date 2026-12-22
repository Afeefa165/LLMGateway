from fastapi import HTTPException, FastAPI, status
from pydantic import BaseModel
import asyncio 
import time
import random

app = FastAPI()

class MockConfig:
    first_token_delay: float = 0.5
    tokens_per_second: int = 20
    failure_rate: float = 0.1

class ChatMessage(BaseModel):
    role: str
    content: str
    
class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    
    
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
@app.post("/v1/chat/completions",
          tags=["chat"],
          status_code=status.HTTP_200_OK,
          response_model=ChatCompletionResponse)

async def chat_completion(req: ChatCompletionRequest) -> ChatCompletionResponse:
    start_time = time.perf_counter()
    print("HIT THE UPDATED ENDPOINT")

    chatResponse = "This is a mock response from the assistant."
    word_count = len(chatResponse.split())
    delay = MockConfig.first_token_delay + (word_count / MockConfig.tokens_per_second)

    print(f"Calculated delay: {delay:.4f}s")
    val = random.random()
    if val < MockConfig.failure_rate:
        raise HTTPException(status_code=500, detail="Mock Provider failure.")
    
    await asyncio.sleep(delay)

    response = ChatCompletionResponse(
        id="mock_id",
        object="chat.completion",
        created=1234567890,
        model=req.model,
        choices=[
            Choice(
                index=0,
                message=AssistantMessage(
                    role="assistant",
                    content=chatResponse
                ),
                finish_reason="stop"
            )
        ],
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30
        )
    )

    actual_delay = time.perf_counter() - start_time
    print(f"Actual total execution delay: {actual_delay:.4f}s")
    return response
