from fastapi import HTTPException, FastAPI, status
from pydantic import BaseModel
import asyncio 
import time
import random
import json
from fastapi.responses import StreamingResponse

app = FastAPI()

class MockConfig:
    first_token_delay: float = 0.5
    tokens_per_second: int = 2
    failure_rate: float = 0.1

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
    
async def generate_stream(chatResponse: str, model: str):
    tokens = chatResponse.split()
    gap = 1 / MockConfig.tokens_per_second
    completed = False

    try: 
        await asyncio.sleep(MockConfig.first_token_delay)

        for index, token in enumerate(tokens):
            chunk = {
            "id": "mock_id",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": token},
                    "finish_reason": None
                }
                ]
            }
            yield f"data: {json.dumps(chunk)}\n\n"

            if index < len(tokens) - 1:
                await asyncio.sleep(gap)
    
            final_chunk = {
                "id": "mock_id",
                "object": "chat.completion.chunk",
                "created": 1234567890,
                "model": model,
                "choices": [
                {
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
                }
                ]
            }        
        yield f"data: {json.dumps(final_chunk)}\n\n"   
        yield "data: [DONE]\n\n" 
        completed = True 
    
    finally:
        if completed:
            print("Stream completed successfully.")
        else:
            print("Stream interrupted before completion.")  
    
@app.post("/v1/chat/completions",
          tags=["chat"],
          status_code=status.HTTP_200_OK,
          response_model=None)
    
async def chat_completion(req: ChatCompletionRequest) -> ChatCompletionResponse:
    
    chatResponse = "This is a mock response from the assistant."
    
    if req.stream:
            return StreamingResponse(
                generate_stream(chatResponse, req.model),
                media_type="text/event-stream"
            )
    word_count = len(chatResponse.split())
    
    delay = MockConfig.first_token_delay + (word_count / MockConfig.tokens_per_second)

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
       
    return response
