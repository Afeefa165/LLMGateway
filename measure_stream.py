import asyncio
from tracemalloc import start
from urllib import response
import httpx
import time
import json

async def measure_stream():
    async with httpx.AsyncClient(timeout=None) as client:
        start = time.perf_counter()

        async with client.stream(
            "POST",
            "http://127.0.0.1:8001/v1/chat/completions",
            json={
                "model": "gpt-4",
                "messages": [
                    {"role": "user", "content": "Hello"}
                ],
                "stream": True
            }
        ) as response:
            response.raise_for_status()
            arrival_times = []
            tokens = []
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]

                    if data == "[DONE]":
                        break

                    chunk = json.loads(data)
                    token = chunk["choices"][0]["delta"].get("content")

                    if token:
                        elapsed = time.perf_counter() - start
                        print(token, elapsed)
                        arrival_times.append(elapsed)
                        tokens.append(token)
                        
                ttft = arrival_times[0] - start

    gaps = [
        arrival_times[i] - arrival_times[i - 1]
        for i in range(1, len(arrival_times))
    ]

    average_gap = sum(gaps) / len(gaps)
    max_gap = max(gaps)

    print("\n--- Streaming Metrics ---")
    print(f"Tokens received: {len(tokens)}")
    print(f"TTFT: {ttft:.4f} seconds")
    print(f"Average token gap: {average_gap:.4f} seconds")
    print(f"Maximum token gap: {max_gap:.4f} seconds")

asyncio.run(measure_stream())