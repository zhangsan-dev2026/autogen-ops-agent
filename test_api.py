import os, asyncio
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from openai import AsyncOpenAI

async def main():
    client = AsyncOpenAI(
        api_key=os.getenv("KIMI_API_KEY"),
        base_url=os.getenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1"),
    )
    print("Testing Kimi API...")
    resp = await client.chat.completions.create(
        model=os.getenv("KIMI_MODEL", "moonshot-v1-8k"),
        messages=[{"role": "user", "content": "CPU使用率过高怎么排查？用一句话回答"}],
        max_tokens=200,
    )
    print(f"API Response: {resp.choices[0].message.content}")
    await client.close()

asyncio.run(main())
