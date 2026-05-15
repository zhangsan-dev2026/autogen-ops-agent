import os, asyncio
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

import numpy as np, faiss
from sentence_transformers import SentenceTransformer
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

model_info = {"vision": False, "function_calling": True, "json_output": True, "family": "unknown", "structured_output": True}

model_client = OpenAIChatCompletionClient(
    model=os.getenv("KIMI_MODEL", "moonshot-v1-8k"),
    api_key=os.getenv("KIMI_API_KEY"),
    base_url=os.getenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1"),
    model_info=model_info,
)

async def main():
    # RAG
    print("[1] Loading embedding model...")
    emb_model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
    print("[2] Loading manual...")
    with open("运维故障手册.md", "r", encoding="utf-8") as f:
        docs = [l.strip() for l in f if l.strip()]
    print(f"[3] {len(docs)} docs loaded, building FAISS index...")
    embeddings = emb_model.encode(docs)
    index = faiss.IndexFlatL2(len(embeddings[0]))
    index.add(np.array(embeddings).astype("float32"))
    print("[4] FAISS index ready!")

    # Query
    query = "CPU使用率过高怎么排查"
    print(f"[5] Query: {query}")
    q_vec = emb_model.encode([query])
    _, idx = index.search(np.array(q_vec).astype("float32"), 3)
    context = "\n".join(f"- {docs[i]}" for i in idx[0])
    print(f"[6] Retrieved docs:\n{context}")

    # Single Agent call
    print("[7] Calling Agent...")
    agent = AssistantAgent(
        name="ops_expert",
        model_client=model_client,
        system_message="你是运维专家，根据提供的手册内容回答问题，给出具体命令。",
    )
    result = await agent.run(task=f"运维手册参考：\n{context}\n\n问题：{query}")
    for msg in result.messages:
        if msg.source != "user":
            print(f"\n[{msg.source}]: {msg.content}")
    print("\n[DONE]")
    await model_client.close()

asyncio.run(main())
