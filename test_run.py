"""测试脚本 - 自动发一个测试问题"""
import os
import asyncio
from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

model_info = {
    "vision": False,
    "function_calling": True,
    "json_output": True,
    "family": "unknown",
    "structured_output": True,
}

model_client = OpenAIChatCompletionClient(
    model=os.getenv("KIMI_MODEL", "moonshot-v1-8k"),
    api_key=os.getenv("KIMI_API_KEY"),
    base_url=os.getenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1"),
    model_info=model_info,
)

ops_expert = AssistantAgent(
    name="ops_expert",
    model_client=model_client,
    system_message=(
        "你是一个资深的 Linux 运维专家。用户会描述运维问题，你需要：\n"
        "1. 分析问题可能的原因\n"
        "2. 给出具体的排查命令和解决方案\n"
        "3. 回答要结构清晰，包含可执行的 Shell 命令"
    ),
)

security_reviewer = AssistantAgent(
    name="security_reviewer",
    model_client=model_client,
    system_message=(
        "你是一个运维安全审核员。你的职责是：\n"
        "1. 审核运维专家给出的方案是否存在风险\n"
        "2. 检查命令是否有误操作风险\n"
        "3. 如果方案安全可行，回复 APPROVE\n"
        "4. 如果有风险，指出问题并给出修改建议"
    ),
)

termination = TextMentionTermination("APPROVE")

team = RoundRobinGroupChat(
    participants=[ops_expert, security_reviewer],
    termination_condition=termination,
)

async def main():
    test_question = "服务器CPU使用率过高，应该怎么排查？"
    print(f"[提问] {test_question}")
    print("[Agent] 协作中...\n")

    result = await team.run(task=test_question)

    for msg in result.messages:
        role = msg.source
        content = msg.content if hasattr(msg, "content") else str(msg)
        if role != "user":
            print(f"【{role}】: {content}\n")

    print("[DONE] 测试完成！")
    await model_client.close()

if __name__ == "__main__":
    asyncio.run(main())
