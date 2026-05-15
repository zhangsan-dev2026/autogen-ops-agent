import tkinter as tk
from tkinter import ttk, font as tkfont
import subprocess
import os
import re
from dotenv import load_dotenv
import threading
import asyncio
import time
from pathlib import Path
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor
from autogen_core.tools import FunctionTool
from autogen_agentchat.messages import TextMessage
from autogen_core import CancellationToken
from autogen_core.memory import MemoryContent, MemoryMimeType

# RAG 相关导入
from autogen_ext.memory.chromadb import (
    ChromaDBVectorMemory,
    PersistentChromaDBVectorMemoryConfig,
    SentenceTransformerEmbeddingFunctionConfig,
)

# ========== Hugging Face 国内镜像 ==========
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = os.path.join(os.path.dirname(__file__), "hf_cache")
os.environ["TRANSFORMERS_OFFLINE"] = "0"

# 1. 初始化工作目录
if not os.path.exists("win_ops"):
    os.makedirs("win_ops")

# 2. 加载 .env
dotenv_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path)

# 3. API 配置
api_key = os.getenv("KIMI_API_KEY")
base_url = os.getenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1")
model_name = os.getenv("KIMI_MODEL", "moonshot-v1-8k")

if not api_key:
    raise ValueError("API KEY NOT FOUND")

os.environ["OPENAI_API_KEY"] = api_key
os.environ["OPENAI_BASE_URL"] = base_url

# ============================================================
# 公共函数：创建模型客户端
# ============================================================
def make_model_client():
    return OpenAIChatCompletionClient(
        model=model_name,
        temperature=1.0,
        max_tokens=2048,
        model_info={
            "family": "moonshot",
            "function_calling": True,
            "json_output": True,
            "vision": False,
            "structured_output": False,
            "multiple_system_messages": True,
        },
    )

# ============================================================
# 代码执行器 & 工具（Agent2 专用）
# ============================================================
code_executor = LocalCommandLineCodeExecutor(work_dir="win_ops", timeout=60)

async def execute_powershell(ps_command: str) -> str:
    """
    直接执行 PowerShell 命令字符串，绕过 Python 子进程编码问题。
    Agent 只需传入 PowerShell 命令本身（不需要写 Python 代码）。
    """
    import subprocess as _sp

    # 提取真正的 PS 命令：
    # Agent 可能传入完整 Python 代码，也可能传入纯 PS 命令，兼容两种情况
    import re as _re

    # 尝试从 Python 代码中提取 powershell -Command '...' 或 "..." 里的内容
    ps_cmd_extracted = None

    # 匹配单引号形式
    m = _re.search(r'powershell(?:\.exe)?\s+(?:-Command\s+)?[\'"](.+?)[\'"]', ps_command, _re.DOTALL)
    if m:
        ps_cmd_extracted = m.group(1)

    # 如果没匹配到，看看是不是直接就是 PS 命令
    if not ps_cmd_extracted:
        # 如果传入的不含 import/def 等 Python 关键字，直接当 PS 命令用
        if "import " not in ps_command and "subprocess" not in ps_command:
            ps_cmd_extracted = ps_command.strip()

    # 最终 fallback：把整个内容当 PS 脚本跑
    if not ps_cmd_extracted:
        ps_cmd_extracted = ps_command

    try:
        # 关键：用 -OutputEncoding UTF8 + [Console]::OutputEncoding 强制 UTF-8 输出
        # 用列表方式传参，完全绕过 shell 编码问题
        # stdout/stderr 读取为 bytes，手动 decode，errors='replace' 兜底
        full_cmd = (
            f"[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            f"$OutputEncoding = [System.Text.Encoding]::UTF8; "
            f"{ps_cmd_extracted}"
        )
        proc = _sp.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", full_cmd],
            stdout=_sp.PIPE,
            stderr=_sp.PIPE,
            timeout=55,
        )
        stdout = proc.stdout.decode("utf-8", errors="replace")
        stderr = proc.stderr.decode("utf-8", errors="replace")

        if stdout.strip():
            return stdout.strip()
        elif stderr.strip():
            return f"[stderr]\n{stderr.strip()}"
        else:
            return "(命令执行完毕，无输出)"

    except _sp.TimeoutExpired:
        return "[错误] 命令执行超时（55秒）"
    except Exception as e:
        return f"[错误] {e}"

powershell_tool = FunctionTool(
    execute_powershell,
    name="execute_powershell",
    description=(
        "直接执行 PowerShell 命令，传入 PowerShell 命令字符串即可，"
        "无需写 Python 代码。例如：'Get-Process | Sort-Object CPU -Descending | Select-Object -First 10'。"
        "返回命令的执行结果。"
    ),
)

# ============================================================
# RAG 初始化
# ============================================================
async def init_rag_memory():
    print("正在初始化向量数据库（hf-mirror.com）...")
    rag_memory = ChromaDBVectorMemory(
        config=PersistentChromaDBVectorMemoryConfig(
            collection_name="ops_manual",
            persistence_path=os.path.join(os.path.dirname(__file__), "chroma_db"),
            k=3,
            score_threshold=0.4,
            embedding_function_config=SentenceTransformerEmbeddingFunctionConfig(
                model_name="all-MiniLM-L6-v2"
            ),
        )
    )

    docs_dir = os.path.join(os.path.dirname(__file__), "docs")
    manual_path = os.path.join(docs_dir, "运维故障手册.md")

    if os.path.exists(manual_path):
        print(f"正在加载运维故障手册: {manual_path}")
        with open(manual_path, "r", encoding="utf-8") as f:
            content = f.read()

        chunks, current_chunk = [], ""
        for line in content.split("\n"):
            if len(current_chunk) + len(line) > 1000:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = line
            else:
                current_chunk += "\n" + line
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        for i, chunk in enumerate(chunks):
            await rag_memory.add(
                MemoryContent(
                    content=chunk,
                    mime_type=MemoryMimeType.TEXT,
                    metadata={"source": "运维故障手册.md", "chunk_id": i, "category": "ops_troubleshooting"},
                )
            )
        print(f"已索引 {len(chunks)} 个文档块到向量数据库")
    else:
        print(f"警告: 未找到 {manual_path}，RAG 功能将不可用")

    return rag_memory


# ============================================================
# 双 Agent 创建
# ============================================================
async def create_agents():
    rag_memory = await init_rag_memory()

    # ---------- Agent 1：意图分析 & 方案规划 ----------
    agent1_system = """你是拥有10年企业Windows运维经验的高级运维专家（Agent-分析师）。

【输出要求：极度简洁】
严格按以下格式输出，禁止废话：

📌 需求：[一句话说清用户要做什么]
📖 依据：[知识库有匹配→引用关键句并标"来自手册"；无匹配→标"经验建议"并一句话说明思路]
💻 命令：
```powershell
[直接写 PowerShell 命令，不要写 Python 代码，不要写 subprocess]
```
⚠️ 风险：[低风险/中风险/高风险，一句话说明]

【示例】
💻 命令：
```powershell
Get-Process | Sort-Object CPU -Descending | Select-Object -First 10 Name, CPU, Id
```

【规则】
- 只写 PowerShell 命令本身，不要包含任何 Python 代码
- 命令必须是完整可执行的，不要用省略号
- 不要自己执行，交给执行器处理
"""

    agent1 = AssistantAgent(
        name="Agent_Analyst",
        model_client=make_model_client(),
        memory=[rag_memory],  # RAG 挂载在分析师上
        system_message=agent1_system,
        reflect_on_tool_use=False,
    )

    # ---------- Agent 2：命令执行 & 结果汇报 ----------
    agent2_system = """你是专业的Windows运维执行器（Agent-执行器）。

【执行流程】
1. 从分析师方案中提取 ```powershell 代码块里的命令。
2. 直接把该 PowerShell 命令字符串传给 execute_powershell 工具执行。
3. 执行成功后输出汇报。

【输出格式（必须简洁）】
✅ 状态：成功/失败
📋 输出：
[原始输出内容，超过15行则只显示前10行+省略说明]
💡 解读：[1-3句话说清结果含义]

【硬性规则】
- 传给工具的是 PowerShell 命令字符串，不是 Python 代码。
- 必须真实调用工具，不能伪造结果。
- 输出简洁，禁止长篇大论。
"""

    agent2 = AssistantAgent(
        name="Agent_Executor",
        model_client=make_model_client(),
        tools=[powershell_tool],
        system_message=agent2_system,
        reflect_on_tool_use=True,
    )

    return agent1, agent2


# ============================================================
# 双 Agent 编排：串行流水线
# ============================================================
async def run_pipeline(agent1: AssistantAgent, agent2: AssistantAgent, user_input: str,
                       on_agent1_done=None, on_agent2_done=None):
    """
    流水线：
      用户输入 → Agent1（分析 + RAG） → Agent2（执行 + 汇报）
    回调用于实时更新 GUI。
    """
    token = CancellationToken()

    # Step 1: Agent1 分析
    a1_resp = await agent1.on_messages(
        [TextMessage(content=user_input, source="user")],
        cancellation_token=token,
    )
    a1_output = a1_resp.chat_message.content
    if on_agent1_done:
        on_agent1_done(a1_output)

    # Step 2: Agent2 执行（把 Agent1 的完整输出作为输入）
    handoff_msg = (
        f"以下是运维分析师给出的方案，请你提取代码并执行，然后汇报结果：\n\n{a1_output}"
    )
    a2_resp = await agent2.on_messages(
        [TextMessage(content=handoff_msg, source="Agent_Analyst")],
        cancellation_token=token,
    )
    a2_output = a2_resp.chat_message.content
    if on_agent2_done:
        on_agent2_done(a2_output)

    return a1_output, a2_output


# ============================================================
# GUI
# ============================================================
COLORS = {
    "bg":          "#0f1117",
    "sidebar":     "#161b22",
    "card":        "#1c2128",
    "card_border": "#30363d",
    "accent1":     "#58a6ff",   # 蓝色 - Agent1
    "accent2":     "#3fb950",   # 绿色 - Agent2
    "accent_warn": "#d29922",
    "text":        "#e6edf3",
    "text_muted":  "#8b949e",
    "user_bg":     "#1f3a5f",
    "user_fg":     "#58a6ff",
    "a1_bg":       "#0d2137",
    "a1_fg":       "#79c0ff",
    "a2_bg":       "#0d2818",
    "a2_fg":       "#56d364",
    "loading_bg":  "#2d2008",
    "loading_fg":  "#e3b341",
}


class ChatGUI:
    def __init__(self, root, agent1, agent2):
        self.root = root
        self.agent1 = agent1
        self.agent2 = agent2

        self.root.title("Win11 智能运维助手 ── 双Agent架构")
        self.root.geometry("1080x750")
        self.root.minsize(800, 580)
        self.root.configure(bg=COLORS["bg"])

        self._build_ui()
        self.root.after(200, self._greet)

    # ── UI 构建 ──────────────────────────────────────────────
    def _build_ui(self):
        # 顶部标题栏
        header = tk.Frame(self.root, bg=COLORS["sidebar"], height=52)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="⚙  Win11 智能运维助手",
            bg=COLORS["sidebar"], fg=COLORS["text"],
            font=("Consolas", 15, "bold"),
        ).pack(side="left", padx=20, pady=12)

        # 角标：双Agent
        tk.Label(
            header,
            text="🤖 双Agent · RAG增强",
            bg=COLORS["accent1"], fg="#0f1117",
            font=("Consolas", 9, "bold"),
            padx=8, pady=3,
        ).pack(side="right", padx=20, pady=14)

        # 主体
        body = tk.Frame(self.root, bg=COLORS["bg"])
        body.pack(fill="both", expand=True)

        # 左侧：图例面板
        legend = tk.Frame(body, bg=COLORS["sidebar"], width=160)
        legend.pack(side="left", fill="y")
        legend.pack_propagate(False)
        self._build_legend(legend)

        # 右侧：聊天 + 输入
        right = tk.Frame(body, bg=COLORS["bg"])
        right.pack(side="left", fill="both", expand=True)

        # 滚动聊天区
        chat_wrap = tk.Frame(right, bg=COLORS["bg"])
        chat_wrap.pack(fill="both", expand=True, padx=8, pady=(8, 0))

        self.canvas = tk.Canvas(chat_wrap, bg=COLORS["bg"], highlightthickness=0)
        sb = ttk.Scrollbar(chat_wrap, orient="vertical", command=self.canvas.yview)
        self.scroll_frame = tk.Frame(self.canvas, bg=COLORS["bg"])

        self.scroll_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        # 鼠标滚轮绑定
        self.canvas.bind_all("<MouseWheel>", lambda e: self.canvas.yview_scroll(-1 * (e.delta // 120), "units"))

        # 底部输入栏
        input_bar = tk.Frame(right, bg=COLORS["sidebar"], height=60)
        input_bar.pack(fill="x", side="bottom", padx=8, pady=8)
        input_bar.pack_propagate(False)

        self.input_var = tk.StringVar()
        self.entry = tk.Entry(
            input_bar,
            textvariable=self.input_var,
            bg=COLORS["card"], fg=COLORS["text"],
            insertbackground=COLORS["text"],
            font=("Consolas", 11),
            relief="flat", bd=0,
        )
        self.entry.pack(side="left", fill="both", expand=True, padx=(12, 8), pady=12)
        self.entry.bind("<Return>", self._on_send)

        self.send_btn = tk.Button(
            input_bar,
            text="发 送  ▶",
            bg=COLORS["accent1"], fg="#0f1117",
            font=("Consolas", 10, "bold"),
            relief="flat", bd=0,
            padx=16, cursor="hand2",
            command=self._on_send,
        )
        self.send_btn.pack(side="right", padx=(0, 12), pady=14)

    def _build_legend(self, parent):
        tk.Label(parent, text="图例", bg=COLORS["sidebar"], fg=COLORS["text_muted"],
                 font=("Consolas", 10, "bold")).pack(pady=(20, 8))

        items = [
            ("👤 用户",        COLORS["user_bg"],    COLORS["user_fg"]),
            ("🧠 Agent-分析师", COLORS["a1_bg"],      COLORS["a1_fg"]),
            ("⚡ Agent-执行器", COLORS["a2_bg"],      COLORS["a2_fg"]),
            ("⏳ 处理中",       COLORS["loading_bg"], COLORS["loading_fg"]),
        ]
        for label, bg, fg in items:
            row = tk.Frame(parent, bg=COLORS["sidebar"])
            row.pack(fill="x", padx=10, pady=4)
            dot = tk.Label(row, text="●", bg=COLORS["sidebar"], fg=fg, font=("Consolas", 12))
            dot.pack(side="left")
            tk.Label(row, text=label, bg=COLORS["sidebar"], fg=COLORS["text"],
                     font=("Consolas", 9)).pack(side="left", padx=4)

        # 分割线
        tk.Frame(parent, bg=COLORS["card_border"], height=1).pack(fill="x", padx=10, pady=16)
        tk.Label(parent, text="流程", bg=COLORS["sidebar"], fg=COLORS["text_muted"],
                 font=("Consolas", 10, "bold")).pack()

        steps = ["① 用户提问", "↓", "② 意图分析", "③ 检索RAG", "④ 生成方案", "↓", "⑤ 执行命令", "⑥ 汇报结果"]
        for s in steps:
            tk.Label(parent, text=s, bg=COLORS["sidebar"], fg=COLORS["text_muted"],
                     font=("Consolas", 8)).pack(pady=1)

    # ── 消息气泡 ─────────────────────────────────────────────
    def _add_bubble(self, label_text, body_text, bg, fg, anchor="w"):
        outer = tk.Frame(self.scroll_frame, bg=COLORS["bg"])
        outer.pack(fill="x", padx=12, pady=6, anchor=anchor)

        # 角色标签
        tk.Label(
            outer, text=label_text,
            bg=COLORS["bg"], fg=COLORS["text_muted"],
            font=("Consolas", 8),
        ).pack(anchor=anchor)

        # 气泡（用 Text widget 支持长文本 + 代码块）
        bubble = tk.Text(
            outer,
            bg=bg, fg=fg,
            font=("Consolas", 10),
            relief="flat", bd=0,
            wrap="word",
            padx=14, pady=10,
            cursor="arrow",
        )
        bubble.insert("1.0", body_text)
        bubble.config(state="disabled")

        # 自动调整高度
        lines = body_text.count("\n") + 1
        height = min(max(lines, 2), 40)
        bubble.config(height=height)
        bubble.pack(anchor=anchor, fill="x")

        self.canvas.yview_moveto(1.0)
        return bubble

    def _add_user(self, text):
        self._add_bubble("👤 你", text, COLORS["user_bg"], COLORS["user_fg"], anchor="e")

    def _add_agent1(self, text):
        self._add_bubble("🧠 Agent-分析师", text, COLORS["a1_bg"], COLORS["a1_fg"])

    def _add_agent2(self, text):
        self._add_bubble("⚡ Agent-执行器", text, COLORS["a2_bg"], COLORS["a2_fg"])

    def _add_loading(self, text="处理中，请稍候..."):
        outer = tk.Frame(self.scroll_frame, bg=COLORS["bg"])
        outer.pack(fill="x", padx=12, pady=6)
        lbl = tk.Label(
            outer, text=f"⏳  {text}",
            bg=COLORS["loading_bg"], fg=COLORS["loading_fg"],
            font=("Consolas", 10, "italic"),
            padx=14, pady=8, anchor="w",
        )
        lbl.pack(fill="x")
        self.canvas.yview_moveto(1.0)
        return outer, lbl

    def _greet(self):
        self._add_agent1(
            "你好！我是运维分析师 🧠\n"
            "我负责理解你的运维需求，检索知识库，并制定执行方案。"
        )
        self._add_agent2(
            "你好！我是运维执行器 ⚡\n"
            "我负责执行分析师给出的命令，并把结果原原本本地汇报给你。"
        )

    # ── 发送 & 流水线 ────────────────────────────────────────
    def _on_send(self, event=None):
        text = self.input_var.get().strip()
        if not text:
            return
        self.input_var.set("")
        self.send_btn.config(state="disabled")
        self._add_user(text)

        # 加载状态
        loading_outer, loading_lbl = self._add_loading("🧠 分析师正在检索知识库并制定方案...")

        def update_loading(msg):
            self.root.after(0, lambda: loading_lbl.config(text=f"⏳  {msg}"))

        def on_agent1_done(result):
            # 销毁 loading，展示 agent1 结果
            self.root.after(0, loading_outer.destroy)
            self.root.after(0, lambda: self._add_agent1(result))
            # 新的 loading for agent2
            self._loading2_outer, self._loading2_lbl = self._add_loading("⚡ 执行器正在执行命令，请稍候...")

        def on_agent2_done(result):
            self.root.after(0, self._loading2_outer.destroy)
            self.root.after(0, lambda: self._add_agent2(result))
            self.root.after(0, lambda: self.send_btn.config(state="normal"))

        def thread_task():
            max_retry, delay = 3, 2
            for attempt in range(max_retry):
                try:
                    asyncio.run(
                        run_pipeline(
                            self.agent1, self.agent2, text,
                            on_agent1_done=lambda r: self.root.after(0, lambda r=r: on_agent1_done(r)),
                            on_agent2_done=lambda r: self.root.after(0, lambda r=r: on_agent2_done(r)),
                        )
                    )
                    return
                except Exception as e:
                    err = str(e)
                    if ("429" in err or "overloaded" in err.lower()) and attempt < max_retry - 1:
                        self.root.after(0, lambda: update_loading(f"服务繁忙，{delay}s后重试...（第{attempt+1}次）"))
                        time.sleep(delay)
                        delay *= 2
                        continue
                    # 最终失败
                    self.root.after(0, loading_outer.destroy)
                    self.root.after(0, lambda: self._add_bubble("❌ 错误", err, "#3b0a0a", "#ff7b7b"))
                    self.root.after(0, lambda: self.send_btn.config(state="normal"))
                    return

        threading.Thread(target=thread_task, daemon=True).start()


# ============================================================
# 入口
# ============================================================
async def main():
    print("正在初始化双Agent系统...")
    print(f"Hugging Face 镜像: {os.environ.get('HF_ENDPOINT', '未设置')}")
    agent1, agent2 = await create_agents()
    print("双Agent初始化完成！")

    root = tk.Tk()
    gui = ChatGUI(root, agent1, agent2)
    root.mainloop()


if __name__ == "__main__":
    asyncio.run(main())