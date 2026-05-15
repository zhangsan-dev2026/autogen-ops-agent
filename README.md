# AutoGen-Ops-Agent：基于 AutoGen 的智能运维助手

基于微软 AutoGen 0.7 框架开发的 Win11 智能运维助手，采用双 Agent 串行流水线架构，实现从"人工排查"到"AI自动分析+执行"的模式转变。

## 架构设计

```
用户提问 → Agent-分析师（意图分析 + RAG检索 + 生成方案）→ Agent-执行器（提取命令 + 执行 + 汇报结果）
```

## 技术栈

- **框架**：AutoGen 0.7（autogen-agentchat + autogen-ext + autogen-core）
- **大模型**：Kimi moonshot-v1-32k（OpenAI 兼容 API）
- **RAG**：ChromaDB 向量数据库 + Sentence-Transformers（all-MiniLM-L6-v2）
- **GUI**：Tkinter 暗色主题桌面应用（1080×750）
- **运行环境**：Windows 11 + PowerShell

## 核心功能

- **双 Agent 协作**：分析师负责意图理解和知识库检索，执行器负责命令执行和结果汇报
- **RAG 知识库**：ChromaDB 持久化存储运维知识，检索参数 k=3、相似度阈值 0.4
- **工具封装**：FunctionTool 封装 PowerShell 执行器，支持 UTF-8 编码、55秒超时保护
- **Prompt 工程**：结构化系统提示词，约束输出格式（需求/依据/命令/风险）
- **异常处理**：API 限流指数退避重试（2s/4s/8s）、命令执行超时保护
- **GUI 界面**：Tkinter 暗色主题，通过回调函数实时展示双 Agent 协作流程

## 项目结构

```
autogen_demo/
├── main.py              # 主程序入口
├── test.py              # 测试脚本
├── test_api.py          # API 测试
├── test_run.py          # 运行测试
├── test_simple.py       # 简单测试
├── requirements.txt     # 依赖列表
├── docs/
│   └── 运维故障手册.md    # RAG 知识库文档
└── win_ops/             # 运维工具模块
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

创建 `.env` 文件，填入你的 API 密钥：

```env
KIMI_API_KEY=your_api_key_here
KIMI_BASE_URL=https://api.moonshot.cn/v1
KIMI_MODEL=moonshot-v1-32k
```

### 3. 运行

```bash
python main.py
```

## 项目收获

- 掌握 Prompt 工程核心方法（CoT、角色定义、输出约束）
- 理解对话数据质量对模型输出效果的影响
- 积累模型评测和问题定位的实操经验
- 熟悉 RAG 检索增强生成的完整链路
