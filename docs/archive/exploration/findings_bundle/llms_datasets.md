# LLM与数据集探索发现

## LLM模型
项目使用多种开源LLM模型，主要用于：
- 文本生成与对话任务
- 代码生成与评估（HumanEval）
- 数学推理（GSM8K）
- 多语言任务（FLAN-T5）
- 模型压缩与量化研究（TinyLlama量化变体）

## 数据集
项目使用多个标准数据集用于训练和评估：
- **ShareGPT_Vicuna_unfiltered**: 约100K条ShareGPT对话，经清洗后约53K条，用于训练Vicuna类对话模型
- **alpaca_eval**: Alpaca清洗数据集，包含指令跟随任务
- **gsm8k**: 小学数学应用题数据集，用于评估数学推理能力
- **humaneval**: 代码生成评估数据集
- **mmlu**: 多任务语言理解基准
- **wikitext_2**: 文本生成训练数据
- **starcoder_python_sample**: Python代码样本数据（约237MB JSONL文件）

## 模型列表

| 模型名称 | 类型 | 参数量 | 用途 |
|---------|------|--------|------|
| Llama-2-7b-chat-hf | 因果语言模型 | 7B | 对话任务 |
| Llama-2-7b-chat | 因果语言模型 | 7B | 对话任务 |
| Llama-3.1-8B-Instruct | 指令微调 | 8B | 聊天/推理 |
| Llama-3.2-1B | 基座模型 | 1B | 轻量级任务 |
| Llama-3.2-1B-Instruct | 指令微调 | 1B | 聊天任务 |
| Llama-3.2-3B-Instruct | 指令微调 | 3B | 聊天任务 |
| Qwen2.5-0.5B-Instruct | 指令微调 | 0.5B | 轻量级任务 |
| Qwen2.5-1.5B-Instruct | 指令微调 | 1.5B | 聊天任务 |
| Qwen2.5-3B-Instruct | 指令微调 | 3B | 聊天任务 |
| Qwen2.5-7B-Instruct | 指令微调 | 7B | 通用聊天/代码/数学 |
| Qwen3-0.6B | 基座模型 | 0.6B | 轻量级任务 |
| Qwen3-4B | 基座模型 | 4B | 通用任务 |
| Qwen3-8B | 基座模型 | 8B | 通用任务 |
| Qwen3-14B | 基座模型 | 14B | 复杂推理 |
| TinyLlama-1.1B-Chat-v1.0 | 对话模型 | 1.1B | 紧凑对话 |
| TinyLlama-1.1B-Chat-v1.0-fp4-bnb | 量化对话模型 | 1.1B | 低内存环境 |
| TinyLlama-1.1B-Chat-v1.0-nf4-bnb | 量化对话模型 | 1.1B | 低内存环境 |
| TinyLlama-1.1B-Chat-v1.0-nf4nd-bnb | 量化对话模型 | 1.1B | 低内存环境 |
| flan-t5-xl | T5指令微调 | 3B | 多语言/任务 |
| gguf_model | GGUF格式 | - | 量化部署 |

## 数据集列表

| 数据集名称 | 类型 | 说明 |
|----------|------|------|
| ShareGPT_Vicuna_unfiltered | 对话语料 | 清洗后的ShareGPT对话，约53K条，CC-BY-NC-4.0许可 |
| alpaca_eval | 指令跟随 | Alpaca清洗数据，Apache 2.0许可 |
| gsm8k | 数学推理 | 小学数学应用题 |
| humaneval | 代码生成 | Python代码生成评估（test.jsonl, 213KB） |
| mmlu | 语言理解 | 多任务基准（测试集737MB，开发集134KB） |
| wikitext_2 | 文本生成 | 训练集11MB，验证集1.2MB，测试集1.3MB |
| starcoder_python_sample | 代码样本 | Python代码JSONL数据（237MB） |

## 潜在问题/风险

1. **许可证风险**:
   - Llama 3.1系列使用Llama 3.1社区许可证，有商业使用限制（月活>7亿需特别授权）
   - TinyLlama基于SlimPajama-627B和starcoderdata训练
   - ShareGPT_Vicuna_unfiltered使用CC-BY-NC-4.0（仅非商业使用）

2. **数据质量风险**:
   - ShareGPT数据集虽经清洗，但包含"I'm sorry, but"等AI伦理过滤内容
   - 数据集存在合并冲突标记（README.md中可见<<<<<<< HEAD标记）

3. **模型下载依赖**:
   - download.py指向HuggingFace `/data/shared/llms/` 目录
   - 部分模型需通过huggingface_hub下载

4. **存储空间**:
   - MMLU数据集仅辅助训练文件达164MB
   - StarCoder Python样本达237MB
   - 多个LLM模型每个约占用数GB空间
