import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    # HuggingFace 模型目录，里面需要包含 config.json、tokenizer 和 safetensors 权重。
    model: str
    # prefill 阶段单个 batch 允许处理的最大 token 数。
    max_num_batched_tokens: int = 16384
    # 单次调度最多并发的序列数。
    max_num_seqs: int = 512
    # 推理时允许的最大上下文长度，会和模型自身 max_position_embeddings 取较小值。
    max_model_len: int = 4096
    # 允许 KV cache 使用的 GPU 显存比例。
    gpu_memory_utilization: float = 0.9
    # tensor parallel 并行度，通常等于使用的 GPU 数。
    tensor_parallel_size: int = 1
    # True 表示禁用 CUDA graph，全部用 eager 模式执行。
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    # eos 会在 tokenizer 初始化后写入。
    eos: int = -1
    # paged KV cache 的 block 大小。
    kvcache_block_size: int = 256
    # KV cache block 数量会在 ModelRunner 根据显存动态计算。
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        # 这里加载 HuggingFace config，用于后续构建 Qwen3 模型结构。
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
