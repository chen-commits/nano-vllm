from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    # Attention 前向需要知道当前是 prefill 还是 decode，两者调用的 FlashAttention 接口不同。
    is_prefill: bool = False
    # varlen attention 的 query/key 累积长度，只在 prefill 阶段使用。
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    # slot_mapping 表示新产生的 K/V 应写入 KV cache 的哪个位置。
    slot_mapping: torch.Tensor | None = None
    # decode 阶段每条序列的上下文长度。
    context_lens: torch.Tensor | None = None
    # 逻辑 block 到物理 KV cache block 的映射表。
    block_tables: torch.Tensor | None = None

# 使用模块级全局 Context，避免在每一层 attention 调用时层层传递大量元数据。
_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    global _CONTEXT
    # ModelRunner 在每次模型前向前设置当前 batch 的 attention 元数据。
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context():
    global _CONTEXT
    # 一次 run 结束后清空上下文，避免下一轮误用旧的 attention 元数据。
    _CONTEXT = Context()
