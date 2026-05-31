from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    # block_size 由 LLMEngine 根据 Config 设置，用来把 token 序列映射到 KV cache block。
    block_size = 256
    # counter 为每条请求分配递增 id，最后用于按输入顺序恢复输出。
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        # token_ids 会随着生成过程不断追加，因此这里拷贝一份，避免修改外部传入列表。
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        # prompt 长度固定不变；completion_token_ids 通过它切片得到。
        self.num_prompt_tokens = len(token_ids)
        # 已经写入或命中 KV cache 的 token 数。
        self.num_cached_tokens = 0
        # 本轮 schedule 安排给模型执行的 token 数。
        self.num_scheduled_tokens = 0
        # True 表示还处于 prompt prefill；False 表示进入逐 token decode。
        self.is_prefill = True
        # 逻辑序列到物理 KV cache block 的映射表。
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        # 当前总 token 数减去 prompt token 数，就是已经生成的 token 数。
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        # 向上取整计算当前序列需要多少个 KV cache block。
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        # 最后一个 block 中已经使用的 token 数，用于计算新 token 写入 cache 的位置。
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        # 返回第 i 个逻辑 block 对应的 token 切片。
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        # decode 或 prefill 完成后，把模型采样出的新 token 追加到序列末尾。
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        # Sequence 会被 pickle 到其他 tensor parallel worker。
        # prefill 需要完整 token_ids；decode 只需要 last_token，减少进程间传输量。
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        # 与 __getstate__ 对应：worker 侧恢复执行所需的最小状态。
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
