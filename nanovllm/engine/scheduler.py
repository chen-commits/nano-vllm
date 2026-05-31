from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        # 单次调度最多允许同时运行的序列数，控制 batch size 的上限。
        self.max_num_seqs = config.max_num_seqs
        # 单次 prefill 最多处理的 token 数，避免 prompt 太长导致一次 batch 过大。
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        # BlockManager 负责分配、释放和复用 KV cache block。
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        # waiting 保存还没有完成 prefill 的请求。
        self.waiting: deque[Sequence] = deque()
        # running 保存已经完成 prefill、正在 decode 的请求。
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        # 两个队列都为空，说明所有请求都已经生成完成。
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        # 新请求先进入 waiting 队列，等待 prefill。
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # scheduled_seqs 是本轮实际要送进模型执行的序列。
        scheduled_seqs = []
        # num_batched_tokens 只在 prefill 阶段使用，用于统计本轮已经安排了多少 prompt token。
        num_batched_tokens = 0

        # prefill 阶段：优先处理 waiting 队列中的 prompt token。
        # prefill 的目标是把 prompt 对应的 KV cache 写好，之后序列才能进入 decode 阶段。
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                # 第一次调度该序列时，需要为它分配 KV cache block。
                # can_allocate 会返回可以命中的 prefix cache block 数；
                # 返回 -1 表示当前空闲 block 不够，暂时不能调度这个序列。
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                # 已命中的 prefix cache 不需要重新计算，只调度未缓存的 token。
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                # 该序列之前做过 chunked prefill，但还没把 prompt 全部算完。
                # 这里只继续调度剩余未缓存的 token。
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                # chunked prefill 只允许发生在本轮第一个序列上。
                # 如果本轮已经放入了其他序列，就不再切分当前序列，避免 batch 组织变复杂。
                break
            if not seq.block_table:
                # 为序列建立 block_table。前 num_cached_blocks 个 block 可能来自 prefix cache，
                # 后面的 block 是新分配的物理 KV cache block。
                self.block_manager.allocate(seq, num_cached_blocks)
            # 本轮最多只调度 remaining 个 token；如果 prompt 太长，就分多轮 prefill。
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                # prompt 已经全部安排完，本轮模型执行结束后它就可以进入 decode。
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            # 只要本轮安排了 prefill，就优先返回 prefill batch。
            # 这样可以让新请求尽快建立 KV cache。
            return scheduled_seqs, True

        # decode 阶段：waiting 没有可调度请求时，才从 running 队列中取序列生成下一个 token。
        # decode 中每个序列本轮只生成 1 个 token。
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                # 如果当前序列追加 token 需要新 block，但没有空闲 block，
                # 就抢占其他 running 序列，释放它们的 KV cache。
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    # 如果没有别的序列可以抢占，只能抢占当前序列自己。
                    # 被抢占的序列会回到 waiting，之后重新 prefill。
                    self.preempt(seq)
                    break
            else:
                # KV cache 空间足够，可以安排该序列 decode 一个 token。
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                # 如果这个 token 落在一个新 block 的开头，就提前追加一个 block。
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        # 本轮被调度 decode 的序列仍然处于 running 状态。
        # extendleft(reversed(...)) 可以保持它们原来的相对顺序。
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        # 抢占的含义：释放该序列占用的 KV cache，把它放回 waiting。
        # 之后它需要重新 prefill；如果 prefix cache 仍然可命中，则可以复用部分 block。
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        # 模型执行完成后，根据采样得到的 token 更新每条序列的状态。
        for seq, token_id in zip(seqs, token_ids):
            # 将本轮新写满的 KV block 记录 hash，供后续 prefix cache 命中使用。
            self.block_manager.hash_blocks(seq)
            # 更新已缓存 token 数，并清空本轮调度 token 数。
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                # chunked prefill 尚未完成 prompt，不能追加生成 token，等待下一轮继续 prefill。
                continue
            # prefill 完成或 decode 完成后，追加模型采样出的新 token。
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                # 遇到 eos，或达到最大生成长度，序列完成；释放它占用的 KV cache。
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
