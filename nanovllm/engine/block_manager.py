from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        # ref_count 记录该 block 被多少条序列引用；prefix cache 命中时可能共享 block。
        self.ref_count = 0
        # hash 用于判断这个 block 是否可以作为 prefix cache 被后续请求复用。
        self.hash = -1
        # 保存 block 内 token，hash 相同后还会对 token 做一次确认，避免哈希碰撞。
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        # 新分配的 block 默认由当前序列持有一次引用。
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        # 所有物理 KV cache block 的元数据。
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # prefix hash 到 block_id 的映射，用来快速查找可复用的 cache block。
        self.hash_to_block_id: dict[int, int] = dict()
        # 空闲 block 队列，分配时从左侧取，释放时放回右侧。
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # 当前正在被序列使用的 block 集合。
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        # block hash 会把前一个 block 的 hash 也纳入计算，
        # 这样相同 token block 位于不同前缀后面时不会被错误复用。
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        # 分配一个空闲物理 block，并清理它旧的 prefix cache 索引。
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        # block 引用计数归零后，重新放回空闲队列。
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> int:
        # 尝试为一条新序列分配 block，同时统计能命中的 prefix cache block 数。
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        # 只检查完整 block，最后一个未满 block 不做 prefix cache 复用。
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                # 已在使用的 cached block 可以增加引用计数，不需要额外空闲 block。
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        # 为序列构建 block_table：先挂接命中的 cached block，再分配新 block。
        assert not seq.block_table
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                # 这个 cached block 当前没有被使用，但还保留在 free 队列中。
                # 重新使用时需要从 free 队列移除，并放入 used 集合。
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        # prefix cache 命中的 token 已经有 KV cache，不需要重新 prefill。
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        # 释放序列持有的所有 block。共享 block 只有引用计数归零时才真正回收。
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        # 追加 token 时，只有当新 token 会落到新 block 的第一个位置时才需要额外 block。
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        # 如果当前 decode token 需要新 block，就把新 block 追加到该序列的 block_table。
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        # 将本轮刚写满的完整 block 计算 hash，加入 prefix cache 索引。
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
