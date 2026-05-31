import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        # 只保留 Config 中定义过的参数，避免用户传入的其他 kwargs 干扰初始化。
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        # Sequence 使用类变量记录 block 大小，保证序列计算 block 数时和 KV cache 一致。
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        # tensor_parallel_size > 1 时，rank 1 及之后的 worker 进程在后台启动。
        # rank 0 留在当前进程中，作为主进程接收调度请求并广播给其他 rank。
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        # rank 0 的 ModelRunner 负责实际返回采样结果。
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        # 进程退出时释放 CUDA/distributed/shared memory 等资源。
        atexit.register(self.exit)

    def exit(self):
        # 通知所有 ModelRunner 退出，并等待子进程结束。
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        # generate 既支持字符串 prompt，也支持已经 tokenized 的 token id 列表。
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        # 每个请求都封装成 Sequence，交给 Scheduler 管理生命周期。
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        # schedule 返回本轮要执行的序列，以及本轮是 prefill 还是 decode。
        seqs, is_prefill = self.scheduler.schedule()
        # prefill 统计本轮处理的 prompt token 数；decode 每条序列只生成一个 token。
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # postprocess 会追加新 token、更新 KV cache 状态，并释放已完成序列。
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        # Scheduler 中没有 waiting/running 序列时，说明本轮 generate 结束。
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            # 单个 SamplingParams 会复用到所有 prompt 上。
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        # 持续 step，直到 Scheduler 中所有请求都完成。
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        # seq_id 保证返回顺序和输入 prompt 顺序一致。
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
