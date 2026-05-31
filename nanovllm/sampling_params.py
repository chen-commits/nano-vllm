from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    # temperature 控制采样随机性；越大越随机，越小越集中。
    temperature: float = 1.0
    # 每条请求最多生成的 completion token 数。
    max_tokens: int = 64
    # True 时即使采到 eos 也继续生成，直到 max_tokens。
    ignore_eos: bool = False

    def __post_init__(self):
        # 当前 Sampler 只实现了基于温度的随机采样，没有实现 temperature=0 的贪心采样。
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
