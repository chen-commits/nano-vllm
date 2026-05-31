import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    # 默认加载方式：权重名称和形状完全对应，直接拷贝。
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    # 某些层在实现中被合并，例如 q/k/v 合成 qkv_proj，需要通过映射表特殊加载。
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:
                        # 命中合并层：把 HuggingFace 原始权重名替换为本项目的参数名，
                        # 并把 shard_id 传给该参数自己的 weight_loader。
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    # 普通层：优先使用参数自带的 weight_loader，否则直接拷贝。
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
