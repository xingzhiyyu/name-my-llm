"""Native Qwen3-Embedding-8B 8-depth last-token LoRA with plain + centered heads."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import Qwen3Model

RELATIVE_DEPTHS = (2, 4, 6, 8, 12, 16, 20, 24)
TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def selected_depths(layers: int):
    values = tuple(math.ceil(d * layers / 24) for d in RELATIVE_DEPTHS)
    if len(set(values)) != 8 or values[-1] != layers:
        raise ValueError(f'Expected 8 distinct depths ending at {layers}, got {values}')
    return list(values)


class MultiDepthHead(nn.Module):
    def __init__(self, width: int, depths: list[int], head_dropout: float = 0.1, classes: int = 18):
        super().__init__()
        self.depths = list(depths)
        self.width = int(width)
        self.feature_dim = self.width * len(self.depths)
        self.norms = nn.ModuleList([nn.LayerNorm(self.width) for _ in self.depths])
        self.dropout = nn.Dropout(head_dropout)
        self.plain = nn.Linear(self.feature_dim, classes)
        self.centered = nn.Linear(self.feature_dim, classes)
        self.centered.load_state_dict(self.plain.state_dict())

    def start_official_finish(self):
        self.centered.load_state_dict(self.plain.state_dict())

    def fuse(self, last_vecs: list[torch.Tensor]) -> torch.Tensor:
        assert len(last_vecs) == len(self.depths)
        # Final layer is the native L2-normalized embedding; all 8 depths get trainable LN.
        parts = [v.float() for v in last_vecs[:-1]]
        parts.append(F.normalize(last_vecs[-1].float(), dim=-1))
        return torch.cat([norm(v) for norm, v in zip(self.norms, parts)], dim=-1)

    def forward(self, last_vecs: list[torch.Tensor], return_both: bool = False):
        h = self.dropout(self.fuse(last_vecs))
        plain_logits = self.plain(h)
        if return_both:
            return plain_logits, self.centered(h)
        return plain_logits


class NativeMultiDepthEmbeddingLoRA(nn.Module):
    def __init__(self, base, head_dropout: float = 0.1, adapter=None):
        super().__init__()
        n = int(base.config.num_hidden_layers)
        depths = selected_depths(n)
        self.head = MultiDepthHead(int(base.config.hidden_size), depths, head_dropout=head_dropout)
        if adapter is not None:
            self.encoder = PeftModel.from_pretrained(base, str(adapter))
            self.head.load_state_dict(torch.load(adapter / 'head.pt', map_location='cpu', weights_only=True))
        else:
            config = LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias='none',
                target_modules=TARGET_MODULES,
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.encoder = get_peft_model(base, config)

    def forward(self, input_ids, attention_mask, return_both: bool = False):
        valid = attention_mask.bool()
        if not valid.any(dim=1).all():
            raise ValueError('Empty attention mask')
        last_pos = (torch.arange(valid.shape[1], device=valid.device)[None] * valid).max(dim=1).values
        row_idx = torch.arange(valid.shape[0], device=valid.device)

        last_vecs = []

        def keep(_block, _args, output):
            x = output[0] if isinstance(output, tuple) else output
            last_vecs.append(x[row_idx, last_pos])

        layers = self.encoder.get_base_model().layers
        hooks = [layers[d - 1].register_forward_hook(keep) for d in self.head.depths[:-1]]
        try:
            final_h = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).last_hidden_state
            last_vecs.append(final_h[row_idx, last_pos])
        finally:
            for hook in hooks:
                hook.remove()
        return self.head(last_vecs, return_both=return_both)


def backbone(path, quant='int8_ao', device=0):
    if quant == 'bf16':
        base = Qwen3Model.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation='sdpa',
            use_cache=False, local_files_only=True, device_map={'': device},
        )
        base.requires_grad_(False)
        return base

    if quant == 'int8_bnb':
        import bitsandbytes as bnb
        from transformers import BitsAndBytesConfig
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
        base = Qwen3Model.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation='sdpa',
            quantization_config=qcfg, use_cache=False, local_files_only=True,
            device_map={'': device},
        )
        base.requires_grad_(False)
        n_q = sum(1 for m in base.modules() if isinstance(m, bnb.nn.Linear8bitLt))
        if n_q == 0:
            raise RuntimeError('bitsandbytes Linear8bitLt was not applied')
        print(f'Quantized (int8_bnb) linear projections: {n_q}', flush=True)
        return base

    if quant in ('fp8', 'int8_ao'):
        from transformers import TorchAoConfig
        from torchao.quantization import Float8WeightOnlyConfig, Int8WeightOnlyConfig
        qcfg = TorchAoConfig(quant_type=Float8WeightOnlyConfig() if quant == 'fp8' else Int8WeightOnlyConfig())
        base = Qwen3Model.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation='sdpa',
            quantization_config=qcfg, use_cache=False, local_files_only=True,
            device_map={'': device},
        )
        base.requires_grad_(False)
        q_layers = [
            name for name, m in base.named_modules()
            if isinstance(m, nn.Linear) and (
                type(m.weight).__name__ != 'Parameter'
                or (hasattr(m.weight, 'data') and type(m.weight.data).__name__ != 'Tensor')
            )
        ]
        if not q_layers:
            raise RuntimeError(f'TorchAO quantization ({quant}) was not applied to linear weights')
        print(f'Quantized ({quant}) linear projections: {len(q_layers)}', flush=True)
        return base

    raise ValueError(f'Unsupported quant mode: {quant}')


def build_model(path, quant='int8_ao', head_dropout=0.1, adapter=None, device=0):
    base = backbone(path, quant=quant, device=device)
    model = NativeMultiDepthEmbeddingLoRA(base, head_dropout=head_dropout, adapter=adapter)
    dev = base.embed_tokens.weight.device
    model.head.to(dev)
    for name, param in model.encoder.named_parameters():
        if param.requires_grad and 'lora_' not in name:
            raise RuntimeError(f'Unexpected trainable backbone parameter: {name}')
    lora_count = sum(1 for n, p in model.encoder.named_parameters() if p.requires_grad and 'lora_' in n)
    expected = base.config.num_hidden_layers * len(TARGET_MODULES) * 2
    if adapter is None and lora_count != expected:
        raise RuntimeError(f'Expected {expected} LoRA tensors, got {lora_count}')
    if adapter is not None:
        model.eval()
    return model
