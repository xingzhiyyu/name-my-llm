"""WeMM text-only encoder and low-rank adaptation for answer authorship."""
import inspect
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

# Force the PyTorch path even when the training machine also has FLA installed.
REFERENCE_GDN = inspect.unwrap(q35.torch_chunk_gated_delta_rule)
REFERENCE_CONV = inspect.unwrap(q35.causal_conv1d_fn)


def fast_conv(x, weight, bias, activation=None, **kwargs):
    from fla.modules.causal_conv1d import causal_conv1d
    y, _ = causal_conv1d(x.transpose(1, 2).contiguous(), weight, bias, activation=activation)
    return y.transpose(1, 2)


class Inputs:
    def __init__(self, base):
        self.tok = Tokenizer.from_file(str(Path(base) / 'tokenizer.json'))
        self.eos_token_id = self.tok.token_to_id('<|endoftext|>')
        self.end = self.tok.encode('<|im_end|><embedding>', add_special_tokens=False).ids
        assert len(self.end) == 2 and self.eos_token_id is not None

    def encode(self, texts):
        batch = self.tok.encode_batch(['<|im_start|>user\n' + s + '<|im_end|><embedding>'
                                       for s in texts], add_special_tokens=False)
        for encoding in batch:
            ids = encoding.ids
            assert ids[-2:] == self.end
            yield torch.tensor(ids if len(ids) <= 1024 else ids[:768] + ids[-256:])


class Int8Linear(nn.Module):
    """Weight-only INT8 per 128 input channels. Decode one matrix at a time."""
    def __init__(self, weight):
        super().__init__()
        self.shape = weight.shape
        x = weight.reshape(-1, 128).float()
        scale = x.abs().amax(dim=1, keepdim=True).clamp_min_(1e-5).div_(127)
        self.register_buffer('values', x.div_(scale).round_().clamp_(-127, 127).to(torch.int8))
        self.register_buffer('scale', scale.half())

    def forward(self, x):
        weight = self.values.half().mul_(self.scale).view(self.shape)
        return F.linear(x.half(), weight)


class Adapted(nn.Module):
    def __init__(self, base, n_in, n_out, rank=16):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rank, n_in, device='cuda'))
        self.b = nn.Parameter(torch.zeros(n_out, rank, device='cuda'))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        z = F.dropout(x, p=.05, training=self.training)
        delta = F.linear(F.linear(z, self.a), self.b)
        return self.base(x) + 2 * delta


def backbone(base, quant=False, *, synthetic=False):
    path = Path(base)
    cfg = q35.Qwen3_5TextConfig(**json.loads((path / 'config.json').read_text())['text_config'])
    cfg.use_cache = False
    cfg._attn_implementation = 'sdpa'
    if quant:
        q35.torch_chunk_gated_delta_rule = REFERENCE_GDN
        q35.causal_conv1d_fn = REFERENCE_CONV
    else:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        q35.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
        q35.causal_conv1d_fn = fast_conv
    with torch.device('meta'):
        model = q35.Qwen3_5TextModel(cfg)
    model.rotary_emb = q35.Qwen3_5TextRotaryEmbedding(cfg).cuda()
    dtype = torch.float16 if quant else torch.bfloat16
    def install(weights):
        for name, param in list(model.named_parameters()):
            path, attr = name.rsplit('.', 1)
            layer = model.get_submodule(path)
            if synthetic:
                w = torch.randn(param.shape, device='cuda', dtype=dtype).mul_(.008)
                if name.endswith('linear_attn.norm.weight'):
                    w.fill_(1.)
            else:
                w = weights.get_tensor('model.language_model.' + name)
                assert w.shape == param.shape, name
                w = w.to(device='cuda', dtype=dtype)
            if isinstance(layer, nn.Linear) and layer.out_features >= 128:
                assert attr == 'weight' and layer.bias is None
                if quant:
                    op = Int8Linear(w)
                else:
                    layer.weight = nn.Parameter(w, requires_grad=False)
                    op = layer
                adapted = Adapted(op, layer.in_features, layer.out_features)
                if quant:
                    adapted.half()
                model.set_submodule(path, adapted)
            else:
                setattr(layer, attr, nn.Parameter(w, requires_grad=False))
    if synthetic:
        install(None)
    else:
        with safe_open(path / 'model.safetensors', framework='pt', device='cpu') as f:
            install(f)
    assert not any(v.is_meta for v in (*model.parameters(), *model.buffers()))
    return model


class Head(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Parameter(torch.tensor(0.))
        self.weight = nn.Parameter(torch.randn(18, width) * .02)
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.)))

    def forward(self, h, mask, features=False):
        with torch.autocast('cuda', enabled=False):
            lengths = mask.sum(1)
            last = h[torch.arange(len(h), device=h.device), lengths-1].float()
            mean = h.masked_fill(~mask.bool().unsqueeze(2), 0).sum(1, dtype=torch.float32) / lengths[:, None]
            z = torch.lerp(F.normalize(mean), F.normalize(last), self.gate.sigmoid())
            z = F.normalize(self.norm(z))
            if features:
                return z
            return self.log_scale.clamp(0, math.log(100)).exp() * F.linear(z, F.normalize(self.weight))


class Classifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = Head(encoder.config.hidden_size).cuda()

    def forward(self, ids, mask, features=False):
        h = self.encoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return self.head(h, mask, features)

    def adapter(self):
        return {k: p.detach() for k, p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def restore(self, path):
        dst = self.adapter()
        state = torch.load(path, weights_only=True, map_location='cpu')
        assert dst.keys() == state.keys()
        for k, v in dst.items():
            v.copy_(state[k])
