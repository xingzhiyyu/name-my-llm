import math

import torch
from torch import nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import Gemma4UnifiedForConditionalGeneration


class Readout(nn.Module):
    def __init__(self, width, depths, mode):
        super().__init__()
        self.mode = mode
        self.depths = depths
        self.weight = nn.Parameter(torch.empty(18, width))
        nn.init.normal_(self.weight, std=.02)
        if mode != 'mean':
            self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in depths)
            self.mix = nn.Parameter(torch.zeros(len(depths)))
            self.gate = nn.Linear(width, 1, bias=False)
            nn.init.zeros_(self.gate.weight)
            self.log_scale = nn.Parameter(torch.tensor(math.log(20.)))

    def forward(self, states, mask):
        valid = mask.bool()
        if self.mode == 'mean':
            h = states[-1].masked_fill(~valid[..., None], 0)
            return F.linear(h.sum(1, dtype=torch.float32) / valid.sum(1, keepdim=True), self.weight)
        h = sum(w * norm(x) for w, norm, x in zip(self.mix.softmax(0), self.norms, states))
        score = self.gate(h).squeeze(-1).float().masked_fill(~valid, -torch.inf)
        pooled = (h * score.softmax(-1).unsqueeze(-1)).sum(1)
        cosine = F.linear(F.normalize(pooled), F.normalize(self.weight))
        return self.log_scale.clamp(0, math.log(100.)).exp() * cosine.float()


class Classifier(nn.Module):
    def __init__(self, base, mode='depth', adapter=None):
        super().__init__()
        n = base.config.num_hidden_layers
        depths = [n] if mode == 'mean' else [round(i*n/6) for i in range(1, 7)]
        self.head = Readout(base.config.hidden_size, depths, mode)
        if adapter:
            self.encoder = PeftModel.from_pretrained(base, str(adapter))
            self.head.load_state_dict(torch.load(adapter/'head.pt', map_location='cpu', weights_only=True))
        else:
            config = LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, bias='none',
                                target_modules=['q_proj','k_proj','v_proj','o_proj',
                                                'up_proj','gate_proj','down_proj'])
            self.encoder = get_peft_model(base, config)

    def forward(self, input_ids, attention_mask):
        # Capture just the selected blocks. Remove hooks before backward recomputation.
        states = []
        def keep(block, args, output):
            states.append(output[0] if isinstance(output, tuple) else output)
        layers = self.encoder.get_base_model().layers
        hooks = [layers[d-1].register_forward_hook(keep) for d in self.head.depths[:-1]]
        try:
            states.append(self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                       use_cache=False).last_hidden_state)
        finally:
            for hook in hooks:
                hook.remove()
        assert len(states) == len(self.head.depths)
        return self.head(states, attention_mask)


def backbone(path):
    wrapper = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        str(path), dtype=torch.bfloat16, attn_implementation='sdpa',
        local_files_only=True, device_map={"": "cpu"})
    text = wrapper.model.language_model
    text.config.use_cache = False
    return text.requires_grad_(False)
