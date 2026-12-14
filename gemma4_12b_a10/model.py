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


def backbone(path, device=0):
    """Quantize directly on the target device, without materializing 12B BF16 on CUDA."""
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_storage=torch.uint8,
    )
    wrapper = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        str(path), dtype=torch.bfloat16, attn_implementation='sdpa',
        quantization_config=quant, local_files_only=True, device_map={"": device})
    text = wrapper.model.language_model
    # Transformers marks the outer multimodal model. PEFT dispatches on the extracted text model.
    text.is_loaded_in_4bit = True
    text.is_quantized = True
    text.quantization_method = wrapper.quantization_method
    text.hf_quantizer = wrapper.hf_quantizer
    text.config.quantization_config = quant
    text.config.use_cache = False
    text.requires_grad_(False)
    layers = [m for m in text.modules() if isinstance(m, bnb.nn.Linear4bit)]
    if not layers or not all(m.weight.quant_state is not None and
                             m.weight.quant_state.quant_type == 'nf4' and
                             m.weight.quant_state.nested for m in layers):
        raise RuntimeError('NF4 double quantization was not applied to the Gemma text model')
    print('NF4 double-quantized projections:',len(layers))
    return text


def build_model(path, mode='depth', adapter=None, device=0):
    from peft.tuners.lora.bnb import Linear4bit as Lora4bit
    base = backbone(path, device)
    model = Classifier(base, mode, adapter)
    model.head.to(base.embed_tokens.weight.device)
    if not any(isinstance(mod, Lora4bit) for mod in model.encoder.modules()):
        raise RuntimeError('Missing PEFT 4-bit LoRA layers')
    for name, param in model.encoder.named_parameters():
        if param.requires_grad and 'lora_' not in name:
            raise RuntimeError(f'Unexpected trainable backbone parameter {name}')
    if adapter is not None:
        model.eval()
    return model
