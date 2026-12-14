import tempfile
from pathlib import Path

import torch
from transformers import Gemma4UnifiedTextConfig, Gemma4UnifiedTextModel
from model import Classifier


def tiny():
    torch.manual_seed(42)
    return Gemma4UnifiedTextModel(Gemma4UnifiedTextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, global_head_dim=8, use_cache=False))


def test_readout():
    torch.set_num_threads(1)
    x = torch.tensor([[1,2,3,4],[4,3,2,1]])
    mask = torch.tensor([[1,1,0,0],[1,1,1,1]])
    for mode in ['mean', 'depth']:
        m = Classifier(tiny(), mode)
        m.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        m.train()
        m(x, mask).square().mean().backward()
        for name, p in m.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all(), name
                if name.startswith('head.'):
                    assert p.grad.abs().sum() > 0, name
        torch.optim.AdamW(m.parameters(), lr=.001).step()
        m.eval()
        y = m(x, mask)
        torch.testing.assert_close(y[:1], m(x[:1,:2],mask[:1,:2]), atol=1e-5, rtol=1e-5)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            m.encoder.save_pretrained(d, save_embedding_layers=False)
            torch.save(m.head.state_dict(), d/'head.pt')
            reloaded = Classifier(tiny(), mode, d).eval()
            torch.testing.assert_close(y, reloaded(x,mask))
        print(mode, 'OK')


if __name__ == '__main__':
    test_readout()


def test_wrapper():
    from transformers import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration
    from model import build_model
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Gemma4UnifiedConfig(text_config=tiny().config)
        Gemma4UnifiedForConditionalGeneration(cfg).save_pretrained(tmp)
        device = 0 if torch.cuda.is_available() else "cpu"
        model = build_model(tmp, device=device)
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        x = torch.tensor([[3,5,4,6]], device=model.head.weight.device)
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            logits = model(x,torch.ones_like(x))
        assert logits.shape == (1,18) and logits.isfinite().all()
        logits.sum().backward()
        assert model.head.gate.weight.grad is not None
        print("Gemma NF4 + BF16 OK")


if __name__ == '__main__':
    test_wrapper()
