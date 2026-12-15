import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3Model
from model import NativeMultiDepthEmbeddingLoRA


def tiny():
    torch.manual_seed(42)
    return Qwen3Model(Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=36, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, use_cache=False,
    ))


def test_native_multidepth():
    torch.set_num_threads(1)
    x = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    m = NativeMultiDepthEmbeddingLoRA(tiny(), head_dropout=0.1)
    assert m.head.depths == [3, 6, 9, 12, 18, 24, 30, 36], m.head.depths
    assert m.head.feature_dim == 32 * 8
    m.encoder.enable_input_require_grads()
    m.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    m.train()
    p_z, c_z = m(x, mask, return_both=True)
    rel_z = c_z - c_z.mean(dim=0, keepdim=True) + m.head.centered.bias
    (p_z.square().mean() + 0.5 * rel_z.square().mean()).backward()
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.isfinite().all(), name
            if name.startswith('head.'):
                assert p.grad.abs().sum() > 0, name
    torch.optim.AdamW(m.parameters(), lr=1e-3).step()
    m.eval()
    yp, yc = m(x, mask, return_both=True)
    yp0, yc0 = m(x[:1, :2], mask[:1, :2], return_both=True)
    torch.testing.assert_close(yp[:1], yp0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(yc[:1], yc0, atol=1e-5, rtol=1e-5)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        m.encoder.save_pretrained(d, save_embedding_layers=False)
        torch.save(m.head.state_dict(), d / 'head.pt')
        reloaded = NativeMultiDepthEmbeddingLoRA(tiny(), head_dropout=0.1, adapter=d).eval()
        rp, rc = reloaded(x, mask, return_both=True)
        torch.testing.assert_close(yp, rp)
        torch.testing.assert_close(yc, rc)
    print('native_multidepth OK', m.head.depths, 'feature_dim', m.head.feature_dim)


if __name__ == '__main__':
    test_native_multidepth()
