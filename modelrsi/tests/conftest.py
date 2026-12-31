"""A tiny random Qwen3 shared by the tests (needs only the cached tokenizer)."""
import mlx.core as mx
import pytest
from huggingface_hub import snapshot_download
from mlx_lm.models import qwen3
from mlx_lm.utils import load_tokenizer

from mrsi.model import BASE, BASE_REV, Reasoner


@pytest.fixture(scope="module")
def tiny():
    from pathlib import Path
    tok = load_tokenizer(Path(snapshot_download(BASE, revision=BASE_REV, allow_patterns=["*.json", "*.txt"],
                                                ignore_patterns=["*.safetensors*"], local_files_only=True)))
    mx.random.seed(0)
    m = qwen3.Model(qwen3.ModelArgs(model_type="qwen3", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
                                    num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
                                    vocab_size=151936, max_position_embeddings=2048, rope_theta=1e6,
                                    tie_word_embeddings=True))
    mx.eval(m.parameters())
    return Reasoner(loaded=(m, tok), layers=2)
