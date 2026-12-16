import json
import os
import shutil
import threading
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from iris3b.config import TextEncoderConfig
from iris3b.text.qwen3_vl import _PROMPT_PREFIX, _PROMPT_SUFFIX
from iris_metal import text as text_module
from iris_metal.text import StreamingQwen3VLEncoder

transformers = pytest.importorskip("transformers")
QWEN = "Qwen/Qwen3-VL-4B-Instruct"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]


@pytest.fixture(scope="module")
def tokenizer_dir():
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(QWEN, allow_patterns=TOKENIZER_FILES, local_files_only=True)
    except Exception:
        pytest.skip("the Qwen3-VL tokenizer is not in the local Hugging Face cache")


def _tiny_text_model(tmp_path, tokenizer_dir, head_dim=16):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    text_config = {
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 5,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "vocab_size": 151936,
        "rope_scaling": {
            "rope_type": "default",
            "mrope_section": [head_dim // 4, head_dim // 8, head_dim // 8],
            "mrope_interleaved": True,
        },
        "rope_theta": 5e6,
    }
    torch.manual_seed(0)
    model = Qwen3VLTextModel(Qwen3VLTextConfig(**text_config)).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 0.02)  # norms start at exactly 1
    weights = {f"model.language_model.{k}": v.contiguous() for k, v in model.state_dict().items()}
    save_file(weights, tmp_path / "model.safetensors")
    weight_map = dict.fromkeys(weights, "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text_config}))
    for name in TOKENIZER_FILES:
        shutil.copy(Path(tokenizer_dir) / name, tmp_path / name)
    return model


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize(
    "shard", ["../other.safetensors", "/other.safetensors", "..\\other.safetensors", ".", ".."]
)
def test_streaming_rejects_shard_traversal_before_opening_weights(tmp_path, monkeypatch, local, shard):
    config = {
        "hidden_size": 64,
        "num_hidden_layers": 5,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5e6,
    }
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config}))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.language_model.embed_tokens.weight": shard}})
    )
    if not local:
        monkeypatch.setattr(text_module, "cached_snapshot", lambda *args, **kwargs: None)
        monkeypatch.setattr(text_module, "snapshot_download", lambda *args, **kwargs: str(tmp_path))
    monkeypatch.setattr(text_module, "read_header", lambda *args, **kwargs: pytest.fail("opened weight"))
    cfg = TextEncoderConfig(
        pretrained=str(tmp_path) if local else QWEN, dim=64, max_length=24, hidden_layers=[1]
    )
    with pytest.raises(ValueError, match="flat shard files"):
        StreamingQwen3VLEncoder(cfg, torch.device("cpu"))


def test_streaming_encoder_matches_padded_transformers_forward(tmp_path, tokenizer_dir):
    model = _tiny_text_model(tmp_path, tokenizer_dir)
    cfg = TextEncoderConfig(pretrained=str(tmp_path), dim=64, max_length=24, hidden_layers=[1, 3, 4])
    encoder = StreamingQwen3VLEncoder(cfg, torch.device("cpu"), dtype=torch.float32)
    texts = ["a red fox in fresh snow", ""]
    actual = encoder.encode(texts)

    # the upstream recipe: template, right padding to max_length, attention mask
    tok = encoder.tokenizer
    prefix = tok.encode(_PROMPT_PREFIX, add_special_tokens=False)
    suffix = tok.encode(_PROMPT_SUFFIX, add_special_tokens=False)
    width = len(prefix) + cfg.max_length
    ids = torch.full((len(texts), width), tok.pad_token_id or 0)
    attention = torch.zeros(len(texts), width, dtype=torch.long)
    for row, text in enumerate(texts):
        seq = prefix + tok.encode(text, add_special_tokens=False) + suffix
        ids[row, : len(seq)] = torch.tensor(seq)
        attention[row, : len(seq)] = 1
    with torch.no_grad():
        hidden = model(input_ids=ids, attention_mask=attention, output_hidden_states=True).hidden_states
    mask = attention[:, len(prefix) :]
    expected = torch.stack([hidden[layer][:, len(prefix) :] for layer in cfg.hidden_layers], dim=2)
    expected = expected * mask[:, :, None, None]

    assert torch.equal(actual.mask, mask)
    torch.testing.assert_close(actual.embeddings, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or os.environ.get("IRIS_SKIP_GPU_TESTS") == "1",
    reason="needs an Apple Silicon GPU",
)
def test_streaming_error_waits_and_releases_shard_storage(tmp_path, tokenizer_dir, monkeypatch):
    _tiny_text_model(tmp_path, tokenizer_dir)
    cfg = TextEncoderConfig(pretrained=str(tmp_path), dim=64, max_length=24, hidden_layers=[1, 3, 4])
    encoder = StreamingQwen3VLEncoder(cfg, torch.device("mps"))

    def fail(*args):
        assert encoder._sources and encoder._readers
        raise RuntimeError("interrupted layer")

    original = encoder._layer
    monkeypatch.setattr(encoder, "_layer", fail)
    with pytest.raises(RuntimeError, match="interrupted layer"):
        encoder.encode(["a fox"])
    assert not encoder._sources and not encoder._readers
    monkeypatch.setattr(encoder, "_layer", original)
    result = encoder.encode(["a fox"])
    assert torch.isfinite(result.embeddings).all()
    assert not encoder._sources and not encoder._readers


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available() or os.environ.get("IRIS_SKIP_GPU_TESTS") == "1",
                reason="needs an Apple Silicon GPU",
            ),
        ),
    ],
)
@pytest.mark.parametrize("head_dim", [16, 128])
def test_streaming_encoder_stops_between_layers_and_stays_exact(tmp_path, tokenizer_dir, device, head_dim):
    model = _tiny_text_model(tmp_path, tokenizer_dir, head_dim)
    if head_dim == 128:
        # A split layer still has one upload and must preserve the exact
        # unpadded BF16 decoder states even across cancellation and retry.
        shards = {"mlp.safetensors": {}, "model.safetensors": {}}
        weight_map = {}
        for key, tensor in model.state_dict().items():
            name = f"model.language_model.{key}"
            shard = "mlp.safetensors" if ".mlp." in key else "model.safetensors"
            weight_map[name] = shard
            shards[shard][name] = tensor.bfloat16().contiguous()
        for shard, weights in shards.items():
            save_file(weights, tmp_path / shard)
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    cfg = TextEncoderConfig(pretrained=str(tmp_path), dim=64, max_length=24, hidden_layers=[1, 3, 4])
    encoder = StreamingQwen3VLEncoder(cfg, torch.device(device))
    texts = ["a fox fox fox", ""]
    expected = encoder.encode(texts)
    # Convert only checkpoint weights. The decoder generates RoPE frequencies
    # in FP32, and rounding those buffers changes the reference.
    model.load_state_dict({k: v.bfloat16() for k, v in model.state_dict().items()}, assign=True)
    model.to(device)
    for row, seq in enumerate(encoder._token_ids(texts)):
        ids = torch.tensor([seq], device=device)
        with torch.no_grad():
            hidden = model(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states
        for i, layer in enumerate(cfg.hidden_layers):
            reference = hidden[layer][0, len(encoder._prefix) :].cpu()
            actual = expected.embeddings[row, : len(reference), i]
            assert actual.view(torch.int16).equal(reference.view(torch.int16))
    reads = []

    def stop_at_third_layer():
        reads.append(1)
        if len(reads) == 3:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        encoder.encode(texts, raise_if_cancelled=stop_at_third_layer)
    assert len(reads) == 3 and not encoder._buffers and not encoder._sources and not encoder._readers
    actual = encoder.encode(texts, raise_if_cancelled=lambda: None)
    assert actual.embeddings.view(torch.int16).equal(expected.embeddings.view(torch.int16))
    assert actual.mask.equal(expected.mask)


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or os.environ.get("IRIS_SKIP_GPU_TESTS") == "1",
    reason="needs an Apple Silicon GPU",
)
def test_streaming_encoder_reuses_mps_layer_buffers_and_clears_after_encode(
    tmp_path, tokenizer_dir, monkeypatch
):
    _tiny_text_model(tmp_path, tokenizer_dir)
    cfg = TextEncoderConfig(pretrained=str(tmp_path), dim=64, max_length=24, hidden_layers=[1, 3, 4])
    encoder = StreamingQwen3VLEncoder(cfg, torch.device("mps"))
    seen_ptrs = []
    readers = set()
    reads = []
    uploads = []
    original_copy = torch.Tensor.copy_

    def copy(dest, src, *args, **kwargs):
        if dest.is_mps and src.device.type == "cpu" and dest.numel() >= 64:
            uploads.append((src.data_ptr(), dest.data_ptr(), dest.numel(), kwargs.get("non_blocking")))
        return original_copy(dest, src, *args, **kwargs)

    events = []
    original_event = torch.mps.Event
    original_reader = text_module.read_into
    original = encoder._layer

    def event():
        events.append(original_event())
        return events[-1]

    def reader(*args):
        if threading.current_thread() is not main_thread:
            readers.add(threading.current_thread())
            reads.append(args[2].numel())
        return original_reader(*args)

    main_thread = threading.current_thread()
    monkeypatch.setattr(torch.mps, "Event", event)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    monkeypatch.setattr(text_module, "read_into", reader)

    def track(h, cos, sin, w, *args):
        assert len({v.untyped_storage().data_ptr() for v in w.values()}) == 1
        seen_ptrs.append(w["q_proj"].data_ptr())
        return original(h, cos, sin, w, *args)

    monkeypatch.setattr(encoder, "_layer", track)
    encoder.encode(["a fox"])
    assert len(reads) == len(uploads) == len(seen_ptrs) == 4
    assert reads == [size for _, _, size, _ in uploads]
    assert all(non_blocking for *_, non_blocking in uploads)
    assert uploads[:2] == uploads[2:]
    assert len(set(seen_ptrs)) == len(events) == 2
    assert seen_ptrs[:2] == seen_ptrs[2:]
    assert len(readers) == 1 and not next(iter(readers)).is_alive()
    assert not encoder._buffers and not encoder._sources and not encoder._readers


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available() or os.environ.get("IRIS_SKIP_GPU_TESTS") == "1",
                reason="needs an Apple Silicon GPU",
            ),
        ),
    ],
)
def test_prefix_cache_matches_upstream_for_changed_and_empty_prompts(
    tmp_path, tokenizer_dir, monkeypatch, device
):
    from types import SimpleNamespace

    from iris3b.text.qwen3_vl import Qwen3VLTextEncoder

    model = _tiny_text_model(tmp_path, tokenizer_dir, head_dim=128)
    cfg = TextEncoderConfig(pretrained=str(tmp_path), dim=64, max_length=24, hidden_layers=[1, 3, 4])
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    model.load_state_dict({k: v.to(dtype) for k, v in model.state_dict().items()}, assign=True)
    save_file(
        {f"model.language_model.{k}": v.contiguous() for k, v in model.state_dict().items()},
        tmp_path / "model.safetensors",
    )
    monkeypatch.setattr(
        transformers.Qwen3VLForConditionalGeneration,
        "from_pretrained",
        lambda *a, **k: SimpleNamespace(get_decoder=lambda: model),
    )
    reference = Qwen3VLTextEncoder(cfg, device)
    encoder = StreamingQwen3VLEncoder(cfg, torch.device(device), dtype=dtype)
    lengths = []
    embed = encoder._embed

    def track(ids):
        lengths.append(len(ids))
        return embed(ids)

    monkeypatch.setattr(encoder, "_embed", track)
    for texts in (["a fox"], [""], ["a cat and a bird in a tree", ""]):
        actual = encoder.encode(texts)
        expected = reference.encode(texts)
        assert torch.equal(actual.mask, expected.mask.cpu())
        if device == "mps":
            assert torch.equal(actual.embeddings, expected.embeddings.cpu())
        else:
            torch.testing.assert_close(actual.embeddings, expected.embeddings.cpu(), atol=1e-5, rtol=1e-4)
        assert len(encoder._prefix_kv) == 4
        assert all(
            t.device.type == "cpu" and t.size(2) == len(encoder._prefix)
            for pair in encoder._prefix_kv
            for t in pair
        )
    assert lengths[1] == lengths[-1] == len(encoder._suffix)
