import json
import os
import shutil
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from iris3b.config import TextEncoderConfig
from iris3b.text.qwen3_vl import _PROMPT_PREFIX, _PROMPT_SUFFIX
from iris_metal import kernels as kernels_module
from iris_metal import loading
from iris_metal import text as text_module
from iris_metal.text import StreamingQwen3VLEncoder, _FastTokenizer, _load_tokenizer, rms_norm
from test_metal_engine import _randomized_model, requires_mps
from test_metal_text import QWEN, TOKENIZER_FILES, _tiny_text_model


@pytest.fixture(scope="module")
def qwen_tokenizer_dir():
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(QWEN, allow_patterns=TOKENIZER_FILES, local_files_only=True)
    except Exception:
        pytest.skip("the Qwen3-VL tokenizer is not in the local Hugging Face cache")


def test_fast_tokenizer_matches_auto_tokenizer_exact(qwen_tokenizer_dir):
    transformers = pytest.importorskip("transformers")
    root = Path(qwen_tokenizer_dir)
    fast = _load_tokenizer(root)
    assert isinstance(fast, _FastTokenizer)
    reference = transformers.AutoTokenizer.from_pretrained(root)
    assert fast.pad_token_id == reference.pad_token_id

    cases = [
        _PROMPT_PREFIX,
        _PROMPT_SUFFIX,
        "",
        " ",
        "   \t\n\r\n  ",
        "a red fox in fresh snow",
        'A neon sign reading "FRESH BREAD" at dusk.',
        "日本語のテストプロンプト：桜吹雪の中で微笑む猫。",
        "Emoji 🚀✨ and café naïve über",
        "<|im_start|>user\nhello<|im_end|>\n<|endoftext|>",
        "special<|im_start|>embedded<|im_end|>tokens",
        "a" * 300,
    ]
    for sample in cases:
        assert fast.encode(sample, add_special_tokens=False) == reference.encode(
            sample, add_special_tokens=False
        )
        assert fast(sample, add_special_tokens=False)["input_ids"] == reference.encode(
            sample, add_special_tokens=False
        )
    assert (
        fast(cases, add_special_tokens=False)["input_ids"]
        == reference(cases, add_special_tokens=False)["input_ids"]
    )


def test_fast_tokenizer_disables_embedded_padding_and_truncation(tmp_path, qwen_tokenizer_dir):
    transformers = pytest.importorskip("transformers")
    root = Path(qwen_tokenizer_dir)
    for name in TOKENIZER_FILES:
        shutil.copy(root / name, tmp_path / name)
    data = json.loads((tmp_path / "tokenizer.json").read_text())
    data["padding"] = {
        "strategy": {"Fixed": 16},
        "direction": "Right",
        "pad_to_multiple_of": None,
        "pad_id": 151643,
        "pad_type_id": 0,
        "pad_token": "<|endoftext|>",
    }
    data["truncation"] = {
        "direction": "Right",
        "max_length": 4,
        "strategy": "LongestFirst",
        "stride": 0,
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(data))

    fast = _load_tokenizer(tmp_path)
    assert isinstance(fast, _FastTokenizer)
    reference = transformers.AutoTokenizer.from_pretrained(root)
    texts = ["a red fox jumping over a lazy dog in winter snow", ""]
    assert (
        fast(texts, add_special_tokens=False)["input_ids"]
        == reference(texts, add_special_tokens=False)["input_ids"]
    )


def test_fast_tokenizer_respects_monkeypatches_and_fallbacks(tmp_path, qwen_tokenizer_dir, monkeypatch):
    transformers = pytest.importorskip("transformers")
    root = Path(qwen_tokenizer_dir)
    for name in TOKENIZER_FILES:
        shutil.copy(root / name, tmp_path / name)

    # 1. Mock module in sys.modules["transformers"]
    fake_tok = SimpleNamespace(encode=lambda text, add_special_tokens=False: [42])
    with monkeypatch.context() as patch:
        patch.setitem(
            sys.modules,
            "transformers",
            SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda p: fake_tok)),
        )
        assert _load_tokenizer(tmp_path) is fake_tok

    # 2. Monkeypatched AutoTokenizer.from_pretrained on the real module
    called = []

    def patched_from_pretrained(path):
        called.append(path)
        return fake_tok

    with monkeypatch.context() as patch:
        patch.setattr(transformers.AutoTokenizer, "from_pretrained", patched_from_pretrained)
        assert _load_tokenizer(tmp_path) is fake_tok
        assert called == [tmp_path]

    # 3. Corrupt tokenizer.json falls back cleanly to AutoTokenizer
    bad_dir = tmp_path / "corrupt"
    bad_dir.mkdir()
    (bad_dir / "tokenizer.json").write_text("{not json")
    with monkeypatch.context() as patch:
        patch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda p: fake_tok)
        assert _load_tokenizer(bad_dir) is fake_tok

    # 4. split_special_tokens=True falls back to AutoTokenizer
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    for name in TOKENIZER_FILES:
        shutil.copy(root / name, split_dir / name)
    tc = json.loads((split_dir / "tokenizer_config.json").read_text())
    tc["split_special_tokens"] = True
    (split_dir / "tokenizer_config.json").write_text(json.dumps(tc))
    loaded = _load_tokenizer(split_dir)
    assert not isinstance(loaded, _FastTokenizer)


@requires_mps
def test_shared_mps_host_view_aliases_storage_and_handles_edge_cases(monkeypatch):
    device = torch.device("mps")
    assert loading._shared_mps_host_view((4,), torch.float32, torch.device("cpu")) is None

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        view = loading._shared_mps_host_view((8, 16), dtype, device)
        assert view is not None
        mps_tensor, cpu_alias = view
        assert mps_tensor.device.type == "mps" and cpu_alias.device.type == "cpu"
        torch.mps.synchronize()
        ref = torch.randn((8, 16), dtype=torch.float32).to(dtype)
        cpu_alias.copy_(ref)
        got = (mps_tensor * 2).cpu()
        assert got.view(torch.uint8).equal((ref * 2).view(torch.uint8))

    # Zero-element tensor succeeds without raising from MPSAllocator
    empty_view = loading._shared_mps_host_view((0,), torch.bfloat16, device)
    assert empty_view is not None
    assert empty_view[0].numel() == 0 and empty_view[1].numel() == 0

    # Unavailable or failing _host_alias_storage returns None cleanly
    with monkeypatch.context() as patch:
        patch.setattr(torch.mps, "_host_alias_storage", lambda _: (_ for _ in ()).throw(RuntimeError("nope")))
        assert loading._shared_mps_host_view((4,), torch.float32, device) is None


@requires_mps
def test_zero_copy_load_weights_exact_for_bf16_and_mixed_dtypes(tmp_path):
    device = torch.device("mps")

    # 1. Mixed FP32 checkpoint -> FP16 trunk, BF16 side, FP32 norms via direct shared-memory conversion
    source = _randomized_model()
    weights = source.state_dict()
    mixed_path = tmp_path / "mixed.safetensors"
    save_file({name: t.contiguous() for name, t in weights.items()}, mixed_path)
    target = source.to_empty(device="meta")
    loading.load_weights(target, mixed_path, device)
    loaded = target.state_dict()
    assert loaded["blocks.1.q_proj.weight"].dtype == torch.float16
    assert loaded["pixel_blocks.0.adaln.weight"].dtype == torch.bfloat16
    assert loaded["y_embedder.layer_blocks.0.norm1.weight"].dtype == torch.float32
    for key, tensor in loaded.items():
        expected = weights[key].to(device).to(tensor.dtype).cpu()
        assert tensor.cpu().contiguous().view(torch.uint8).equal(expected.contiguous().view(torch.uint8)), key

    # 2. Matching BF16 checkpoint -> zero CPU staging, direct preadv into MTLStorageModeShared
    bf16_model = torch.nn.Sequential(
        *(torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16) for _ in range(6))
    )
    bf16_path = tmp_path / "bf16.safetensors"
    save_file(bf16_model.state_dict(), bf16_path)
    bf16_target = torch.nn.Sequential(*(torch.nn.Linear(32, 32, bias=False, device="meta") for _ in range(6)))
    loading.load_weights(bf16_target, bf16_path, device, dtype=torch.bfloat16)
    for src_p, dst_p in zip(bf16_model.parameters(), bf16_target.parameters(), strict=True):
        assert dst_p.device.type == "mps" and dst_p.dtype == torch.bfloat16
        assert src_p.view(torch.uint8).equal(dst_p.cpu().view(torch.uint8))


@requires_mps
@pytest.mark.parametrize(
    "src_dtype,target_dtype", [(torch.bfloat16, torch.bfloat16), (torch.float32, torch.float16)]
)
def test_zero_copy_load_weights_cancellation_cleans_up_and_joins_workers(
    tmp_path, monkeypatch, src_dtype, target_dtype
):
    from iris_metal.server import Cancelled

    model = torch.nn.Sequential(*(torch.nn.Linear(16, 16, bias=False, dtype=src_dtype) for _ in range(16)))
    path = tmp_path / "weights.safetensors"
    save_file(model.state_dict(), path)
    target = torch.nn.Sequential(*(torch.nn.Linear(16, 16, bias=False, device="meta") for _ in range(16)))
    device = torch.device("mps")
    workers = set()
    refs = []
    calls = 0
    orig_view = loading._shared_mps_host_view
    orig_preadv = loading.os.preadv

    def track_view(shape, dtype, dev):
        res = orig_view(shape, dtype, dev)
        if res is not None:
            refs.append(weakref.ref(res[0]))
        return res

    def track_preadv(fd, buffers, offset):
        workers.add(threading.current_thread())
        return orig_preadv(fd, buffers, offset)

    def cancel():
        nonlocal calls
        calls += 1
        if calls == 5:
            raise Cancelled

    monkeypatch.setattr(loading, "_shared_mps_host_view", track_view)
    monkeypatch.setattr(loading.os, "preadv", track_preadv)
    with pytest.raises(Cancelled) as exc:
        loading.load_weights(target, path, device, dtype=target_dtype, raise_if_cancelled=cancel)
    assert exc.traceback
    assert refs and all(ref() is None for ref in refs)
    assert workers and all(not w.is_alive() for w in workers)
    assert all(p.is_meta for p in target.parameters())


@requires_mps
def test_zero_copy_load_weights_falls_back_when_host_view_returns_none(tmp_path, monkeypatch):
    model = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False, dtype=torch.float32) for _ in range(4)))
    path = tmp_path / "weights.safetensors"
    save_file(model.state_dict(), path)
    target = torch.nn.Sequential(*(torch.nn.Linear(8, 8, bias=False, device="meta") for _ in range(4)))
    monkeypatch.setattr(loading, "_shared_mps_host_view", lambda *a, **k: None)
    loading.load_weights(target, path, torch.device("mps"), dtype=torch.float16)
    for src_p, dst_p in zip(model.parameters(), target.parameters(), strict=True):
        assert dst_p.device.type == "mps" and dst_p.dtype == torch.float16
        assert dst_p.cpu().view(torch.uint8).equal(src_p.to(torch.float16).view(torch.uint8))


def test_ensure_plan_is_atomic_when_layer_weight_is_missing(tmp_path, qwen_tokenizer_dir):
    text_config = {
        "hidden_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5e6,
    }
    weights = {"model.language_model.embed_tokens.weight": torch.zeros(16, 64, dtype=torch.bfloat16)}
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.language_model.embed_tokens.weight": "model.safetensors"}})
    )
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text_config}))
    for name in TOKENIZER_FILES:
        shutil.copy(Path(qwen_tokenizer_dir) / name, tmp_path / name)

    cfg = TextEncoderConfig(pretrained=str(tmp_path), dim=64, max_length=24, hidden_layers=[1])
    encoder = StreamingQwen3VLEncoder(cfg, torch.device("cpu"))
    with pytest.raises(KeyError):
        encoder._ensure_plan()
    assert encoder._embedding is None
    assert encoder._layers == []
    # A second call must still raise rather than silently succeeding with empty layers.
    with pytest.raises(KeyError):
        encoder._ensure_plan()


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or os.environ.get("IRIS_SKIP_GPU_TESTS") == "1",
    reason="needs an Apple Silicon GPU",
)
def test_zero_copy_3slot_parallel_streaming_bitwise_exact_and_consolidated_prefix_kv(
    tmp_path,
    qwen_tokenizer_dir,
    monkeypatch,
):
    model = _tiny_text_model(tmp_path, qwen_tokenizer_dir, head_dim=128)
    save_file(
        {f"model.language_model.{k}": v.bfloat16().contiguous() for k, v in model.state_dict().items()},
        tmp_path / "model.safetensors",
    )
    cfg = TextEncoderConfig(
        pretrained=str(tmp_path),
        dim=64,
        max_length=24,
        hidden_layers=[1, 3, 4],
        on_caption_overflow="silent",
    )

    # Force 4-way chunk splitting even on the tiny test model.
    monkeypatch.setattr(text_module, "_PARALLEL_SPAN_BYTES", 1)
    fast_enc = StreamingQwen3VLEncoder(cfg, torch.device("mps"))

    seen_ptrs = []
    orig_weights = fast_enc._weights

    def track_weights(index, *, zero_copy=False):
        assert zero_copy is True
        w = orig_weights(index, zero_copy=zero_copy)
        seen_ptrs.append(w["q_proj"].data_ptr())
        return w

    monkeypatch.setattr(fast_enc, "_weights", track_weights)

    batches = [
        ["a red fox in fresh snow", ""],
        ["hi"],  # short query <= 8 tokens
        ["word " * 40],  # overflows caption_budget
        ["a blue sailboat on calm water", ""],
    ]
    fast_outputs = [fast_enc.encode(batch) for batch in batches]

    # 3-slot ring reused across 4 layers (slots 0, 1, 2, 0)
    assert len(set(seen_ptrs[:4])) == 3
    assert seen_ptrs[0] == seen_ptrs[3]
    assert not fast_enc._buffers and not fast_enc._sources and not fast_enc._readers
    assert fast_enc._prefix_kv_storage is not None
    assert fast_enc._prefix_kv_storage.device.type == "cpu"
    assert fast_enc._prefix_kv_storage.is_contiguous()
    assert len(fast_enc._prefix_kv) == 4
    assert all(
        t.untyped_storage().data_ptr() == fast_enc._prefix_kv_storage.untyped_storage().data_ptr()
        for pair in fast_enc._prefix_kv
        for t in pair
    )

    # Compare BITWISE against the staged 2-slot fallback path
    orig_copy = torch.Tensor.copy_
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", lambda self, *a, **k: orig_copy(self, *a, **k))
        ref_enc = StreamingQwen3VLEncoder(cfg, torch.device("mps"))
        ref_outputs = [ref_enc.encode(batch) for batch in batches]

    for batch, got, ref in zip(batches, fast_outputs, ref_outputs, strict=True):
        assert got.mask.equal(ref.mask), batch
        assert got.embeddings.view(torch.int16).equal(ref.embeddings.view(torch.int16)), batch

    # Cancellation during cold zero-copy encode leaves no partial prefix KV or buffers
    cancel_enc = StreamingQwen3VLEncoder(cfg, torch.device("mps"))
    step = 0

    def stop_on_third():
        nonlocal step
        step += 1
        if step == 3:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        cancel_enc.encode(["a fox", ""], raise_if_cancelled=stop_on_third)
    assert cancel_enc._prefix_kv == []
    assert cancel_enc._prefix_kv_storage is None
    assert not cancel_enc._buffers and not cancel_enc._sources and not cancel_enc._readers


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or os.environ.get("IRIS_SKIP_GPU_TESTS") == "1",
    reason="needs an Apple Silicon GPU",
)
def test_optional_fused_qwen_kernels_auto_wire_and_preserve_captured_states(
    tmp_path,
    qwen_tokenizer_dir,
    monkeypatch,
):
    model = _tiny_text_model(tmp_path, qwen_tokenizer_dir, head_dim=128)
    save_file(
        {f"model.language_model.{k}": v.bfloat16().contiguous() for k, v in model.state_dict().items()},
        tmp_path / "model.safetensors",
    )
    cfg = TextEncoderConfig(pretrained=str(tmp_path), dim=64, max_length=24, hidden_layers=[1, 3, 4])
    baseline = StreamingQwen3VLEncoder(cfg, torch.device("mps")).encode(["a red fox", ""])

    counts = {"rms": 0, "res_rms": 0, "qk": 0}

    def fake_rms_norm(x, weight, eps):
        counts["rms"] += 1
        x32 = x.float()
        return weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)

    def fake_res_rms_norm_(h, branch, weight, eps):
        counts["res_rms"] += 1
        # Mutate h in place to verify captured hidden states are cloned, not aliased!
        h.add_(branch)
        return fake_rms_norm(h, weight, eps)

    def fake_qk_norm_rope_(q, k, qw, kw, cos, sin, eps):
        counts["qk"] += 1
        qn = fake_rms_norm(q, qw, eps)
        kn = fake_rms_norm(k, kw, eps)
        c = cos[None, :, None, :]
        s = sin[None, :, None, :]
        q.copy_(qn * c + text_module._swap_halves(qn) * s)
        k.copy_(kn * c + text_module._swap_halves(kn) * s)
        return q, k

    monkeypatch.setattr(kernels_module, "qwen_rms_norm", fake_rms_norm, raising=False)
    monkeypatch.setattr(kernels_module, "qwen_residual_rms_norm_", fake_res_rms_norm_, raising=False)
    monkeypatch.setattr(kernels_module, "qwen_qk_norm_rope_", fake_qk_norm_rope_, raising=False)

    fused = StreamingQwen3VLEncoder(cfg, torch.device("mps")).encode(["a red fox", ""])
    assert counts["rms"] > 0 and counts["res_rms"] > 0 and counts["qk"] > 0
    assert fused.mask.equal(baseline.mask)
    assert fused.embeddings.view(torch.int16).equal(baseline.embeddings.view(torch.int16))
    # Direct rms_norm call also dispatches on MPS BF16
    before = counts["rms"]
    _ = rms_norm(
        torch.ones(1, 4, 64, device="mps", dtype=torch.bfloat16),
        torch.ones(64, device="mps", dtype=torch.bfloat16),
        1e-6,
    )
    assert counts["rms"] == before + 1
