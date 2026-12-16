"""Property-based invariants and historical-bug regressions for the inference stack.

Each test states an invariant, sketches why it holds, and checks it on seeded random
members of its domain, so ``test_x[7]`` always replays case 7. Expected values come from
closed forms, reference models or a direct recomputation, not from the path under test.
Everything runs on the CPU without weights.
"""

import http.client
import json
import math
import queue
import random
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from iris3b.config import ModelConfig, PixelStageConfig, TextEncoderConfig
from iris3b.downstream.depth import DepthPredictor
from iris3b.downstream.restoration import (
    _high,
    _low,
    fit_budget,
    gaussian_window,
    tile_positions,
    tiled,
    wavelet_color_fix,
)
from iris3b.flow.schedule import shift_sigma
from iris3b.flow.solver import FlowDPMSolver
from iris3b.models.dit import IrisDiT
from iris3b.nn.embeddings import (
    SHAPE_CACHE_SIZE,
    LayerwiseTextEmbedder,
    PixelEmbedder,
    TransformerTextEmbedder,
    sincos_pos_embed_2d,
)
from iris3b.nn.rope import apply_rope, rope_1d, rope_2d
from iris3b.sampling import generate_few_step
from iris_metal import cache, pipeline, server
from iris_metal import text as text_module
from iris_metal.kernels import HEAD_DIM, qk_norm_rope_nhd
from iris_metal.model import MetalIris, require_finite
from iris_metal.pipeline import IrisPipeline
from iris_metal.server import (
    KEEP_FINISHED,
    MAX_JSON_BYTES,
    MAX_PIXELS,
    MAX_STEPS,
    MAX_UNBUDGETED_UPSCALE_PIXELS,
    JobRunner,
    LocalServer,
    Models,
    make_handler,
    upscale_params,
    validate,
)
from iris_metal.tasks import MetalRestorer, check_upscale_input
from tiny_config import tiny_model_config

CPU = torch.device("cpu")
DEFAULTS = SimpleNamespace(steps=100, cfg_scale=3.0, negative_prompt="blurry")

# the released topology at toy width, which is all MetalIris accepts
RELEASED_TOPOLOGY = ModelConfig(
    block="single_stream",
    dual_depth=1,
    hidden_size=256,
    depth=3,
    num_heads=2,
    num_kv_heads=1,
    gated_attention=True,
    sandwich_norm=True,
    patch_size=4,
    modulation="shared_bias",
    adaln_zero_init=False,
    rope_aspect="isotropic",
    text_dim=64,
    text_len=16,
    text_adapter="lap_blocks2",
    text_lap_num_layers=3,
    text_lap_num_heads=4,
    repa_layer=1,
    pixel=PixelStageConfig(depth=2, hidden_size=16, attn_hidden_size=256, num_heads=2, modulation="post"),
)


def seeded(cases: int):
    return pytest.mark.parametrize("seed", range(cases))


def generators(seed: int) -> tuple[random.Random, torch.Generator]:
    return random.Random(seed), torch.Generator().manual_seed(seed)


def randomized(module: torch.nn.Module, seed: int) -> torch.nn.Module:
    """Seeded weights everywhere: default inits leave heads at zero and gains at one."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * 0.3)
    return module.eval()


def close(actual: torch.Tensor, expected: torch.Tensor, atol: float) -> None:
    torch.testing.assert_close(actual, expected, rtol=0, atol=atol)


def eventually(predicate, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "condition was not reached in time"
        time.sleep(0.001)


# -- 1. text adapters ---------------------------------------------------------

ADAPTERS = {
    "blocks2": (lambda: TransformerTextEmbedder(16, 32, num_blocks=2, num_heads=4), ()),
    "lap_blocks2": (lambda: LayerwiseTextEmbedder(16, 32, 3, 4, refiner_num_heads=4), (3,)),
}


@seeded(12)
@pytest.mark.parametrize("kind", ADAPTERS)
def test_real_token_outputs_ignore_padding_and_token_order(kind, seed):
    """Pad-compaction theorem. Let ``A`` be the adapter, ``m`` the mask, ``R = {i : m_i = 1}``.

    Every block is ``x + attn(norm(x))`` then ``x + mlp(norm(x))`` with no positional term,
    and query ``i`` attends exactly the keys ``R ∪ {i}``. By induction over the blocks:

    1. ``A(Py, Pm) = P A(y, m)`` for every permutation ``P``: nothing reads an index.
    2. A real query never reads a masked key, so at every depth the real tokens carry the
       states of the compacted sequence: ``A(y, m)|R = A(y|R, 1)``. Appending or rewriting
       masked tokens cannot move them.
    3. Swapping two masked tokens with equal inputs leaves ``(y, m)`` unchanged, so by 1
       their outputs are equal, however many there are.
    4. With no real token a masked query reads only itself and is its own one-token
       sequence, ``A(y, 0)_i = A(y_i, 1)``: finite, not an empty softmax.

    The layerwise aggregation ahead of the refiner acts on one token at a time, so the same
    holds for ``LayerwiseTextEmbedder``. Sums are reordered, hence a tolerance.
    """
    rng, gen = generators(seed)
    build, layers = ADAPTERS[kind]
    adapter = randomized(build(), seed)
    batch, tokens, extra = rng.randint(1, 3), rng.randint(1, 12), rng.randint(1, 8)
    mask = torch.zeros(batch, tokens, dtype=torch.long)
    for row in range(batch):  # any count in [0, T], at any positions
        mask[row, rng.sample(range(tokens), rng.randint(0, tokens))] = 1
    keep = mask.bool()
    states = torch.randn(batch, tokens, *layers, 16, generator=gen)
    states[~keep] = 0

    def appended(content: torch.Tensor, as_real: bool = False) -> torch.Tensor:
        tail = mask.new_full((batch, extra), int(as_real))
        return adapter(torch.cat([states, content], dim=1), torch.cat([mask, tail], dim=1))

    with torch.no_grad():
        out = adapter(states, mask)
        junk = torch.randn(batch, extra, *layers, 16, generator=gen) * 5
        close(appended(junk)[:, :tokens][keep], out[keep], atol=1e-4)
        zero_padded = appended(torch.zeros_like(junk))
        order = torch.randperm(tokens, generator=gen)
        close(adapter(states[:, order], mask[:, order]), out[:, order], atol=1e-4)
        for row in range(batch):
            real = keep[row]
            if real.any():
                compact = adapter(states[row : row + 1, real], mask.new_ones(1, int(real.sum())))
                close(compact[0], out[row, real], atol=1e-4)
            pads = torch.cat([out[row, ~real], zero_padded[row, tokens:]])
            close(pads, pads[:1].expand_as(pads), atol=1e-4)
        alone = adapter(junk.flatten(0, 1)[:, None], mask.new_ones(batch * extra, 1))
        close(adapter(junk, mask.new_zeros(batch, extra)), alone.reshape(batch, extra, -1), atol=1e-4)
        if keep.any():  # not vacuous: the same junk does move real tokens once it is unmasked
            assert not torch.allclose(appended(junk, as_real=True)[:, :tokens][keep], out[keep], atol=1e-3)


# -- 2. flow solver and the Turbo sampler -------------------------------------


def field(x: torch.Tensor, t_model: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
    """A smooth, bounded stand-in network that depends on ``x``, the time and the text row."""
    return torch.tanh(0.5 * x + text.view(-1, 1, 1, 1) + t_model.view(-1, 1, 1, 1) / 1000)


def schedule(rng: random.Random) -> dict:
    return {"steps": rng.randint(1, 12), "order": rng.choice([1, 2]), "shift": math.exp(rng.uniform(-2, 3))}


class FewStepModel:
    """What ``generate_few_step`` uses of an ``IrisDiT``; records its inputs."""

    def __init__(self, output):
        self.output, self.calls = output, []

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, x, t, y, y_mask):
        self.calls.append((x, t))
        return SimpleNamespace(x=self.output(x, len(self.calls)))


class LengthEncoder:
    """Encodes a text as its length; stands in for the streamed Qwen encoder."""

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts, **cancel):
        states = torch.tensor([[float(len(text))] for text in texts])
        return SimpleNamespace(embeddings=states, mask=torch.ones(len(texts), 1))


@seeded(20)
def test_shift_scales_the_noise_odds_and_every_grid_descends_to_exactly_zero(seed):
    """``s' = a s / (1 + (a - 1) s)`` is ``s' / (1 - s') = a * s / (1 - s)``.

    Proof: ``1 - s' = (1 - s) / (1 + (a - 1) s)``; divide. A shift therefore multiplies the
    noise-to-signal odds by ``a``, i.e. translates the solver's log-SNR by ``-log a``; shifts
    compose multiplicatively; and for ``a > 0`` the map is an increasing bijection of [0, 1]
    that fixes 0. The base grid is ``0.999 (steps - i) / steps`` in FP64, so every time grid
    descends strictly inside [0, 1) and ends at exactly 0, where the last update projects.
    """
    rng, gen = generators(seed)
    steps, a, b = rng.randint(1, 60), math.exp(rng.uniform(-3, 4)), math.exp(rng.uniform(-3, 4))
    grid, base = FlowDPMSolver.time_grid(steps, a), FlowDPMSolver.time_grid(steps, 1.0)
    assert base == pytest.approx([0.999 * (steps - i) / steps for i in range(steps + 1)], abs=1e-14)
    assert len(grid) == steps + 1 and grid[-1] == 0.0 and 0.0 < grid[0] < 1.0
    assert all(earlier > later for earlier, later in zip(grid, grid[1:], strict=False))
    for shifted, plain in zip(grid[:-1], base[:-1], strict=True):
        assert shifted / (1 - shifted) == pytest.approx(a * plain / (1 - plain), rel=1e-9)
    sigma = torch.rand(64, generator=gen, dtype=torch.float64)
    close(shift_sigma(shift_sigma(sigma, a), b), shift_sigma(sigma, a * b), atol=1e-12)
    for bad_steps, bad_shift in ((0, 1.0), (-1, 1.0), (4, 0.0), (4, -1.0), (4, math.nan)):
        with pytest.raises(ValueError):
            FlowDPMSolver.time_grid(bad_steps, bad_shift)
    with pytest.raises(ValueError):
        FlowDPMSolver(lambda x, t, y: x).sample(torch.zeros(1, 3, 4, 4), torch.zeros(1, 1, 1), order=0)


@seeded(25)
def test_the_final_step_returns_the_last_clean_prediction_exactly(seed):
    """At ``t = 0``: ``h = lambda(0) - lambda(s) = +inf``, ``expm1(-h) = -1`` and ``t / s = 0``,
    so the first-order update ``(t/s) x - (1 - t) expm1(-h) x0`` is ``0 x + x0 = x0`` in
    floating point too. ``min(i, order, steps + 1 - i)`` is 1 at ``i = steps``, so no history
    enters it. The network runs once per step, at the grid times above 0 and never at 0.
    """
    rng, gen = generators(seed)
    plan, prediction, calls = schedule(rng), rng.choice(["v", "x"]), []

    def model(x, t_model, text):
        calls.append((x, t_model, field(x, t_model, text)))
        return calls[-1][2]

    cond = torch.randn(2, 1, 1, generator=gen)
    out = FlowDPMSolver(model, prediction=prediction).sample(
        torch.randn(2, 3, 4, 4, generator=gen), cond, **plan
    )
    grid = FlowDPMSolver.time_grid(plan["steps"], plan["shift"])
    times = torch.tensor([s * 1000 for s in grid[:-1]], dtype=torch.float32)
    assert torch.equal(torch.stack([t for _, t, _ in calls]), times[:, None].expand(-1, 2))
    x_last, _, out_last = calls[-1]
    assert torch.equal(out, out_last if prediction == "x" else x_last - grid[-2] * out_last)


@seeded(25)
def test_straight_line_flows_are_integrated_exactly(seed):
    """On ``x(t) = (1 - t) x0 + t n`` the velocity is the constant ``n - x0`` and the clean
    prediction ``x(t) - t v`` is ``x0`` at every ``t``.

    Substituting ``x_s = (1 - s) x0 + s n`` into the first-order update gives
    ``(t/s) x_s + ((1 - t) - t (1 - s) / s) x0 = (1 - t) x0 + t n``; the second-order term is
    proportional to ``x0_i - x0_{i-1} = 0``. The Turbo Euler step recovers
    ``n = (x - (1 - s) x0) / s`` and re-noises to ``(1 - s') x0 + s' n``. By induction both
    samplers meet the line at every evaluation and return ``x0``, on any schedule and in
    either parameterization.
    """
    rng, gen = generators(seed)
    plan, prediction = schedule(rng), rng.choice(["v", "x"])
    x0, n = torch.rand(2, 3, 4, 4, generator=gen) * 2 - 1, torch.randn(2, 3, 4, 4, generator=gen)
    answer = x0 if prediction == "x" else n - x0
    seen = []

    def on_line(x, sigma):
        close(x, (1 - sigma) * x0 + sigma * n, atol=1e-4)

    grid = FlowDPMSolver.time_grid(plan["steps"], plan["shift"])
    solver = FlowDPMSolver(lambda x, t, y: (seen.append(x), answer)[1], prediction=prediction)
    out = solver.sample((1 - grid[0]) * x0 + grid[0] * n, torch.zeros(2, 1, 1), **plan)
    for x, sigma in zip(seen, grid[:-1], strict=True):
        on_line(x, sigma)
    close(out, x0, atol=1e-4)

    sigmas = sorted((rng.uniform(0.05, 1.0) for _ in range(rng.randint(1, 8))), reverse=True)
    sigmas[0] = rng.choice([1.0, sigmas[0]])  # the official recipe starts at pure noise
    model, unclamped = FewStepModel(lambda x, call: answer), []
    result = generate_few_step(
        model,
        LengthEncoder(),
        ["a", "b"],
        4,
        4,
        sigmas,
        noise=(1 - sigmas[0]) * x0 + sigmas[0] * n,
        device="cpu",
        prediction=prediction,
        check=unclamped.append,
    )
    assert len(model.calls) == len(sigmas) and len(unclamped) == 1
    for (x, t), sigma in zip(model.calls, sigmas, strict=True):
        on_line(x, sigma)
        assert torch.equal(t, torch.full((2,), sigma, dtype=torch.float32) * 1000)
    close(unclamped[0], x0, atol=1e-4)
    assert torch.equal(result, unclamped[0].clamp(-1, 1))


@seeded(25)
def test_guidance_is_affine_and_gated_strictly_inside_its_interval(seed):
    """``x0 = x - t v`` is affine in ``v`` and ``u + w (c - u)`` has weights summing to one:
    ``x - t (v_u + w (v_c - v_u)) = x0_u + w (x0_c - x0_u)``. Guiding the velocity and guiding
    the clean prediction of one network therefore trace the same trajectory for every ``w``.

    Guidance applies iff ``lo < t < hi``, both strict; otherwise, or with ``w = 1`` or no
    unconditional text, each sample is evaluated once, on the conditional text itself. The
    guided output is ``u + w (c - u)`` over the ``[unconditional | conditional]`` halves:
    ``w = 0`` is the unconditional prediction and ``w = 1`` the conditional one.
    """
    rng, gen = generators(seed)
    plan = schedule(rng)
    grid = FlowDPMSolver.time_grid(plan["steps"], plan["shift"])
    # interval ends that coincide with evaluation times exercise the strict inequalities
    lo, hi = sorted(rng.choice([0.0, 1.0, rng.random(), rng.choice(grid)]) for _ in range(2))
    scale, guided = rng.choice([1.0, 0.0, -1.5, 4.0]), rng.random() < 0.8
    cond, uncond = torch.randn(2, 2, 1, 1, generator=gen).unbind(0)
    z, evaluations = torch.randn(2, 3, 4, 4, generator=gen), []

    def velocity(x, t_model, text):
        evaluations.append((x.shape[0], text, x, field(x, t_model, text)))
        return evaluations[-1][3]

    def clean(x, t_model, text):
        return x - t_model.view(-1, 1, 1, 1) / 1000 * field(x, t_model, text)

    def sample(model, prediction):
        solver = FlowDPMSolver(model, cfg_scale=scale, cfg_interval=(lo, hi), prediction=prediction)
        return solver.sample(z, cond, uncond if guided else None, **plan)

    by_velocity = sample(velocity, "v")
    torch.testing.assert_close(by_velocity, sample(clean, "x"), rtol=1e-4, atol=1e-4)
    doubled = [guided and scale != 1.0 and lo < t < hi for t in grid[:-1]]
    assert [rows for rows, *_ in evaluations] == [4 if both else 2 for both in doubled]
    assert all(text is cond for rows, text, *_ in evaluations if rows == 2)
    _, text, x_last, v_last = evaluations[-1]
    if doubled[-1]:  # the last step returns x - t v exactly, which exposes the guided v
        assert torch.equal(text, torch.cat([uncond, cond]))
        v_uncond, v_cond = v_last.chunk(2)
        close(by_velocity, x_last[:2] - grid[-2] * (v_uncond + scale * (v_cond - v_uncond)), atol=1e-6)


# -- 3. rotary and sinusoidal position tables ---------------------------------


@seeded(25)
def test_rope_is_an_isometry_with_translation_invariant_inner_products(seed):
    """Each table entry ``e^{i p w}`` has modulus one and multiplies one complex pair of the
    head, so ``R_p`` is a block-diagonal rotation: ``|R_p q| = |q|`` pair by pair.

    Positions on each axis form an arithmetic progression from 0 (``linspace(0, scale, n)``,
    ``arange(n) * step``, integer text positions), so ``R_a^T R_b = R_{b-a}`` and
    ``<R_a q, R_b k> = <q, R_{b-a} k>`` depends on the offset only. A frame index shared by
    every token is a common rotation and cancels.
    """
    rng, gen = generators(seed)
    if rng.random() < 0.3:
        head, (rows, cols) = rng.choice([2, 4, 6, 16, 64]), (rng.randint(1, 30), 1)
        cis = rope_1d(head, rows, theta=rng.choice([100.0, 10000.0]))
    else:
        head, rows, cols = rng.choice([4, 8, 16, 32, 64, 128]), rng.randint(1, 7), rng.randint(1, 7)
        cis = rope_2d(
            head,
            rows,
            cols,
            scale=rng.choice([1.0, 16.0]),
            aspect=rng.choice(["square", "isotropic"]),
            frame_pairs=rng.randrange(max(head // 4, 1)),
            frame_index=rng.randint(0, 3),
        )
    q_vec, k_vec = torch.randn(2, head, generator=gen).unbind(0)
    tolerance = 1e-5 * (q_vec.norm() * k_vec.norm()).item()
    q = q_vec.expand(1, rows * cols, 2, head).contiguous()  # the same vectors at every position
    k = k_vec.expand(1, rows * cols, 2, head).contiguous()
    q_rot, k_rot = apply_rope(q, k, cis)
    for plain, rotated in ((q, q_rot), (k, k_rot)):
        close(rotated.unflatten(-1, (-1, 2)).norm(dim=-1), plain.unflatten(-1, (-1, 2)).norm(dim=-1), 1e-5)
    gram = (q_rot[0, :, 0] @ k_rot[0, :, 0].T).reshape(rows, cols, rows, cols)
    dy, dx = rng.randrange(rows), rng.randrange(cols)
    y, x = torch.arange(rows - dy)[:, None], torch.arange(cols - dx)[None, :]
    same_offset = gram[y, x, y + dy, x + dx]
    close(same_offset, same_offset[:1, :1].expand_as(same_offset), tolerance)
    close(gram[y, x, y, x], (q_vec @ k_vec).expand(rows - dy, cols - dx), tolerance)


@seeded(25)
def test_sincos_table_is_separable_with_rows_of_norm_sqrt_half_dim(seed):
    """Row ``y W + x`` is ``[sin(x w) | cos(x w) | sin(y w) | cos(y w)]`` with
    ``w_j = 10000^(-j / (D/4))``: the first half reads ``x`` only and the second ``y`` only.
    ``sin^2 + cos^2 = 1`` for each of the ``D/4`` frequencies of both axes, so every row has
    squared norm ``D/2``. An empty axis yields an empty table.
    """
    rng = random.Random(seed)
    dim, height, width = 4 * rng.randint(1, 16), rng.randint(0, 6), rng.randint(0, 6)
    freqs = [10000.0 ** (-j / (dim / 4)) for j in range(dim // 4)]

    def axis(position):
        return [math.sin(position * w) for w in freqs] + [math.cos(position * w) for w in freqs]

    expected = [axis(x) + axis(y) for y in range(height) for x in range(width)]
    table = sincos_pos_embed_2d(dim, height, width)
    assert table.shape == (height * width, dim) and table.dtype == torch.float32
    close(table.double(), torch.tensor(expected, dtype=torch.float64).reshape(height * width, dim), 1e-6)
    close(table.double().pow(2).sum(-1), torch.full((height * width,), dim / 2, dtype=torch.float64), 1e-5)


# -- 4. wavelet colour fix ----------------------------------------------------


@seeded(20)
def test_wavelet_split_telescopes_fixes_constants_and_is_linear(seed):
    """``_low = B_16 ∘ ... ∘ B_1`` where ``B_d`` is a replicate-padded binomial blur whose
    nonnegative weights sum to one. ``_high`` accumulates ``sum_i (L_{i-1} - L_i)``, which
    telescopes to ``L_0 - L_5 = x - _low(x)``.

    Each ``B_d`` is linear and fixes constants, so ``_low`` is a linear averaging operator:
    ``_low(c) = c``, ``_high(c) = 0``, ``min x <= _low(x) <= max x``, and
    ``wavelet_color_fix(C, R) = C - _low(C - R)``: only the low band of ``C`` moves onto ``R``.
    """
    rng, gen = generators(seed)
    shape = (rng.randint(1, 2), rng.randint(1, 4), rng.randint(1, 40), rng.randint(1, 40))
    scale = 10 ** rng.uniform(-3, 3)
    x, y = (torch.randn(shape, generator=gen) * scale + rng.uniform(-scale, scale) for _ in range(2))
    constant = (torch.randn(1, shape[1], 1, 1, generator=gen) * scale).expand(shape).contiguous()
    a, b = rng.uniform(-2, 2), rng.uniform(-2, 2)
    atol = 2e-5 * max(x.abs().max().item(), y.abs().max().item(), scale)
    close(_high(x) + _low(x), x, atol)
    close(_low(constant), constant, atol)
    close(_high(constant), torch.zeros(shape), atol)
    close(_low(a * x + b * y), a * _low(x) + b * _low(y), atol)
    close(wavelet_color_fix(x, y), x - _low(x - y), atol)
    low = _low(x)
    assert (low.amax((2, 3)) <= x.amax((2, 3)) + atol).all()
    assert (low.amin((2, 3)) >= x.amin((2, 3)) - atol).all()


# -- 5. restoration tiling and its work bounds --------------------------------


@seeded(40)
def test_tiles_cover_every_pixel_and_never_leave_the_image(seed):
    """For ``stride <= tile < size`` the starts are ``0, stride, 2 stride, ... < size - tile``
    followed by ``size - tile``: strictly increasing, gaps of at most ``stride <= tile``, the
    last tile flush with the far edge. So the tiles' union is exactly ``[0, size)``, none
    leaves the image, and there are ``1 + ceil((size - tile) / stride)``. ``size <= tile``
    has the single start 0.
    """
    rng = random.Random(seed)
    size = rng.randint(1, 4096)
    tile = rng.choice([1024, rng.randint(1, 1024)])
    stride = rng.choice([max(tile // 2, 1), rng.randint(1, tile)])
    starts = tile_positions(size, tile, stride)
    covered = np.zeros(max(size, tile), dtype=bool)
    for start in starts:
        assert 0 <= start <= max(size - tile, 0)
        covered[start : start + tile] = True
    assert covered[:size].all()
    assert starts == sorted(set(starts)) and starts[0] == 0 and starts[-1] == max(size - tile, 0)
    assert len(starts) == 1 + max(0, math.ceil((size - tile) / stride))


@seeded(20)
def test_gaussian_fusion_is_a_partition_of_unity(seed):
    """The fused value is ``sum_k w_k f(x|T_k) / sum_k w_k`` over the tiles covering a pixel.

    A window weight is ``exp(-(dr^2 + dc^2) / (0.02 tile^2))`` with ``|dr|, |dc| <= tile / 2``,
    so ``w >= e^-25 > 1.3e-11``, positive in FP32; with full coverage the denominator is
    positive everywhere and the normalized weights sum to one. A per-tile affine map
    ``f = a crop + b`` is therefore reproduced as ``a x + b`` for any ``stride <= tile``.
    Domain: both sides at least ``tile`` (the restorer's work area) or both at most ``tile``.
    """
    rng, gen = generators(seed)
    tile = rng.randint(2, 12)
    stride = rng.randint(1, tile)
    low, high = rng.choice([(1, tile), (tile, 4 * tile), (1, 4 * tile)])
    height, width = rng.randint(low, high), rng.randint(low, high)
    x = torch.randn(1, 3, height, width, generator=gen) * 10 ** rng.uniform(-2, 2)
    a, b, crops = rng.uniform(-2, 2), rng.uniform(-2, 2), []

    def affine(crop):
        crops.append(tuple(crop.shape[-2:]))
        return a * crop + b

    out = tiled(affine, x, tile, stride)
    close(out, a * x + b, atol=2e-5 * (x.abs().max().item() + 1))
    if height <= tile and width <= tile:
        assert crops == [(height, width)]
    else:
        expected = len(tile_positions(height, tile, stride)) * len(tile_positions(width, tile, stride))
        assert crops == [(min(tile, height), min(tile, width))] * expected
    with pytest.raises(ValueError, match="1 <= stride <= tile"):
        tiled(affine, x, tile, tile + 1)
    for size in (tile, 1024):
        window = gaussian_window(size, CPU)
        assert window.shape == (1, 1, size, size) and window.min().item() > 1.3e-11


def toy_restorer(calls: list) -> MetalRestorer:
    """The real ``Restorer.__call__`` at tile 16, patch 4, with an identity network."""
    restorer = MetalRestorer.__new__(MetalRestorer)
    restorer.device, restorer.tile, restorer.patch = CPU, 16, 4
    restorer.restore_tile = lambda x: (calls.append(tuple(x.shape[-2:])), x)[1]
    return restorer


@seeded(25)
def test_tile_count_equals_the_tiles_the_restorer_runs(seed):
    """``tile_count`` repeats the upstream work-area arithmetic for progress reporting; it
    must agree with the tiles ``__call__`` runs. Every crop is exactly ``tile x tile``, a
    multiple of the patch size, so the engine's divisibility check cannot fire mid-image,
    and the result is 4x the input whatever the work area was.
    """
    rng = random.Random(seed)
    width, height = rng.randint(1, 24), rng.randint(1, 24)
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    calls = []
    restorer = toy_restorer(calls)
    result = restorer(Image.fromarray(pixels))
    assert result.size == (4 * width, 4 * height)
    assert calls == [(16, 16)] * restorer.tile_count((width, height))


PRODUCTION = SimpleNamespace(tile=1024, patch=16)


@seeded(40)
def test_upscale_work_is_bounded_by_the_aspect_check_and_the_budget(seed):
    """The restorer widens the short side of its 4x output to a full tile, so a thin strip
    becomes a ``tile x (aspect * tile)`` work area: only an aspect bound limits small inputs.

    ``check_upscale_input`` admits ``long <= 4 short``. ``fit_budget`` scales by
    ``s = min(1, 512 / short, 1024 / long)``: it never enlarges, leaves sides within
    ``512 x 1024``, and keeps 4:1 (if the long side binds, ``short s = 1024 short / long >= 256``,
    which rounding cannot lower). A 4x output within 2048 x 4096 takes at most 3 x 7 = 21 tiles.

    Without the budget the server caps the input at 512 * 1024 pixels instead. That bounds
    the tiles at 30, not 21: an exhaustive scan of the admitted sizes peaks at 1281 x 385.
    """
    rng = random.Random(seed)
    short = round(math.exp(rng.uniform(0, math.log(2000))))
    long = min(round(short * rng.choice([1, 1.5, 3.99, 4, 4.01, 9, 500])), 8000)
    width, height = rng.choice([(short, long), (long, short)])
    image = Image.new("1", (width, height))
    if max(width, height) > 4 * min(width, height):
        with pytest.raises(ValueError, match="at most 4:1"):
            check_upscale_input(image)
        with pytest.raises(ValueError, match="at most 4:1"):
            upscale_params({}, image)
        return
    check_upscale_input(image)
    fitted = fit_budget(image)
    assert fitted.width <= width and fitted.height <= height
    assert 1 <= min(fitted.size) <= 512 and max(fitted.size) <= 1024
    assert max(fitted.size) <= 4 * min(fitted.size)
    assert (fitted is image) == (min(width, height) <= 512 and max(width, height) <= 1024)
    assert MetalRestorer.tile_count(PRODUCTION, fitted.size) <= 21

    # sizes straddling the unbudgeted pixel cap
    side = rng.randint(363, 1448)
    other = max(MAX_UNBUDGETED_UPSCALE_PIXELS // side + rng.randint(-2, 2), math.ceil(side / 4))
    unbudgeted = Image.new("1", (side, min(other, 4 * side)))
    if side * unbudgeted.height > MAX_UNBUDGETED_UPSCALE_PIXELS:
        with pytest.raises(ValueError, match="without the budget"):
            upscale_params({"budget": "0"}, unbudgeted)
    else:
        assert upscale_params({"budget": "0"}, unbudgeted) == {"budget": False, "color_fix": True}
        assert MetalRestorer.tile_count(PRODUCTION, unbudgeted.size) <= 30


# -- 6. historical bugs as properties -----------------------------------------


@seeded(30)
def test_a_single_non_finite_entry_is_always_reported(seed):
    """``clamp(-1, 1)`` maps an infinity to ±1 and the 8-bit cast gives NaN a pixel value:
    after conversion a failed sample is a plausible image. ``require_finite`` is the last
    point where it is still visible, so it must fire for one bad entry at any index, in
    every dtype the engines emit, and return finite tensors, extremes included, untouched.
    """
    rng, gen = generators(seed)
    dtype = rng.choice([torch.float32, torch.float16, torch.bfloat16])
    x = torch.randn([rng.randint(1, 5) for _ in range(rng.randint(1, 4))], generator=gen).to(dtype)
    flat = x.view(-1)
    flat[rng.randrange(x.numel())] = rng.choice([1, -1]) * torch.finfo(dtype).max
    assert require_finite(x) is x
    flat[rng.randrange(x.numel())] = rng.choice([math.nan, math.inf, -math.inf])
    with pytest.raises(FloatingPointError):
        require_finite(x)


class PoisonedEngine:
    """Stands in for ``MetalIris``: ``0.25 x``, with one bad entry in call ``at``."""

    dtype = text_dtype = attention_dtype = torch.float32
    dit = None

    def __init__(self, at: int, index: int, bad: float):
        self.at, self.index, self.bad, self.calls = at, index, bad, 0

    def encode_text(self, states, mask):
        return states

    def __call__(self, x, t=None, text=None):
        self.calls += 1
        out = 0.25 * x
        if self.calls == self.at:
            out.view(-1)[self.index % out.numel()] = self.bad
        return out


def make_pipeline(tmp_path, monkeypatch) -> IrisPipeline:
    (tmp_path / "config.yaml").write_text("model: {}\n")
    monkeypatch.setattr(pipeline, "StreamingQwen3VLEncoder", LengthEncoder)
    return IrisPipeline(tmp_path, device="cpu")


@seeded(20)
def test_a_non_finite_value_at_any_step_never_becomes_an_image(seed, tmp_path, monkeypatch):
    """Both samplers update each entry by an affine map of the network output at that entry
    whose coefficient on it is nonzero, and feed the entry back to the network. NaN is
    absorbing and an infinity stays non-finite (``inf - inf`` and the solver's final ``0 x``
    give NaN), so one bad entry at any step, in either half of a guided batch, reaches the
    sample before the clamp. The pipeline then raises and records no metadata; the Turbo
    sampler hands the unclamped sample to its ``check``.
    """
    rng, gen = generators(seed)
    steps, bad = rng.randint(1, 6), rng.choice([math.nan, math.inf, -math.inf])
    at, index, scale = rng.randint(1, steps), rng.randrange(10**6), rng.choice([1.0, 3.0])
    pipe = make_pipeline(tmp_path, monkeypatch)
    request = {"height": 16, "width": 32, "steps": steps, "cfg_scale": scale, "seed": seed}

    pipe._engine = PoisonedEngine(0, index, bad)
    (image,) = pipe(["fox"], **request)
    assert image.size == (32, 16) and pipe.last_metadata["steps"] == steps
    pipe._engine = PoisonedEngine(at, index, bad)
    with pytest.raises(FloatingPointError):
        pipe(["fox"], **request)
    assert pipe.last_metadata is None

    sigmas = sorted((rng.uniform(0.05, 1.0) for _ in range(steps)), reverse=True)
    options = {
        "noise": torch.randn(1, 3, 4, 4, generator=gen),
        "device": "cpu",
        "prediction": rng.choice(["v", "x"]),
        "check": require_finite,
    }

    def turbo(engine):
        model = FewStepModel(lambda x, call: engine(x))
        return generate_few_step(model, LengthEncoder(), ["fox"], 4, 4, sigmas, **options)

    assert turbo(PoisonedEngine(0, index, bad)).abs().max() <= 1
    with pytest.raises(FloatingPointError):
        turbo(PoisonedEngine(at, index, bad))


def tiny_dit() -> IrisDiT:
    return IrisDiT(tiny_model_config()).eval()


def toy_engine() -> MetalIris:
    return MetalIris(IrisDiT(RELEASED_TOPOLOGY).eval())


@seeded(15)
def test_sizes_off_the_patch_grid_are_rejected_not_truncated(seed):
    """``F.unfold`` and ``F.fold`` both floor a size that is not a multiple of the patch
    size: the remainder rows would be dropped on the way in and come back as a zero band.
    Both engines must refuse such a size and return exactly the input's size otherwise.
    """
    rng, gen = generators(seed)
    dit, engine = tiny_dit(), toy_engine()
    rows, cols = rng.randint(1, 5), rng.randint(1, 5)
    off = rng.choice([(rng.randint(1, 3), 0), (0, rng.randint(1, 3)), (rng.randint(1, 3), rng.randint(1, 3))])
    t = torch.tensor([500.0])
    y, text = torch.randn(1, 16, 32, generator=gen), torch.randn(1, 16, 256, generator=gen)
    for dh, dw in (off, (0, 0)):
        x = torch.randn(1, 3, 4 * rows + dh, 4 * cols + dw, generator=gen)
        for forward in (lambda x: dit(x, t, y).x, lambda x: engine(x, t, text)):
            if dh or dw:
                with pytest.raises(ValueError, match="not divisible by patch_size 4"):
                    forward(x)
            else:
                with torch.no_grad():
                    assert forward(x).shape == x.shape


@seeded(20)
def test_depth_preprocessing_only_hands_the_network_patch_multiples(seed):
    """Depth resizes each side to ``max(p, round(side s / p) p)``: a positive multiple of
    the patch size by construction, within ``p / 2`` of ``max_side`` on the long side, and
    resizes the prediction back. So no image size can reach the divisibility check above,
    and the depth map always has the input's geometry.
    """
    rng = random.Random(seed)
    width, height, max_side = rng.randint(1, 300), rng.randint(1, 300), rng.choice([0, 16, 100, 256])
    seen = []
    predictor = DepthPredictor.__new__(DepthPredictor)
    predictor.device, predictor.patch, predictor.embeddings, predictor.mask = CPU, 16, None, None
    predictor.model = lambda rgb, embeddings, mask: (seen.append(rgb.shape), rgb[:, :1])[1]
    depth = predictor(Image.new("RGB", (width, height)), max_side=max_side)
    assert depth.shape == (height, width)
    ((_, channels, rows, cols),) = seen
    assert channels == 3 and rows % 16 == cols % 16 == 0 and min(rows, cols) >= 16
    assert max(rows, cols) <= max(16, (max_side or max(width, height)) + 8)


@seeded(10)
def test_shape_caches_stay_bounded_and_serve_exact_tables(seed):
    """Per-size tables are keyed by the request geometry, which a client chooses: without a
    bound, a stream of new sizes grows GPU memory forever. At inference every miss first
    trims the cache to ``SHAPE_CACHE_SIZE - 1`` entries, so it holds at most
    ``SHAPE_CACHE_SIZE`` afterwards, however large it grew while training, and what it
    returns is bitwise the table a cold instance builds.
    """
    rng = random.Random(seed)
    warm = (PixelEmbedder(3, 8, 2).eval(), tiny_dit(), toy_engine())
    cold = (PixelEmbedder(3, 8, 2).eval(), tiny_dit(), toy_engine())

    def caches(embedder, dit, engine):
        return [embedder._pos_cache, dit._rope_img, dit._rope_txt, dit._rope_pix, engine._ropes]

    def tables(embedder, dit, engine, rows, cols, dtype):
        return [
            embedder._pos(2 * rows, 2 * cols, CPU, dtype),
            dit._fetch_rope_img((rows, cols), CPU),
            dit._fetch_rope_txt(rows * cols, CPU),
            dit._fetch_rope_pix((rows, cols), CPU),
            engine._rope((rows, cols), cols)[0].cis,
        ]

    training = False
    for _ in range(40):
        if rng.random() < 0.15:  # training keeps every shape bucket resident
            training = not training
            warm[0].train(training)
            warm[1].train(training)
        shape = (rng.randint(1, 5), rng.randint(1, 5), rng.choice([torch.float32, torch.bfloat16]))
        before = [len(table_cache) for table_cache in caches(*warm)]
        for table_cache in caches(*cold):
            table_cache.clear()
        for cached, built in zip(tables(*warm, *shape), tables(*cold, *shape), strict=True):
            assert cached.dtype == built.dtype and torch.equal(cached, built)
        for index, (table_cache, size) in enumerate(zip(caches(*warm), before, strict=True)):
            if training and index < 4:  # the Metal engine is inference-only: always bounded
                continue
            assert len(table_cache) <= max(SHAPE_CACHE_SIZE, size)
            assert len(table_cache) == size or len(table_cache) <= SHAPE_CACHE_SIZE


class AdapterEngine:
    """Stands in for ``MetalIris`` with a real adapter and position table to mutate."""

    dtype = text_dtype = attention_dtype = torch.float32

    def __init__(self):
        self.dit = torch.nn.Module()
        self.dit.y_embedder = torch.nn.Linear(1, 1, bias=False)
        self.dit.y_pos_embedding = torch.nn.Parameter(torch.ones(1, 1))
        self.calls = 0

    def encode_text(self, states, mask):
        self.calls += 1
        return self.dit.y_embedder(states) + self.dit.y_pos_embedding + len(states)


@seeded(15)
def test_conditioning_cache_never_serves_stale_text(seed, tmp_path, monkeypatch):
    """Cache coherence: whatever happened before, ``_conditioning`` returns bitwise what the
    adapter computes now for this ordered batch.

    A hit requires the same engine, precision, texts in order, and the identity and version
    counter of every input, adapter weight and position table. In-place writes bump the
    counter. Inference-mode tensors have none, so batches containing them are recomputed
    each time and never stored. A hit is a private copy: callers may overwrite the result.
    Each round fills the cache, changes one thing, and asks again for the same batch.
    """
    rng = random.Random(seed)
    pipe = make_pipeline(tmp_path, monkeypatch)
    engines = [AdapterEngine(), AdapterEngine()]
    with torch.inference_mode():
        engines.append(AdapterEngine())  # parameters without version counters

    def write(tensor):
        with torch.inference_mode(tensor.is_inference()), torch.no_grad():
            tensor.add_(rng.choice([1.0, -2.0, 0.5]))

    def adapter_passes() -> int:
        """Checks the result against a fresh adapter pass; returns how many the cache made."""
        with torch.no_grad():
            expected = engine.encode_text(*(torch.cat(parts) for parts in zip(*encodings, strict=True)))
            before = engine.calls
            result = pipe._conditioning(texts, encodings, engine)
        assert torch.equal(result, expected)
        result.add_(100)  # the caller's copy
        return engine.calls - before

    for _ in range(25):
        engine = rng.choice(engines)
        texts = [rng.choice(["a", "bb", "ccc", ""]) for _ in range(rng.randint(1, 3))]
        with torch.inference_mode(rng.random() < 0.25):
            encodings = pipe.encode(texts)
        tensors = [tensor for pair in encodings for tensor in pair] + list(engine.dit.parameters())
        cacheable = not any(tensor.is_inference() for tensor in tensors)
        adapter_passes()
        action = rng.choice(["states", "mask", "weight", "position", "precision", "unload", "nothing"])
        if action in ("states", "mask"):
            write(rng.choice(encodings)[action == "mask"])
        elif action in ("weight", "position"):
            write(engine.dit.y_embedder.weight if action == "weight" else engine.dit.y_pos_embedding)
        elif action == "precision":
            engine.text_dtype = torch.bfloat16 if engine.text_dtype == torch.float32 else torch.float32
        elif action == "unload":
            pipe.unload()
        assert adapter_passes() == (0 if cacheable and action == "nothing" else 1), action
        assert adapter_passes() == (0 if cacheable else 1)
        assert len(pipe._adapted) <= pipe.ADAPTED_CACHE_SIZE
        assert all(text in pipe._encodings for batch in pipe._adapted for text in batch)


# -- HTTP API: validation, browser refusal, queue -----------------------------

VALID = {"prompt": "fox", "width": 16, "height": 16, "steps": 1, "cfg_scale": 1.0, "seed": 0}
ILL_TYPED = {
    "prompt": ["", " \n", None, 7, ["fox"], True],
    "width": [True, 1024.0, "1024", [16], 0, -16, 8, 1000, 2**40],
    "height": [False, 16.5, "16", {"n": 16}, 0, -16, 24, 4096 * 1024],
    "steps": [True, 20.0, "20", 0, -1, MAX_STEPS + 1],
    "cfg_scale": [True, "3", [3], math.nan, math.inf, -math.inf, 10**400],
    "seed": [True, 0.0, "7", -1, 2**63, 2**64],
    "negative_prompt": [0, False, ["x"]],
    "model": ["Turbo", "", 0, ["original"]],
}


def in_domain(params: dict) -> bool:
    width, height = params["width"], params["height"]
    return (
        all(type(params[key]) is int for key in ("width", "height", "steps", "seed"))
        and width >= 16 <= height
        and width % 16 == height % 16 == 0
        and width * height <= MAX_PIXELS
        and 1 <= params["steps"] <= MAX_STEPS
        and type(params["cfg_scale"]) is float
        and math.isfinite(params["cfg_scale"])
        and 0 <= params["seed"] < 2**63
        and isinstance(params["prompt"], str)
        and bool(params["prompt"].strip())
        and isinstance(params["negative_prompt"], str)
        and params["model"] in ("original", "turbo")
    )


@seeded(40)
def test_validate_returns_valid_requests_unchanged_and_nothing_outside_the_domain(seed):
    """JSON has one number type and Python's ``bool`` is an ``int``, so ``true`` would pass
    for a width, ``1e3`` for a step count and ``NaN`` (which ``json.loads`` accepts) for a
    guidance scale; a seed of ``2**63`` overflows the int64 the generator takes.

    Soundness: any body at all either raises ``ValueError`` (the only error the handler
    maps to 400) or yields parameters inside the documented domain. Completeness: a request
    inside the domain comes back unchanged, omitted and null controls as the defaults, so
    the PNG metadata reproduces it; Turbo pins its fixed recipe.
    """
    rng = random.Random(seed)
    cells = rng.randint(1, MAX_PIXELS // 256)
    columns = rng.randint(1, cells)
    controls = {
        "width": 16 * columns,
        "height": 16 * (cells // columns),
        "steps": rng.choice([1, MAX_STEPS, rng.randint(1, MAX_STEPS)]),
        "cfg_scale": rng.choice([0, 1, -2.5, 1e308, rng.uniform(0, 20)]),
        "seed": rng.choice([0, 2**63 - 1, rng.randrange(2**63)]),
        "negative_prompt": rng.choice(["", "blur"]),
    }
    defaults = {"width": 1024, "height": 1024, "seed": 0, **vars(DEFAULTS)}
    request = {"prompt": rng.choice(["fox", " a b ", "狐"])}
    expected = {**request, "model": "original"}
    for key, value in controls.items():
        how = rng.choice(["given", "given", "null", "omitted"])
        if how != "omitted":
            request[key] = value if how == "given" else None
        expected[key] = value if how == "given" else defaults[key]
    expected["cfg_scale"] = float(expected["cfg_scale"])
    if expected["width"] * expected["height"] <= MAX_PIXELS:
        assert validate(request, DEFAULTS) == expected and in_domain(expected)
    else:  # one given side against the other side's 1024 default
        with pytest.raises(ValueError, match="multiples of 16"):
            validate(request, DEFAULTS)
    turbo = validate({"prompt": "fox", "model": "turbo", "seed": request.get("seed")}, DEFAULTS)
    assert (turbo["steps"], turbo["cfg_scale"], turbo["negative_prompt"]) == (4, 1.0, "")

    pool = [value for values in ILL_TYPED.values() for value in values] + list(VALID.values())
    pool += [None, 1, 32, 2**63 - 1, 0.5, "original", "turbo", {}, []]
    for _ in range(60):
        body = {
            key: rng.choice(pool) for key in rng.sample([*ILL_TYPED, "order", "shift"], rng.randint(0, 6))
        }
        body = rng.choice([body, {"prompt": "fox", **body}, {**VALID, **body}, rng.choice(pool)])
        try:
            params = validate(body, DEFAULTS)
        except ValueError:
            continue
        assert in_domain(params), body


@pytest.fixture(scope="module")
def api():
    class Pipe:
        cfg, loaded, model = SimpleNamespace(sample=DEFAULTS), True, "original"

        def __call__(self, prompts, height, width, **options):
            return [Image.new("RGB", (width, height))]

    runner = JobRunner(Models(Pipe(), load_task=lambda name: None), max_queued=8)
    httpd = LocalServer(("127.0.0.1", 0), make_handler(runner))
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield SimpleNamespace(runner=runner, httpd=httpd, host=f"127.0.0.1:{httpd.server_port}")
    httpd.shutdown()
    httpd.server_close()


def send(api, method: str, path: str, headers: dict, body: bytes = b"") -> tuple[int, bytes]:
    """A request with exactly these headers, which urllib would normalize."""
    connection = http.client.HTTPConnection("127.0.0.1", api.httpd.server_port, timeout=10)
    try:
        connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for name, value in headers.items():
            connection.putheader(name, value)
        connection.endheaders(body)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def post_image(api, body: bytes, **headers) -> tuple[int, bytes]:
    headers = {"Host": api.host, "Content-Length": str(len(body)), **headers}
    return send(api, "POST", "/v1/images", headers, body)


@pytest.mark.parametrize(
    ("field", "value"),
    [(field, value) for field, values in ILL_TYPED.items() for value in values],
    ids=lambda value: repr(value)[:24],
)
def test_one_ill_typed_field_rejects_the_whole_request(api, field, value):
    """Each entry of ``ILL_TYPED`` alone must reject an otherwise valid request, at the
    function and on the wire (400, nothing queued): no field is coerced, clamped or
    defaulted when it is present with the wrong type or out of range.
    """
    body = {**VALID, field: value}
    with pytest.raises(ValueError):
        validate(body, DEFAULTS)
    jobs = len(api.runner.jobs)
    assert post_image(api, json.dumps(body).encode())[0] == 400
    assert len(api.runner.jobs) == jobs


def test_lengths_and_literals_on_the_wire(api):
    """Raw bytes a JSON encoder would not emit, and lengths that are not lengths. Every
    request is answered; only the well-formed one is queued, with its 63-bit seed intact,
    and the two intake places are free again afterwards.
    """
    for length in ("-1", "+0", "+5", "0_0", "5_0", "5 0", "\xb2", "1e3", "0x10", "ten", ""):
        assert post_image(api, b"", **{"Content-Length": length})[0] == 400
    assert post_image(api, b"", **{"Content-Length": str(MAX_JSON_BYTES + 1)})[0] == 413
    for literal in (
        b'{"prompt":"x","cfg_scale":1e999}',
        b'{"prompt":"x","cfg_scale":-Infinity}',
        b'{"prompt":"x","width":16.0,"height":16}',
        b'{"prompt":"x","steps":1e0}',
        b'{"prompt":"x","seed":9223372036854775808}',
        b'{"prompt":"x"',
        b"\xff\xfe",
        b"[]",
        b"null",
        b'"prompt"',
    ):
        assert post_image(api, literal)[0] == 400, literal
    body = b'{"prompt":"x","width":16,"height":32,"steps":1,"seed":9223372036854775807,"cfg_scale":7}'
    status, answer = post_image(api, body)
    assert status == 202
    job = api.runner.jobs[json.loads(answer)["id"]]
    eventually(lambda: job.status == "done")
    assert job.params["seed"] == 2**63 - 1 and job.params["cfg_scale"] == 7.0 and job.png

    def intake_is_free():
        held = [api.runner.intake.acquire(blocking=False) for _ in range(2)]
        for _ in filter(None, held):
            api.runner.intake.release()
        return all(held)

    eventually(intake_is_free)


def test_browser_and_foreign_host_requests_are_refused_before_any_effect(api):
    """The server has no authentication, and any web page can reach localhost. A request
    is served only if it cannot come from a page: no ``Origin``, no ``Sec-Fetch-Site`` other
    than ``none``, and a ``Host`` naming loopback or the bound address (a rebinding page
    sends its own name). The decision precedes routing, so a refused POST or DELETE with a
    valid payload changes nothing. Bound to a wildcard, only the host check is skipped.
    """
    port = api.httpd.server_port
    hosts = {
        f"127.0.0.1:{port}": True,
        "127.0.0.1": True,
        f"localhost:{port}": True,
        f"[::1]:{port}": True,
        "evil.example": False,
        f"evil.example:{port}": False,
        f"127.0.0.1.evil.example:{port}": False,
        f"localhost.evil.example:{port}": False,
        f"0.0.0.0:{port}": False,
        f"[::ffff:127.0.0.1]:{port}": False,
        "[::1x": False,
        "[::1]:bad": False,
        "localhost:80@evil.example": False,
        None: False,
    }
    origins = [None, "null", "https://evil.example", f"http://127.0.0.1:{port}"]
    fetch_sites = [None, "none", "cross-site", "same-site", "same-origin"]
    valid = json.dumps(VALID).encode()
    served = {
        "GET": ("/v1/health", b"", 200),
        "POST": ("/v1/images", b"[]", 400),
        "DELETE": ("/v1/jobs/0", b"", 404),
    }
    jobs = dict(api.runner.jobs)
    cases = [(h, o, s, m) for h in hosts for o in origins for s in fetch_sites for m in served]
    for host, origin, fetch_site, method in cases:
        refused = origin is not None or fetch_site not in (None, "none") or not hosts[host]
        path, body, status = served[method]
        body = valid if refused and method == "POST" else body
        headers = {"Host": host, "Origin": origin, "Sec-Fetch-Site": fetch_site}
        headers = {name: value for name, value in headers.items() if value is not None}
        if method == "POST":
            headers["Content-Length"] = str(len(body))
        got = send(api, method, path, headers, body)[0]
        assert got == (403 if refused else status), (host, origin, fetch_site, method)
    assert api.runner.jobs == jobs and api.runner.queued == 0

    bound = api.httpd.server_name
    api.httpd.server_name = "0.0.0.0"  # as if bound to every interface
    try:
        assert send(api, "GET", "/v1/health", {"Host": "evil.example"})[0] == 200
        assert send(api, "GET", "/v1/health", {"Host": "evil.example", "Origin": "null"})[0] == 403
    finally:
        api.httpd.server_name = bound


@seeded(10)
def test_the_queue_is_a_bounded_fifo_whose_cancelled_places_free_at_once(seed):
    """Model: one running job plus a FIFO of at most ``max_queued`` waiting ones.

    ``submit`` fails with ``queue.Full`` iff the FIFO is full. Cancelling a waiting job
    removes it under the lock, so its place is free before ``cancel`` returns, it never
    runs, and it holds no input. Jobs run in submission order. A job cancelled while
    running finishes as cancelled without a result. Finished jobs beyond ``KEEP_FINISHED``
    are forgotten, so the table never exceeds ``KEEP_FINISHED + max_queued + 1``.
    """
    rng = random.Random(seed)
    max_queued = rng.randint(1, 4)
    runner = JobRunner(SimpleNamespace(), max_queued)
    gate, ran = threading.Event(), []

    def work(job):
        assert gate.wait(10)
        ran.append(job.id)
        return b"png"

    first = runner.submit("image", {}, work)
    eventually(lambda: first.status == "running")
    waiting, cancelled = [], []
    for _ in range(rng.randint(60, 160)):
        if rng.random() < 0.6:
            if len(waiting) == max_queued:
                with pytest.raises(queue.Full):
                    runner.submit("image", {}, work)
            else:
                waiting.append(runner.submit("image", {}, work))
        elif waiting or cancelled:
            job = rng.choice(waiting + cancelled[-1:])  # cancelling twice is harmless
            runner.cancel(job)
            if job in waiting:
                waiting.remove(job)
                cancelled.append(job)
            assert job.status == "cancelled" and job.work is None and job.png is None
        assert runner.queued == len(waiting) and runner.full == (len(waiting) == max_queued)
        assert [job.status for job in waiting] == ["queued"] * len(waiting)
        assert len(runner.jobs) <= KEEP_FINISHED + max_queued + 1
    cancel_running = rng.random() < 0.5
    if cancel_running:
        runner.cancel(first)
    gate.set()
    eventually(lambda: all(job.status in ("done", "cancelled") for job in [first, *waiting]))
    assert ran == [job.id for job in [first, *waiting]]
    assert (first.status, first.png) == (("cancelled", None) if cancel_running else ("done", b"png"))
    assert all(job.status == "done" and job.png == b"png" and job.work is None for job in waiting)
    assert all(job.status == "cancelled" and job.seconds is None for job in cancelled)
    assert len({job.id for job in [first, *waiting, *cancelled]}) == 1 + len(waiting) + len(cancelled)


@seeded(10)
def test_model_switches_share_prompt_lru_across_cancellation_and_unload(seed, tmp_path, monkeypatch):
    """Switching or unloading discards the network, but both models see the same successful encodings."""
    rng = random.Random(seed)
    capacity = rng.randint(2, 5)
    monkeypatch.setattr(IrisPipeline, "ENCODING_CACHE_SIZE", capacity)
    monkeypatch.setattr(pipeline, "release_memory", lambda: None)
    monkeypatch.setattr(server, "release_memory", lambda: None)
    monkeypatch.setattr(pipeline, "load_dit", lambda *args, **kwargs: object())
    monkeypatch.setattr(IrisPipeline, "_make_engine", lambda self, dit: dit)
    original = make_pipeline(tmp_path, monkeypatch)
    (tmp_path / "distill.yaml").write_text(
        "dmd: {sigmas: [1.0, 0.938, 0.833, 0.625], deterministic: true, method: tdm}"
    )
    models = Models(original, None, lambda name: IrisPipeline(tmp_path, device="cpu"))
    misses = []

    class Encoder(LengthEncoder):
        def encode(self, texts, raise_if_cancelled=None):
            if raise_if_cancelled:
                raise_if_cancelled()
            misses.extend(texts)
            return super().encode(texts)

    def cancel():
        raise server.Cancelled

    monkeypatch.setattr(pipeline, "StreamingQwen3VLEncoder", Encoder)
    prompts = ["a" * n for n in range(1, capacity + 4)]
    lru = prompts[:capacity]
    original.encode(lru)
    turbo = models.text_to_image("turbo")
    assert turbo.model == "turbo" and turbo.text_cache is original.text_cache
    for step in range(24):
        name = "turbo" if step % 2 == 0 else "original"
        pipe = models.text_to_image(name)
        if step % 5 == 1:
            with pytest.raises(server.Cancelled):
                pipe._prepare(["cancel"], raise_if_cancelled=cancel)
            assert list(pipe._encodings) == lru and models.loaded_model is None
        prompt = prompts[-1] if step == 0 else rng.choice(prompts)
        before = len(misses)
        (entry,), engine = pipe._prepare([prompt])
        assert entry[0].item() == len(prompt)
        assert len(misses) - before == int(prompt not in lru)
        if prompt in lru:
            lru.remove(prompt)
        lru = [*lru, prompt][-capacity:]
        assert list(original._encodings) == list(turbo._encodings) == lru
        assert models.loaded_model == name
        if step % 4 == 2:
            models.unload_all()
            assert models.resident is None
            cached, reloaded = pipe._prepare([prompt])
            assert cached[0] is entry and reloaded is not engine and models.loaded_model == name


@seeded(15)
def test_at_most_one_network_is_resident_across_any_switch_sequence(seed, monkeypatch):
    """A 24 GB Mac holds one network. Whatever order generation models and task models are
    asked for, and whichever loads fail, asking for one first drops every other: after each
    call at most one of {a loaded pipeline, a task model} exists, and ``resident`` and
    ``loaded_model`` name exactly that one.
    """
    rng = random.Random(seed)
    monkeypatch.setattr(server, "release_memory", lambda: None)

    class Pipe:
        def __init__(self, model):
            self.model, self.loaded, self.cfg = model, False, SimpleNamespace(sample=DEFAULTS)

        def unload(self):
            self.loaded = False

    pipes = {"original": Pipe("original")}

    def load_generation(model):
        if rng.random() < 0.25:
            raise RuntimeError("load failed")
        return pipes.setdefault(model, Pipe(model))

    def load_task(name):
        if rng.random() < 0.25:
            raise RuntimeError("load failed")
        return object()

    models = Models(pipes["original"], load_task, load_generation)
    for _ in range(40):
        kind, name = rng.choice(
            [("model", "original"), ("model", "turbo"), ("task", "depth"), ("task", "restoration")]
        )
        try:
            if kind == "model":
                models.text_to_image(name).loaded = True  # the pipeline loads when it runs
            else:
                models.task(name)
        except RuntimeError:
            name = None
        loaded = [pipe.model for pipe in pipes.values() if pipe.loaded]
        task = models._task[0] if models._task else None
        assert len(loaded) + (task is not None) <= 1
        assert models.resident == (task or ("text-to-image" if loaded else None))
        assert models.loaded_model == (loaded[0] if loaded else None)
        if name is not None:
            assert (task or loaded[0]) == name


FLAT_SHARDS = [
    "model-00001-of-00002.safetensors",
    "weights.safetensors",
    "a b.safetensors",
    "..x.safetensors",
]
TEXT_CONFIG = {
    "hidden_size": 64,
    "num_hidden_layers": 5,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "rms_norm_eps": 1e-6,
    "rope_theta": 5e6,
}


HOSTILE_SHARDS = [
    "../{flat}",
    "sub/{flat}",
    "./{flat}",
    "sub/../{flat}",
    "{flat}/",
    "{tmp}/{flat}",
    "..\\{flat}",
    "sub\\{flat}",
    ".",
    "..",
    "",
    None,
    7,
    ["{flat}"],
    {"shard": "{flat}"},
]


@pytest.mark.parametrize("flat", FLAT_SHARDS)
@pytest.mark.parametrize("shard", [*HOSTILE_SHARDS, "{flat}"], ids=repr)
def test_only_flat_shard_names_inside_the_snapshot_are_ever_used(shard, flat, tmp_path, monkeypatch):
    """A weight map is data from the Hub. A shard name with a separator, a dot segment or
    an absolute path would make the cache lookup accept, and the encoder read, files
    outside the snapshot.

    Names are flat or hostile by construction, and every hostile target exists as a
    non-empty file, so only the name can reject it. Hostile: no cached snapshot, and the
    encoder raises before opening any weight. Flat: both accept, and every shard path is a
    direct child of the snapshot.
    """
    root = tmp_path / "hub" / "snapshot"
    root.mkdir(parents=True)
    is_hostile = shard != "{flat}"
    if isinstance(shard, str):
        shard = shard.format(flat=flat, tmp=tmp_path)
    shards = ["first.safetensors", shard, "last.safetensors"]
    for shard in shards:
        target = root / shard if isinstance(shard, str) else root
        assert tmp_path in target.resolve().parents  # the fixture never writes outside its directory
        if not target.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"weights")
    index = {"weight_map": {f"tensor{i}": shard for i, shard in enumerate(shards)}}
    for name, content in {
        "config.json": {"text_config": TEXT_CONFIG},
        "model.safetensors.index.json": index,
        "tokenizer.json": {},
        "tokenizer_config.json": {},
    }.items():
        (root / name).write_text(json.dumps(content))

    monkeypatch.setattr(cache, "try_to_load_from_cache", lambda repo, name, revision: str(root / name))
    assert cache.cached_snapshot("repo", "a" * 40, language=True) == (None if is_hostile else root)

    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [1, 2, 3])
    auto = SimpleNamespace(from_pretrained=lambda path: tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=auto))
    monkeypatch.setattr(text_module, "read_header", lambda *args, **kwargs: pytest.fail("opened a weight"))
    cfg = TextEncoderConfig(pretrained=str(root), dim=64, max_length=24, hidden_layers=[1])
    if is_hostile:
        with pytest.raises(ValueError, match="flat shard files"):
            text_module.StreamingQwen3VLEncoder(cfg, CPU)
    else:
        encoder = text_module.StreamingQwen3VLEncoder(cfg, CPU)
        assert all(path.parent == root and path.is_file() for path in encoder._weight_map.values())


@pytest.mark.parametrize("overrun", [{"col_offset": HEAD_DIM}, {"cis_offset": 2}, {"offset": 2}], ids=str)
def test_out_of_range_kernel_offsets_are_rejected_on_every_device(overrun):
    """Offsets address raw GPU buffers, so the Metal path requires
    ``col_offset + heads * 128 <= width`` and ``cis_offset + tokens <= len(cis)``. The CPU
    fallback slices instead: a slice that runs off the end shrinks silently, and once it
    shrinks to one head or one row the assignment broadcasts it, a wrong result where the
    GPU raises. The same call must be refused on both.
    """
    tokens, heads = 3, 2
    x = torch.randn(1, tokens, heads * HEAD_DIM, generator=torch.Generator().manual_seed(0))
    cis = torch.ones(tokens, HEAD_DIM // 2, 2)
    with pytest.raises(ValueError):
        qk_norm_rope_nhd(x, torch.ones(HEAD_DIM), cis, 1e-6, heads, **overrun)
