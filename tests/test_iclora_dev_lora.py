"""Unit tests for IC-LoRA dev-mode LoRA fusion + dev-transformer detection.

Covers the two behavioral guarantees added when running the Comfy IC-LoRA recipe
(dev checkpoint + task IC-LoRA @1.0 + distilled LoRA @0.5 fused together):

- ``ICLoraPipeline._effective_lora_paths`` — appends the distilled LoRA in dev
  mode (relative paths resolved against ``model_dir``, absolute passed through),
  leaves the IC-LoRA list untouched in distilled mode, and hard-fails on a
  missing distilled LoRA. This is the core of the fix: a future refactor that
  drops the distilled LoRA from the generation pass (the original bug) breaks
  these tests.
- ``ICLoraPipeline.__init__`` — a supplied ``--dev-transformer`` that does not
  exist raises immediately rather than silently reverting to distilled mode
  (which would also drop the distilled LoRA and reproduce the bad-output config).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from ltx_pipelines_mlx.cli import _cmd_ic_lora
from ltx_pipelines_mlx.ic_lora import (
    ICLoraPipeline,
    _quality_guider_params,
    _resolve_stage1_steps,
    _stage1_sigmas,
)
from ltx_pipelines_mlx.scheduler import DISTILLED_SIGMAS


def _bare_pipe(
    model_dir: Path,
    *,
    dev_mode: bool,
    distilled_lora_path: str | None,
    distilled_lora_strength: float = 0.5,
    lora_paths: list[tuple[str, float]] | None = None,
) -> ICLoraPipeline:
    """Construct just enough of ICLoraPipeline to exercise _effective_lora_paths.

    Bypasses the heavy __init__ (model dir resolve, block construction, LoRA
    download) via object.__new__ and sets only the attributes the method reads.
    """
    pipe = object.__new__(ICLoraPipeline)
    pipe.model_dir = Path(model_dir)
    pipe.dev_mode = dev_mode
    pipe.distilled_lora_path = distilled_lora_path
    pipe.distilled_lora_strength = distilled_lora_strength
    pipe._lora_paths = list(lora_paths or [])
    return pipe


# --- _effective_lora_paths ---------------------------------------------------


def test_distilled_mode_returns_ic_lora_only(tmp_path):
    """Non-dev mode ignores the distilled LoRA even if one is configured."""
    ic = [("ic.safetensors", 1.0)]
    pipe = _bare_pipe(tmp_path, dev_mode=False, distilled_lora_path="distilled.safetensors", lora_paths=ic)
    assert pipe._effective_lora_paths() == ic


def test_dev_mode_appends_distilled_relative(tmp_path):
    """Dev mode appends the distilled LoRA at its strength, resolved vs model_dir."""
    distilled = tmp_path / "distilled.safetensors"
    distilled.write_bytes(b"")
    ic = [("ic.safetensors", 1.0)]
    pipe = _bare_pipe(
        tmp_path,
        dev_mode=True,
        distilled_lora_path="distilled.safetensors",
        distilled_lora_strength=0.5,
        lora_paths=ic,
    )
    assert pipe._effective_lora_paths() == [*ic, (str(distilled), 0.5)]


def test_dev_mode_appends_distilled_absolute(tmp_path):
    """An absolute distilled path is passed through unchanged (not re-rooted)."""
    other = tmp_path / "elsewhere"
    other.mkdir()
    distilled = other / "distilled.safetensors"
    distilled.write_bytes(b"")
    pipe = _bare_pipe(
        tmp_path,
        dev_mode=True,
        distilled_lora_path=str(distilled),
        distilled_lora_strength=0.25,
        lora_paths=[("ic.safetensors", 1.0)],
    )
    assert pipe._effective_lora_paths()[-1] == (str(distilled), 0.25)


def test_dev_mode_missing_distilled_raises(tmp_path):
    """A configured-but-absent distilled LoRA fails fast with a clear error."""
    pipe = _bare_pipe(tmp_path, dev_mode=True, distilled_lora_path="nope.safetensors", lora_paths=[])
    with pytest.raises(FileNotFoundError, match="Distilled LoRA not found"):
        pipe._effective_lora_paths()


def test_dev_mode_without_distilled_configured(tmp_path):
    """Dev mode with no distilled LoRA set leaves the IC-LoRA list untouched."""
    ic = [("ic.safetensors", 1.0)]
    pipe = _bare_pipe(tmp_path, dev_mode=True, distilled_lora_path=None, lora_paths=ic)
    assert pipe._effective_lora_paths() == ic


def test_quality_mode_excludes_distilled_lora(tmp_path):
    """Pure-dev quality inference fuses only the task IC-LoRA."""
    (tmp_path / "distilled.safetensors").write_bytes(b"")
    ic = [("ic.safetensors", 1.4)]
    pipe = _bare_pipe(
        tmp_path,
        dev_mode=True,
        distilled_lora_path="distilled.safetensors",
        lora_paths=ic,
    )
    assert pipe._effective_lora_paths(include_distilled=False) == ic


# --- quality-mode schedule and guidance -------------------------------------


def test_fast_mode_rejects_more_than_eight_steps():
    """Fast mode must not silently truncate a requested production schedule."""
    with pytest.raises(ValueError, match="at most 8"):
        _resolve_stage1_steps(30, quality_mode=False)


def test_generate_rejects_fast_thirty_steps_before_loading_models():
    """The public pipeline fails before touching Gemma or the transformer."""
    pipe = object.__new__(ICLoraPipeline)
    with pytest.raises(ValueError, match="at most 8"):
        pipe.generate(prompt="test", video_conditioning=[], frame_rate=24.0, stage1_steps=30)


def test_cli_rejects_fast_thirty_steps_before_resolving_model():
    """CLI users receive the schedule error even when the model path is bad."""
    args = SimpleNamespace(
        quality_mode=False,
        dev_transformer=None,
        skip_stage_2=False,
        upsample_only=False,
        refine_steps=None,
        stage1_steps=30,
    )
    with pytest.raises(SystemExit, match="at most 8"):
        _cmd_ic_lora(args)


def test_fast_mode_default_schedule_is_unchanged():
    """The existing eight-step Comfy path remains byte-for-byte scheduled."""
    steps = _resolve_stage1_steps(None, quality_mode=False)
    assert _stage1_sigmas(steps, quality_mode=False, num_tokens=1024) == DISTILLED_SIGMAS


def test_quality_mode_uses_full_dynamic_schedule():
    """Thirty requested quality steps produce thirty real denoise intervals."""
    steps = _resolve_stage1_steps(None, quality_mode=True)
    sigmas = _stage1_sigmas(steps, quality_mode=True, num_tokens=1024)
    assert steps == 30
    assert len(sigmas) == 31
    assert sigmas[0] == pytest.approx(1.0)
    assert sigmas[-1] == pytest.approx(0.0)


def test_quality_mode_requires_dev_before_loading_models():
    """Guidance cannot accidentally run against distilled transformer weights."""
    pipe = object.__new__(ICLoraPipeline)
    pipe.dev_mode = False
    with pytest.raises(ValueError, match="requires a dev transformer"):
        pipe.generate(prompt="test", video_conditioning=[], frame_rate=24.0, quality_mode=True)


def test_quality_guidance_is_video_only_stg():
    """Official block 29 maps to local index 28 and audio STG stays disabled."""
    video, audio = _quality_guider_params(cfg_scale=4.0, stg_scale=1.0, stg_block=29)
    assert video.cfg_scale == 4.0
    assert video.stg_scale == 1.0
    assert video.stg_blocks == [28]
    assert audio.cfg_scale == 7.0
    assert audio.stg_scale == 0.0
    assert audio.stg_blocks == []


def test_quality_guidance_rejects_invalid_block():
    """The public one-based block number cannot address outside the 48-layer DiT."""
    with pytest.raises(ValueError, match=r"\[1, 48\]"):
        _quality_guider_params(cfg_scale=4.0, stg_scale=1.0, stg_block=49)


# --- dev-transformer detection (via real __init__) ---------------------------


def test_missing_dev_transformer_hard_fails(tmp_path):
    """A supplied --dev-transformer that doesn't exist raises, no silent fallback."""
    with pytest.raises(FileNotFoundError, match="dev-transformer"):
        ICLoraPipeline(model_dir=str(tmp_path), lora_paths=None, dev_transformer="missing.safetensors")


def test_present_dev_transformer_enables_dev_mode(tmp_path):
    (tmp_path / "transformer.safetensors").write_bytes(b"")
    pipe = ICLoraPipeline(model_dir=str(tmp_path), lora_paths=None, dev_transformer="transformer.safetensors")
    assert pipe.dev_mode is True
    assert pipe.dev_transformer_name == "transformer.safetensors"


def test_no_dev_transformer_stays_distilled_mode(tmp_path):
    pipe = ICLoraPipeline(model_dir=str(tmp_path), lora_paths=None)
    assert pipe.dev_mode is False
