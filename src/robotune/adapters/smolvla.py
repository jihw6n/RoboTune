"""SmolVLA (LeRobot) adapter.

The inference path of `lerobot.policies.smolvla` is re-expressed as three tensor-only stage functions

    vision  : SigLIP encoder + connector, once per camera
    prefill : VLM prefix pass that produces the per-layer key/value cache
    action  : flow-matching action expert, `num_steps` denoising steps over that cache

so that each stage can be timed on its own and execution settings (precision, attention kernel,
KV-cache handling, compilation backend, input resolution, number of denoising steps) can be
switched without touching the weights. With the baseline config the result is bit-identical to
`SmolVLAPolicy.predict_action_chunk` (see tests/test_smolvla_gpu.py).
"""

from __future__ import annotations

import gc
import math
from importlib import resources
from typing import Any

import numpy as np

from ..space import Config, ConfigSpace, Knob
from .base import NullClock, StageClock, VLAAdapter

PRECISIONS = ("fp32", "fp32_tf32", "mixed", "mixed_tf32", "bf16", "fp16")
_BITS = {"fp32": 32, "bf16": 16, "fp16": 16}


def smolvla_space(variant: str = "basic") -> ConfigSpace:
    """Execution-config space. "basic": the six knobs of the exhaustively measured table (1,008 configs).
    "staged": the same model with settings a deployment engineer also has per stage -- compilation
    chosen separately for each stage, camera batching, instruction padding, one more resolution and
    a finer step grid (10 knobs, 69,984 configs; too many to measure exhaustively)."""
    if variant == "staged":
        return _staged_space()
    if variant == "loop":
        return _loop_space()
    if variant != "basic":
        raise ValueError(f"unknown space variant {variant!r} (basic, staged, loop)")
    return ConfigSpace(
        [
            Knob(
                "precision",
                PRECISIONS,
                default="mixed",
                reference="fp32",
                label="연산 정밀도",
                help="가중치·연산 자료형. mixed는 LeRobot 기본값(Vision FP32 + LLM/Action Expert BF16), "
                "_tf32는 FP32 행렬곱에 TF32 허용.",
                value_labels={
                    "fp32": "FP32",
                    "fp32_tf32": "FP32 + TF32",
                    "mixed": "혼합(LeRobot 기본)",
                    "mixed_tf32": "혼합 + TF32",
                    "bf16": "BF16",
                    "fp16": "FP16",
                },
            ),
            Knob(
                "attn",
                ("eager", "sdpa"),
                default="eager",
                reference="eager",
                label="Attention 구현",
                help="eager: LeRobot 기본(행렬곱+softmax, FP32 승격). sdpa: PyTorch scaled_dot_product_attention 커널.",
                value_labels={"eager": "Eager(기본)", "sdpa": "SDPA 커널"},
            ),
            Knob(
                "kv_cache",
                ("per_step", "precomputed"),
                default="per_step",
                reference="per_step",
                label="KV Cache 처리",
                help="Action Expert의 cross-attention이 쓰는 prefix K/V 투영을 denoise step마다 다시 계산할지(per_step), "
                "추론당 1회만 미리 계산해 재사용할지(precomputed).",
                value_labels={"per_step": "매 step 재투영(기본)", "precomputed": "1회 사전투영"},
            ),
            Knob(
                "compile",
                ("none", "default", "reduce-overhead"),
                default="none",
                reference="none",
                label="컴파일 백엔드",
                help="torch.compile 모드. reduce-overhead는 CUDA Graph로 커널 호출 오버헤드를 제거한다. "
                "컴파일에는 설정당 수십 초가 든다.",
                value_labels={"none": "없음(기본)", "default": "torch.compile", "reduce-overhead": "torch.compile + CUDA Graph"},
                setup_cost_s={"default": 20.0, "reduce-overhead": 20.0},  # rough: torch.compile takes tens of seconds
            ),
            Knob(
                "image_size",
                (512, 384),
                default=512,
                reference=512,
                label="입력 해상도",
                help="카메라 영상을 Vision Encoder에 넣기 전 맞추는 한 변 크기(px). 줄이면 시각 토큰 수가 줄지만 출력이 달라진다.",
                value_labels={512: "512 px", 384: "384 px"},
            ),
            Knob(
                "num_steps",
                (10, 8, 6, 5, 4, 3, 2),
                default=10,
                reference=10,
                level="run",
                label="Denoise step 수",
                help="Flow-matching Action Expert의 적분 step 수. 줄이면 Action 단계가 비례해 빨라지지만 출력이 달라진다.",
                value_labels={n: f"{n} step" for n in (10, 8, 6, 5, 4, 3, 2)},
            ),
        ]
    )


_COMPILE_VALUES = ("none", "default", "reduce-overhead")
_COMPILE_LABELS = {"none": "없음(기본)", "default": "torch.compile", "reduce-overhead": "torch.compile + CUDA Graph"}
STAGED_STEPS = (10, 9, 8, 7, 6, 5, 4, 3, 2)


LOOP_ACTION_STEPS = (10, 50, 25, 5, 3)


def _loop_space() -> ConfigSpace:
    """The basic execution knobs plus the control-loop setting a deployment team tunes first: how many
    actions of each predicted chunk the robot executes before it observes and plans again."""
    return ConfigSpace(
        [
            *smolvla_space("basic").knobs,
            Knob(
                "n_action_steps",
                LOOP_ACTION_STEPS,
                default=10,
                reference=10,
                level="run",
                label="실행할 action 수",
                help="예측한 action chunk(50개) 중 몇 개를 실행한 뒤 다시 관측·추론할지. 줄이면 로봇이 새 관측에 빨리 반응하지만 "
                "추론을 더 자주 하게 된다. 체크포인트 기본값은 10.",
                value_labels={n: f"{n}개" for n in LOOP_ACTION_STEPS},
            ),
        ]
    )


def _staged_space() -> ConfigSpace:
    basic = {k.name: k for k in smolvla_space("basic").knobs}

    def compile_knob(stage: str, label: str) -> Knob:
        return Knob(
            f"compile_{stage}",
            _COMPILE_VALUES,
            default="none",
            reference="none",
            label=f"컴파일: {label}",
            help=f"{label} 단계에만 적용하는 torch.compile 모드.",
            value_labels=_COMPILE_LABELS,
            setup_cost_s={"default": 7.0, "reduce-overhead": 7.0},  # rough: a third of compiling all three stages
        )

    return ConfigSpace(
        [
            basic["precision"],
            basic["attn"],
            basic["kv_cache"],
            compile_knob("vision", "Vision Encoder"),
            compile_knob("prefill", "LLM Prefill"),
            compile_knob("action", "Action Expert"),
            Knob(
                "vision_batch",
                ("sequential", "batched"),
                default="sequential",
                reference="sequential",
                label="카메라 인코딩",
                help="카메라 영상을 한 장씩 Vision Encoder에 넣을지(LeRobot 기본), 한 배치로 묶어 한 번에 넣을지.",
                value_labels={"sequential": "한 장씩(기본)", "batched": "한 배치로"},
            ),
            Knob(
                "lang_pad",
                ("max_length", "longest"),
                default="max_length",
                reference="max_length",
                label="지시문 패딩",
                help="지시문 토큰을 최대 길이까지 패딩할지(기본), 실제 길이만 쓸지. 실제 길이만 쓰면 prefix가 짧아지지만 "
                "지시문마다 입력 크기가 달라져 컴파일된 코드를 길이별로 다시 만든다.",
                value_labels={"max_length": "최대 길이(기본)", "longest": "실제 길이"},
            ),
            Knob(
                "image_size",
                (512, 448, 384),
                default=512,
                reference=512,
                label="입력 해상도",
                help=basic["image_size"].help,
                value_labels={512: "512 px", 448: "448 px", 384: "384 px"},
            ),
            Knob(
                "num_steps",
                STAGED_STEPS,
                default=10,
                reference=10,
                level="run",
                label="Denoise step 수",
                help=basic["num_steps"].help,
                value_labels={n: f"{n} step" for n in STAGED_STEPS},
            ),
        ]
    )


def _rope_tables(positions, head_dim: int, max_wavelength: float = 10_000):
    """cos/sin tables of lerobot's `apply_rope`, computed once per position layout."""
    import torch

    d_half = head_dim // 2
    freq_exponents = (2.0 / head_dim) * torch.arange(d_half, dtype=torch.float32, device=positions.device)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(torch.float32)
    radians = radians[..., None, :]
    return torch.cos(radians), torch.sin(radians)


def _rope(x, cos, sin):
    """Same arithmetic as lerobot's `apply_rope` (float32 rotation, cast back)."""
    import torch

    dtype = x.dtype
    x = x.to(torch.float32)
    x1, x2 = x.split(x.shape[-1] // 2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class SmolVLAAdapter(VLAAdapter):
    name = "smolvla"
    stages = ("vision", "prefill", "action")

    def __init__(self, model_id: str = "lerobot/smolvla_libero", device: str = "cuda", fixture: str = "libero_obs_v1.npz", variant: str = "basic"):
        self.model_id = model_id
        self.device = device
        self.fixture = fixture
        self.variant = variant
        self._space = smolvla_space(variant)
        self._loaded = False
        self._config: Config | None = None
        self._plans: dict[tuple, dict] = {}
        self._pos_emb: dict[int, Any] = {}
        self._time_embs: dict[int, Any] = {}

    # ------------------------------------------------------------------ static description
    def space(self) -> ConfigSpace:
        return self._space

    def describe(self) -> dict[str, Any]:
        self._require_loaded()
        return dict(self._desc)

    def features(self, config: Config) -> dict[str, float]:
        """Structural features of a config. Pure function of (model descriptor, config)."""
        d = self._desc if self._loaded else STATIC_DESC
        fn = {"staged": smolvla_staged_features, "loop": smolvla_loop_features}.get(self.variant, smolvla_features)
        return fn(config, d)

    features.sets = None  # type: ignore[attr-defined]  # replaced below, see SMOLVLA_FEATURE_SETS

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

        self.torch = torch
        cfg = PreTrainedConfig.from_pretrained(self.model_id)
        cfg.load_vlm_weights = False  # every weight (VLM included) comes from the policy checkpoint
        cfg.device = self.device
        policy = SmolVLAPolicy.from_pretrained(self.model_id, config=cfg, strict=True)
        policy.eval()
        self.policy, self.cfg = policy, cfg
        m = policy.model
        vwe = m.vlm_with_expert
        vlm = vwe.get_vlm_model()
        self.m, self.vwe = m, vwe
        self.vision_model, self.connector = vlm.vision_model, vlm.connector
        self.text_model, self.expert = vlm.text_model, vwe.lm_expert
        self.text_layers = list(vlm.text_model.layers)
        self.expert_layers = list(vwe.lm_expert.layers)
        if len(self.text_layers) != len(self.expert_layers):
            raise NotImplementedError("adapter assumes one action-expert layer per VLM layer")
        self.n_layers = len(self.text_layers)
        self.head_dim = vwe.vlm.config.text_config.head_dim
        n = vwe.self_attn_every_n_layers
        self.self_layers = tuple(
            i for i in range(self.n_layers) if "cross" not in vwe.attention_mode or (n > 0 and i % n == 0)
        )
        self.cross_layers = tuple(i for i in range(self.n_layers) if i not in self.self_layers)
        self.chunk, self.max_action_dim = cfg.chunk_size, cfg.max_action_dim
        self.action_dim = cfg.action_feature.shape[0]
        self.image_keys = list(cfg.image_features)

        # Exact copy of the as-loaded weights; every precision is cast from this, never from another cast.
        self._pristine = {k: v.detach().to("cpu").clone() for k, v in policy.state_dict().items()}
        self._targets = dict(policy.named_parameters()) | dict(policy.named_buffers())

        # Evaluation observations: real LIBERO frames, preprocessed by the checkpoint's own pipeline.
        pre, self._post = make_pre_post_processors(policy.config, pretrained_path=self.model_id)
        self._pre = pre
        with resources.as_file(resources.files("robotune.assets") / self.fixture) as path:
            data = np.load(path)
            data = {k: data[k] for k in data.files}
        self.obs: list[dict] = []
        gen = torch.Generator().manual_seed(20261129)
        for i in range(len(data["state"])):
            raw = {
                "observation.images.image": torch.from_numpy(data["image"][i]).permute(2, 0, 1).float() / 255.0,
                "observation.images.image2": torch.from_numpy(data["image2"][i]).permute(2, 0, 1).float() / 255.0,
                "observation.state": torch.from_numpy(data["state"][i]),
                "task": str(data["task"][i]),
            }
            batch = pre(raw)
            lang_mask = batch[OBS_LANGUAGE_ATTENTION_MASK]
            lang_len = int(lang_mask.sum())
            if not bool(lang_mask[0, :lang_len].all()):
                raise NotImplementedError("adapter assumes right-padded instructions")
            self.obs.append(
                {
                    "plan_key": i,
                    "lang_len": lang_len,
                    "images": [batch[k] for k in self.image_keys],
                    "state": policy.prepare_state(batch),
                    "lang_tokens": batch[OBS_LANGUAGE_TOKENS],
                    "lang_masks": batch[OBS_LANGUAGE_ATTENTION_MASK],
                    "noise": torch.randn(1, self.chunk, self.max_action_dim, generator=gen).to(self.device),
                    "task": str(data["task"][i]),
                    "batch": {k: v for k, v in batch.items() if k.startswith("observation.") or k == OBS_STATE},
                }
            )
        self.gt_actions = data["gt_actions"]
        self.gt_valid = data["gt_valid"]

        def count(mod) -> int:
            return sum(p.numel() for p in mod.parameters())

        tc, vc = vwe.config.text_config, vwe.config.vision_config
        self._desc = {
            "adapter": self.name,
            "model_id": self.model_id,
            "family": "prefix-VLM + flow-matching action expert",
            "params_m": round(count(policy) / 1e6, 2),
            "vision_params_m": round((count(self.vision_model) + count(self.connector)) / 1e6, 2),
            "llm_params_m": round(count(self.text_model) / 1e6, 2),
            "expert_params_m": round(count(self.expert) / 1e6, 2),
            "vision_layers": vc.num_hidden_layers,
            "vision_hidden": vc.hidden_size,
            "vision_patch": vc.patch_size,
            "vision_scale_factor": vwe.config.scale_factor,
            "llm_layers": self.n_layers,
            "llm_hidden": tc.hidden_size,
            "expert_layers": len(self.expert_layers),
            "expert_hidden": vwe.expert_hidden_size,
            "n_self_layers": len(self.self_layers),
            "n_cross_layers": len(self.cross_layers),
            "num_cameras": len(self.image_keys),
            "native_image": list(self.obs[0]["images"][0].shape[-2:]),
            "lang_tokens": int(self.obs[0]["lang_tokens"].shape[1]),
            "state_dim": cfg.max_state_dim,
            "chunk_size": self.chunk,
            "action_dim": self.action_dim,
            "default_num_steps": cfg.num_steps,
            "workload": "LIBERO (2 cameras 256x256, 8-D state, instruction padded to 48 tokens)",
        }
        if self.variant != "basic":
            self._desc["space_variant"] = self.variant
            self._desc["lang_tokens_true"] = float(np.mean([o["lang_len"] for o in self.obs]))
        self._loaded = True

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError("call load() first")

    def num_observations(self) -> int:
        self._require_loaded()
        return len(self.obs)

    def synchronize(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()

    # ------------------------------------------------------------------ setup (load-level knobs)
    def setup(self, config: Config) -> None:
        self._require_loaded()
        torch = self.torch
        config = self._space.validate(config)
        self._teardown()

        precision = config["precision"]
        base = precision.removesuffix("_tf32")
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}.get(base)
        with torch.no_grad():
            for name, src in self._pristine.items():  # state-dict entries only (skips non-persistent buffers)
                if src.is_floating_point():
                    self._targets[name].data = src.to(self.device, dtype=dtype if dtype is not None else src.dtype)
        tf32 = precision.endswith("_tf32")
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = True  # PyTorch default; convolution only

        self._attn = config["attn"]
        self._precompute = config["kv_cache"] == "precomputed"
        stages = ("vision", "prefill", "action")
        comp = {s: config[f"compile_{s}"] for s in stages} if "compile" not in config else dict.fromkeys(stages, config["compile"])
        self._cudagraphs = any(mode == "reduce-overhead" for mode in comp.values())  # any stage replayed as a CUDA graph
        self._cg_vision = comp["vision"] == "reduce-overhead"
        self._vision_batched = config.get("vision_batch", "sequential") == "batched"
        self._lang_longest = config.get("lang_pad", "max_length") == "longest"

        # dtypes the attention kernels see (needed to build additive masks once)
        t0, e_self, e_cross = self.text_layers[0], self.expert_layers[self.self_layers[0]], None
        self._dt_prefix = t0.self_attn.v_proj.weight.dtype
        self._dt_self = torch.promote_types(self._dt_prefix, e_self.self_attn.v_proj.weight.dtype)
        if self.cross_layers:
            e_cross = self.expert_layers[self.cross_layers[0]]
            self._dt_cross = e_cross.self_attn.v_proj.weight.dtype
        else:
            self._dt_cross = self._dt_self
        self._dt_vision = self.vision_model.embeddings.patch_embedding.weight.dtype

        def wrap(fn, mode: str):
            if mode == "none":
                return fn
            return torch.compile(fn) if mode == "default" else torch.compile(fn, mode=mode)

        self._vision_fn = wrap(self._vision_core, comp["vision"])
        self._prefill_fn = wrap(self._prefill_core, comp["prefill"])
        self._denoise_fn = wrap(self._denoise_core, comp["action"])
        self._crosskv_fn = wrap(self._crosskv_core, comp["action"])
        self._compiled = any(mode != "none" for mode in comp.values())
        self._config = {k.name: config[k.name] for k in self._space.load_knobs()}

    def _teardown(self) -> None:
        torch = self.torch
        self._plans.clear()
        self._pos_emb.clear()
        self._time_embs.clear()
        self._vision_fn = self._prefill_fn = self._denoise_fn = self._crosskv_fn = None
        if self._config is not None and getattr(self, "_compiled", False):
            import torch._dynamo

            torch._dynamo.reset()
        gc.collect()  # drop compiled graphs / CUDA-graph pools of the previous setup before measuring memory
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

    def weights_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.policy.parameters())

    def gt_metrics(self, actions: np.ndarray) -> dict[str, float]:
        """Open-loop error against the demonstrated actions of the dataset, in raw action units.

        A second, reference-free view of output quality: a config is as good as the reference when
        both are equally far from what the demonstrator actually did.
        """
        torch = self.torch
        raw = self._post(torch.from_numpy(actions).to(self.device))
        raw = raw.detach().float().cpu().numpy()
        err = np.abs(raw - self.gt_actions[: len(raw)])
        valid = np.arange(err.shape[1])[None, :] < self.gt_valid[: len(raw), None]
        return {"gt_mae": float(err[valid].mean()), "gt_mae_exec": float(err[:, :10][valid[:, :10]].mean())}

    # ------------------------------------------------------------------ cached, input-shape dependent tensors
    def _vision_pos_emb(self, image_size: int):
        """Position embedding of a full (unpadded) patch grid; mirrors SmolVLMVisionEmbeddings.forward."""
        if image_size not in self._pos_emb:
            torch = self.torch
            emb = self.vision_model.embeddings
            n = image_size // emb.patch_size
            boundaries = torch.arange(1 / emb.num_patches_per_side, 1.0, 1 / emb.num_patches_per_side, device=self.device)
            idx = torch.arange(n, device=self.device, dtype=torch.float32)
            frac = torch.clamp(idx[None, :] * (1.0 / torch.tensor([n], device=self.device)[:, None]), max=(1.0 - 1e-6))
            bucket = torch.bucketize(frac, boundaries, right=True)
            pos_ids = (bucket[:, :, None] * emb.num_patches_per_side + bucket[:, None, :]).reshape(1, -1)
            self._pos_emb[image_size] = emb.position_embedding(pos_ids).detach()
        return self._pos_emb[image_size]

    def _time_emb(self, num_steps: int):
        """[num_steps, 1, expert_hidden] sinusoidal embeddings of the Euler schedule t = 1, 1-1/n, ..."""
        if num_steps not in self._time_embs:
            torch = self.torch
            from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding

            dt = -1.0 / num_steps
            embs = []
            for step in range(num_steps):
                t = torch.full((1,), 1.0 + step * dt, dtype=torch.float32, device=self.device)
                embs.append(
                    create_sinusoidal_pos_embedding(
                        t, self.vwe.expert_hidden_size, self.cfg.min_period, self.cfg.max_period, device=t.device
                    )
                )
            self._time_embs[num_steps] = torch.stack(embs)
        return self._time_embs[num_steps]

    def _additive(self, mask, dtype):
        """Boolean mask [B, Lq, Lk] -> additive [B, 1, Lq, Lk]; finite so fully-masked rows stay finite."""
        torch = self.torch
        neg = -1e4 if dtype in (torch.float16, torch.bfloat16) else -1e9
        return torch.zeros(mask.shape, dtype=dtype, device=mask.device).masked_fill(~mask, neg)[:, None]

    def _plan(self, o: dict, image_size: int, lang_len: int | None = None) -> dict:
        """Masks, position ids and RoPE tables for one (instruction, resolution) layout.
        `lang_len` keeps only that many instruction tokens (the padding is dropped)."""
        key = (o["plan_key"], image_size, lang_len)
        if key in self._plans:
            return self._plans[key]
        torch = self.torch
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        scale = self._desc["vision_scale_factor"]
        n_img = (image_size // self._desc["vision_patch"] // scale) ** 2
        lang_masks = o["lang_masks"] if lang_len is None else o["lang_masks"][:, :lang_len]
        b, dev = lang_masks.shape[0], lang_masks.device
        pads, atts = [], []
        for _ in self.image_keys:
            pads.append(torch.ones(b, n_img, dtype=torch.bool, device=dev))
            atts += [0] * n_img
        pads.append(lang_masks)
        atts += [0] * lang_masks.shape[1]
        pads.append(torch.ones(b, 1, dtype=torch.bool, device=dev))  # state token
        atts += [1]
        prefix_pad = torch.cat(pads, dim=1)
        prefix_att = torch.tensor(atts, dtype=torch.bool, device=dev)[None, :].expand(b, -1)
        prefix_mask = make_att_2d_masks(prefix_pad, prefix_att)
        prefix_pos = torch.cumsum(prefix_pad, dim=1) - 1

        s, p = self.chunk, prefix_pad.shape[1]
        suffix_pad = torch.ones(b, s, dtype=torch.bool, device=dev)
        suffix_att = torch.ones(b, s, dtype=torch.float32, device=dev)
        suffix_mask = make_att_2d_masks(suffix_pad, suffix_att)
        cross_mask = prefix_pad[:, None, :].expand(b, s, p)
        full_mask = torch.cat([cross_mask, suffix_mask], dim=2)
        pos_abs = torch.sum(prefix_pad, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1
        pos_rel = pos_abs - torch.min(pos_abs, dim=1, keepdim=True).values

        plan = {
            "n_img": n_img,
            "prefix_len": p,
            "prefix_mask": prefix_mask,
            "full_mask": full_mask,
            "cross_mask": cross_mask.contiguous(),
            "rope_prefix": _rope_tables(prefix_pos, self.head_dim),
            "rope_abs": _rope_tables(pos_abs, self.head_dim),
            "rope_rel": _rope_tables(pos_rel, self.head_dim),
            # additive masks are only read by the SDPA kernel
            "prefix_add": self._additive(prefix_mask, self._dt_prefix),
            "full_add": self._additive(full_mask, self._dt_self),
            "cross_add": self._additive(cross_mask, self._dt_cross),
        }
        self._plans[key] = plan
        return plan

    # ------------------------------------------------------------------ attention kernels
    def _attend(self, mask_bool, mask_add, q, k, v):
        """q [B, Lq, H, D]; k, v [B, Lk, Hkv, D] -> [B, Lq, H*D]."""
        if self._attn == "eager":
            return self.vwe.eager_attention_forward(mask_bool, q.shape[0], self.head_dim, q, k, v)
        import torch.nn.functional as F  # noqa: N812

        groups = self.vwe.num_attention_heads // self.vwe.num_key_value_heads
        b, lk, hkv, d = k.shape
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)[:, :, None].expand(b, hkv, groups, lk, d).reshape(b, hkv * groups, lk, d)
        v = v.transpose(1, 2)[:, :, None].expand(b, hkv, groups, lk, d).reshape(b, hkv * groups, lk, d)
        dt = mask_add.dtype
        out = F.scaled_dot_product_attention(q.to(dt), k.to(dt), v.to(dt), attn_mask=mask_add, scale=self.head_dim**-0.5)
        return out.transpose(1, 2).reshape(b, -1, hkv * groups * d)

    @staticmethod
    def _finish_layer(layer, att, x):
        """Output projection, residual, MLP, residual -- same op order and in-place adds as lerobot."""
        att = att.to(layer.self_attn.o_proj.weight.dtype)
        out = layer.self_attn.o_proj(att)
        out += x
        res = out.clone()
        out = layer.mlp(layer.post_attention_layernorm(out))
        out += res
        return out

    # ------------------------------------------------------------------ stage cores (compilable, tensor-only)
    def _vision_core(self, pixel_values, pos_emb):
        vm = self.vision_model
        x = vm.embeddings.patch_embedding(pixel_values).flatten(2).transpose(1, 2) + pos_emb
        x = vm.encoder(inputs_embeds=x, attention_mask=None).last_hidden_state
        x = vm.post_layernorm(x)
        return self.connector(x)

    def _prefill_core(self, prefix_embs, mask_bool, mask_add, cos, sin):
        b, p = prefix_embs.shape[:2]
        x = prefix_embs
        keys, values = [], []
        last = self.n_layers - 1
        for i, layer in enumerate(self.text_layers):
            h = layer.input_layernorm(x)
            h = h.to(layer.self_attn.q_proj.weight.dtype)
            q = layer.self_attn.q_proj(h).view(b, p, -1, self.head_dim)
            k = layer.self_attn.k_proj(h).view(b, p, -1, self.head_dim)
            v = layer.self_attn.v_proj(h).view(b, p, -1, self.head_dim)
            q = _rope(q, cos, sin)
            k = _rope(k, cos, sin)
            keys.append(k)
            values.append(v)
            if i == last:  # only the cache of the last layer is consumed; its output is not
                break
            x = self._finish_layer(layer, self._attend(mask_bool, mask_add, q, k, v), x)
        return tuple(keys), tuple(values)

    def _crosskv_core(self, keys, values):
        """Project the prefix K/V into the action expert's cross-attention space (step independent)."""
        out_k, out_v = [], []
        for i in self.cross_layers:
            attn = self.expert_layers[i].self_attn
            k, v = keys[i], values[i]
            b, p = k.shape[:2]
            ek = attn.k_proj(k.to(attn.k_proj.weight.dtype).reshape(b, p, -1)).view(b, p, -1, self.head_dim)
            ev = attn.v_proj(v.to(attn.v_proj.weight.dtype).reshape(b, p, -1)).view(b, p, -1, self.head_dim)
            out_k.append(ek)
            out_v.append(ev)
        return tuple(out_k), tuple(out_v)

    def _denoise_core(self, x_t, time_emb, keys, values, cross_k, cross_v, full_bool, full_add, cross_bool, cross_add, cos_abs, sin_abs, cos_rel, sin_rel):
        import torch
        import torch.nn.functional as F  # noqa: N812

        m = self.m
        a = m.action_in_proj(x_t.to(m.action_in_proj.weight.dtype))
        t = time_emb.to(a.dtype)[:, None, :].expand_as(a)
        x = m.action_time_mlp_out(F.silu(m.action_time_mlp_in(torch.cat([a, t], dim=2))))
        b, s = x.shape[:2]
        ci = 0
        for i, layer in enumerate(self.expert_layers):
            attn = layer.self_attn
            h = layer.input_layernorm(x)
            h = h.to(attn.q_proj.weight.dtype)
            q = attn.q_proj(h).view(b, s, -1, self.head_dim)
            if i in self.self_layers:
                k = attn.k_proj(h).view(b, s, -1, self.head_dim)
                v = attn.v_proj(h).view(b, s, -1, self.head_dim)
                q = _rope(q, cos_abs, sin_abs)
                k = _rope(k, cos_abs, sin_abs)
                att = self._attend(full_bool, full_add, q, torch.cat([keys[i], k], dim=1), torch.cat([values[i], v], dim=1))
            else:
                if cross_k is not None:
                    ek, ev = cross_k[ci], cross_v[ci]
                else:
                    pk, pv = keys[i], values[i]
                    p = pk.shape[1]
                    ek = attn.k_proj(pk.to(attn.k_proj.weight.dtype).reshape(b, p, -1)).view(b, p, -1, self.head_dim)
                    ev = attn.v_proj(pv.to(attn.v_proj.weight.dtype).reshape(b, p, -1)).view(b, p, -1, self.head_dim)
                ci += 1
                q = _rope(q, cos_rel, sin_rel)
                att = self._attend(cross_bool, cross_add, q, ek, ev)
            x = self._finish_layer(layer, att, x)
        x = self.expert.norm(x)[:, -self.chunk :]
        w = m.action_out_proj.weight
        return m.action_out_proj(x.to(w.dtype)).to(torch.float32)

    # ------------------------------------------------------------------ inference
    def infer(self, obs_index: int, config: Config, clock: StageClock | None = None):
        """One action chunk for evaluation observation `obs_index`. Returns [chunk, action_dim] float32 (normalised)."""
        return self.infer_obs(self.obs[obs_index], config, clock)

    def make_obs(self, raw: dict, task: str, noise_seed: int) -> dict:
        """A live observation (LeRobot keys: two HWC uint8 images and the 8-D state, e.g. from the
        simulator) in the form `infer_obs` takes, preprocessed by the checkpoint's own pipeline."""
        torch = self.torch
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        # dataset names of the cameras; the checkpoint's preprocessor maps them to the policy's own keys
        item = {k: torch.from_numpy(np.ascontiguousarray(v)).permute(2, 0, 1).float() / 255.0 for k, v in raw.items() if k.startswith("observation.images.")}
        item["observation.state"] = torch.from_numpy(np.asarray(raw["observation.state"], dtype=np.float32))
        item["task"] = task
        batch = self._pre(item)
        lang_mask = batch[OBS_LANGUAGE_ATTENTION_MASK]
        lang_len = int(lang_mask.sum())
        gen = torch.Generator().manual_seed(int(noise_seed))
        return {
            "plan_key": ("live", lang_mask.shape[1], lang_len),  # the layout depends only on the instruction length
            "lang_len": lang_len,
            "images": [batch[k] for k in self.image_keys],
            "state": self.policy.prepare_state(batch),
            "lang_tokens": batch[OBS_LANGUAGE_TOKENS],
            "lang_masks": lang_mask,
            "noise": torch.randn(1, self.chunk, self.max_action_dim, generator=gen).to(self.device),
            "task": task,
        }

    def env_actions(self, actions) -> np.ndarray:
        """Normalised action chunk [chunk, action_dim] -> the units the environment takes."""
        return self._post(actions.to(self.device)).detach().float().cpu().numpy()

    def infer_obs(self, o: dict, config: Config, clock: StageClock | None = None):
        """One action chunk for a prepared observation (see `make_obs`). Returns [chunk, action_dim] float32 (normalised)."""
        torch = self.torch
        from lerobot.policies.common.vla_utils import resize_with_pad

        clock = clock or NullClock()
        if self._config is None or any(config[k] != v for k, v in self._config.items()):
            raise RuntimeError("config differs from the last setup(); call setup(config) first")
        image_size, num_steps = int(config["image_size"]), int(config["num_steps"])
        lang_len = o["lang_len"] if self._lang_longest else None
        lang_tokens = o["lang_tokens"] if lang_len is None else o["lang_tokens"][:, :lang_len]
        plan = self._plan(o, image_size, lang_len)
        pos_emb = self._vision_pos_emb(image_size)
        time_embs = self._time_emb(num_steps)
        m, vwe = self.m, self.vwe

        with torch.inference_mode():
            if self._cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            clock.start()
            # ---- vision: resize + normalise + encode each camera
            img_embs = []
            if self._vision_batched:  # all cameras in one encoder call
                px = torch.cat([resize_with_pad(img, image_size, image_size, pad_value=0) * 2.0 - 1.0 for img in o["images"]], dim=0)
                emb = self._vision_fn(px.to(self._dt_vision), pos_emb)
                emb = emb.clone() if self._cg_vision else emb
                img_embs = [emb[i : i + 1] for i in range(emb.shape[0])]
            else:
                for img in o["images"]:
                    px = resize_with_pad(img, image_size, image_size, pad_value=0) * 2.0 - 1.0
                    emb = self._vision_fn(px.to(self._dt_vision), pos_emb)
                    img_embs.append(emb.clone() if self._cg_vision else emb)  # a CUDA graph reuses its output buffer
            clock.mark("vision")

            # ---- prefill: assemble the prefix and run the VLM once, keeping per-layer K/V
            embs = [e * torch.tensor(e.shape[-1] ** 0.5, dtype=e.dtype, device=e.device) for e in img_embs]
            lang = vwe.embed_language_tokens(lang_tokens)
            embs.append(lang * math.sqrt(lang.shape[-1]))
            embs.append(m.state_proj(o["state"].to(m.state_proj.weight.dtype))[:, None, :])
            prefix_embs = torch.cat(embs, dim=1)
            keys, values = self._prefill_fn(prefix_embs, plan["prefix_mask"], plan["prefix_add"], *plan["rope_prefix"])
            clock.mark("prefill")

            # ---- action expert: Euler integration of the flow from noise (t=1) to actions (t=0)
            cross_k = cross_v = None
            if self._precompute and self.cross_layers:
                cross_k, cross_v = self._crosskv_fn(keys, values)
            x_t = o["noise"].clone()  # inference-mode tensor like every later x_t (one compiled variant, not two)
            dt = -1.0 / num_steps
            for step in range(num_steps):
                v_t = self._denoise_fn(
                    x_t, time_embs[step], keys, values, cross_k, cross_v,
                    plan["full_mask"], plan["full_add"], plan["cross_mask"], plan["cross_add"],
                    *plan["rope_abs"], *plan["rope_rel"],
                )  # fmt: skip
                x_t = x_t + dt * v_t
            actions = x_t[0, :, : self.action_dim].float().clone()
            clock.mark("action")
        return actions

    def library_infer(self, obs_index: int):
        """Reference path: LeRobot's own `sample_actions` (only valid for the as-loaded precision)."""
        torch = self.torch
        o = self.obs[obs_index]
        with torch.inference_mode():
            images, img_masks = self.policy.prepare_images(dict(zip(self.image_keys, o["images"])))
            out = self.m.sample_actions(images, img_masks, o["lang_tokens"], o["lang_masks"], o["state"], noise=o["noise"].clone())
        return out[0, :, : self.action_dim].float()


#: Descriptor used for feature computation when the model is not loaded (replay / planning without a GPU).
STATIC_DESC = {
    "vision_patch": 16,
    "vision_scale_factor": 4,
    "num_cameras": 2,
    "lang_tokens": 48,
    "chunk_size": 50,
    "n_self_layers": 8,
    "n_cross_layers": 8,
}


#: Which features can physically influence which prediction target. A stage model only sees the
#: settings that touch that stage (e.g. the vision encoder is unaffected by the number of denoising
#: steps or the action expert's KV-cache handling), so measurements are shared across all configs
#: that are identical *from that stage's point of view*.
_PRECISION_ONEHOT = tuple(f"precision={p}" for p in PRECISIONS)
_COMPILE_ONEHOT = ("compile=none", "compile=default", "compile=reduce-overhead")
SMOLVLA_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    # the vision tower's dtype is all that precision changes for it ("mixed" keeps it FP32)
    "stage:vision": ("vision_bits", "half_fp16", "tf32", "compiled", "cudagraph", "image_size", "vision_patches"),
    "stage:prefill": ("llm_bits", "mixed", "half_fp16", "tf32", "attn_sdpa", "compiled", "cudagraph", "prefix_len", *_PRECISION_ONEHOT, *_COMPILE_ONEHOT),
    # "mixed" matters here: LeRobot's as-loaded model keeps the expert's cross-attention projections in FP32
    "stage:action": ("expert_bits", "mixed", "half_fp16", "tf32", "attn_sdpa", "kv_precomputed", "compiled", "cudagraph", "prefix_len", "num_steps", *_PRECISION_ONEHOT, *_COMPILE_ONEHOT),
    "memory": ("vision_bits", "llm_bits", "expert_bits", "mixed", "half_fp16", "attn_sdpa", "kv_precomputed", "compiled", "cudagraph", "image_size"),
    "quality": ("vision_bits", "llm_bits", "expert_bits", "mixed", "half_fp16", "tf32", "attn_sdpa", "compiled", "cudagraph", "image_size", "num_steps"),
}


def smolvla_features(config: Config, desc: dict) -> dict[str, float]:
    precision = config["precision"]
    base = precision.removesuffix("_tf32")
    if base == "mixed":
        vision_bits, llm_bits, expert_bits = 32, 16, 16
    else:
        vision_bits = llm_bits = expert_bits = _BITS[base]
    image_size = int(config["image_size"])
    n_img = (image_size // desc["vision_patch"] // desc["vision_scale_factor"]) ** 2
    vision_tokens = desc["num_cameras"] * n_img
    patches = desc["num_cameras"] * (image_size // desc["vision_patch"]) ** 2
    prefix_len = vision_tokens + desc["lang_tokens"] + 1
    return {
        "vision_bits": float(vision_bits),
        "llm_bits": float(llm_bits),
        "expert_bits": float(expert_bits),
        "mixed": float(base == "mixed"),
        "half_fp16": float(base == "fp16"),
        "tf32": float(precision.endswith("_tf32")),
        "attn_sdpa": float(config["attn"] == "sdpa"),
        "kv_precomputed": float(config["kv_cache"] == "precomputed"),
        "compiled": float(config["compile"] != "none"),
        "cudagraph": float(config["compile"] == "reduce-overhead"),
        "image_size": float(image_size),
        "vision_patches": float(patches),
        "prefix_len": float(prefix_len),
        "suffix_len": float(desc["chunk_size"]),
        "num_steps": float(config["num_steps"]),
    }


_STAGE_COMPILE = tuple(f"{flag}_{s}" for s in ("vision", "prefill", "action") for flag in ("compiled", "cudagraph"))
SMOLVLA_STAGED_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "stage:vision": ("vision_bits", "half_fp16", "tf32", "compiled_vision", "cudagraph_vision", "image_size", "vision_patches", "vision_batched"),
    "stage:prefill": ("llm_bits", "mixed", "half_fp16", "tf32", "attn_sdpa", "compiled_prefill", "cudagraph_prefill", "prefix_len", "lang_longest", *_PRECISION_ONEHOT),
    "stage:action": ("expert_bits", "mixed", "half_fp16", "tf32", "attn_sdpa", "kv_precomputed", "compiled_action", "cudagraph_action", "prefix_len", "lang_longest", "num_steps", *_PRECISION_ONEHOT),
    "memory": ("vision_bits", "llm_bits", "expert_bits", "mixed", "half_fp16", "attn_sdpa", "kv_precomputed", *_STAGE_COMPILE, "image_size", "vision_batched", "prefix_len", "lang_longest"),
    "quality": ("vision_bits", "llm_bits", "expert_bits", "mixed", "half_fp16", "tf32", "attn_sdpa", *_STAGE_COMPILE, "image_size", "num_steps", "vision_batched", "lang_longest"),
}


def smolvla_staged_features(config: Config, desc: dict) -> dict[str, float]:
    """Features of the staged space: what each stage is given (precision, its own compile mode, token counts)."""
    f = smolvla_features({**config, "compile": "none"}, desc)
    del f["compiled"], f["cudagraph"]
    longest = config["lang_pad"] == "longest"
    if longest:  # the prefix loses the padding tokens (mean instruction length of the evaluation set)
        f["prefix_len"] += desc.get("lang_tokens_true", desc["lang_tokens"]) - desc["lang_tokens"]
    f["lang_longest"] = float(longest)
    f["vision_batched"] = float(config["vision_batch"] == "batched")
    for s in ("vision", "prefill", "action"):
        f[f"compiled_{s}"] = float(config[f"compile_{s}"] != "none")
        f[f"cudagraph_{s}"] = float(config[f"compile_{s}"] == "reduce-overhead")
    return f


#: Closed-loop variant. Latency is the robot's reaction time (the chunk part it executes before
#: looking again, as a "hold" stage, plus the inference), and quality is the task failure rate in
#: the simulator, which can depend on every setting.
_LOOP_ALL = ("vision_bits", "llm_bits", "expert_bits", "mixed", "half_fp16", "tf32", "attn_sdpa", "kv_precomputed", "compiled", "cudagraph", "image_size", "num_steps", "n_action_steps")
SMOLVLA_LOOP_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    **{k: v for k, v in SMOLVLA_FEATURE_SETS.items() if k != "quality"},
    "stage:hold": ("n_action_steps",),
    "quality": _LOOP_ALL,
}


def smolvla_loop_features(config: Config, desc: dict) -> dict[str, float]:
    f = smolvla_features(config, desc)
    f["n_action_steps"] = float(config["n_action_steps"])
    return f


SmolVLAAdapter.features.sets = SMOLVLA_FEATURE_SETS  # type: ignore[attr-defined]
