"""A tiny random-weight VLA-shaped model that runs on CPU in milliseconds.

It exists so the whole pipeline (worker -> profiler -> store -> predictor -> tuner) can be exercised
in tests and on machines without a GPU or downloaded weights. Numbers measured with it say nothing
about real models and are never used as evidence.
"""

from __future__ import annotations

from typing import Any

from ..space import Config, ConfigSpace, Knob
from .base import NullClock, StageClock, VLAAdapter


def toy_space() -> ConfigSpace:
    return ConfigSpace(
        [
            Knob("precision", ("fp64", "fp32"), default="fp64", reference="fp64", label="연산 정밀도"),
            Knob("threads", (1, 2), default=1, reference=1, label="CPU 스레드"),
            Knob("image_size", (64, 32), default=64, reference=64, label="입력 해상도"),
            Knob("num_steps", (8, 4, 2), default=8, reference=8, level="run", label="Denoise step 수"),
        ]
    )


class ToyVLAAdapter(VLAAdapter):
    name = "toy"
    stages = ("vision", "prefill", "action")

    def __init__(self, width: int = 64, device: str = "cpu"):
        self.width, self.device = width, device
        self._space = toy_space()
        self._loaded = False
        self._config: Config | None = None

    def space(self) -> ConfigSpace:
        return self._space

    def load(self) -> None:
        import torch
        from torch import nn

        self.torch = torch
        g = torch.Generator().manual_seed(0)
        w = self.width

        def lin(i: int, o: int) -> nn.Linear:
            layer = nn.Linear(i, o)
            with torch.no_grad():
                layer.weight.copy_(torch.randn(o, i, generator=g) / i**0.5)
                layer.bias.zero_()
            return layer

        self.patch = lin(3 * 8 * 8, w)
        self.vis = nn.ModuleList([lin(w, w) for _ in range(4)])
        self.pre = nn.ModuleList([lin(w, w) for _ in range(4)])
        self.act_in, self.act = lin(8 + 1, w), nn.ModuleList([lin(2 * w, w) for _ in range(3)])
        self.act_out = lin(w, 8)
        self.modules_ = nn.ModuleList([self.patch, self.vis, self.pre, self.act_in, self.act, self.act_out]).eval()
        self._pristine = {k: v.clone().double() for k, v in self.modules_.state_dict().items()}
        self.obs = [
            {"image": torch.rand(1, 3, 64, 64, generator=g, dtype=torch.float64), "noise": torch.randn(1, 10, 8, generator=g, dtype=torch.float64)}
            for _ in range(4)
        ]
        self._loaded = True

    def describe(self) -> dict[str, Any]:
        return {"adapter": self.name, "model_id": f"toy-w{self.width}", "family": "toy", "chunk_size": 10, "action_dim": 8, "num_cameras": 1}

    def features(self, config: Config) -> dict[str, float]:
        return {
            "bits": 64.0 if config["precision"] == "fp64" else 32.0,
            "threads": float(config["threads"]),
            "image_size": float(config["image_size"]),
            "patches": float((int(config["image_size"]) // 8) ** 2),
            "num_steps": float(config["num_steps"]),
        }

    def setup(self, config: Config) -> None:
        torch = self.torch
        config = self._space.validate(config)
        dtype = torch.float64 if config["precision"] == "fp64" else torch.float32
        self.modules_.load_state_dict({k: v.to(dtype) for k, v in self._pristine.items()})
        self.modules_.to(dtype)
        torch.set_num_threads(int(config["threads"]))
        self._dtype = dtype
        self._config = {k.name: config[k.name] for k in self._space.load_knobs()}

    def num_observations(self) -> int:
        return len(self.obs)

    def weights_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.modules_.parameters())

    def infer(self, obs_index: int, config: Config, clock: StageClock | None = None):
        torch = self.torch
        clock = clock or NullClock()
        if self._config is None or any(config[k] != v for k, v in self._config.items()):
            raise RuntimeError("config differs from the last setup(); call setup(config) first")
        o = self.obs[obs_index]
        size, steps = int(config["image_size"]), int(config["num_steps"])
        with torch.inference_mode():
            clock.start()
            img = o["image"]
            if size != img.shape[-1]:
                img = torch.nn.functional.interpolate(img, size=(size, size), mode="bilinear", align_corners=False)
            x = img.to(self._dtype).unfold(2, 8, 8).unfold(3, 8, 8).permute(0, 2, 3, 1, 4, 5).reshape(1, -1, 3 * 64)
            x = self.patch(x)
            for layer in self.vis:
                x = x + torch.tanh(layer(x))
            clock.mark("vision")
            for layer in self.pre:
                x = x + torch.tanh(layer(x))
            ctx = x.mean(dim=1, keepdim=True)
            clock.mark("prefill")
            a = o["noise"].to(self._dtype)
            dt = -1.0 / steps
            for s in range(steps):
                t = torch.full((1, a.shape[1], 1), 1.0 + s * dt, dtype=self._dtype)
                h = self.act_in(torch.cat([a, t], dim=-1))
                for layer in self.act:
                    h = h + torch.tanh(layer(torch.cat([h, ctx.expand_as(h)], dim=-1)))
                a = a + dt * self.act_out(h)
            out = a[0].float().clone()
            clock.mark("action")
        return out
