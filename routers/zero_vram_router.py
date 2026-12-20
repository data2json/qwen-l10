#!/usr/bin/env python3
"""zero_vram_router.py — Zero-VRAM 4-Trit (81-Row) Hyperparameter & Adapter Router SDK.

Default Pre-Prefill Entrypoint (`create_pre_prefill_router()` / `route_prompt(prompt)`):
  - **`4b_w8fp32` (Default):** Direct `safe_open` INT8 `Qwen/Qwen3.5-4B` `layers[0..10]` CPU slice
    with exact `[17, 9216]` cleaved `L10.down_proj` (`qwen4b_l10_int8_cpu.safetensors`, `w8a32` /
    `W8FP32`, 0 bytes GPU VRAM) — **`99.50%` exact trit**, **`98.00%` exact 81-cell**, **`r = 0.9999`**
    at `517 ms` p50 on 4-core Haswell CPU.
  - Optional alternative tiers via `backend`:
      * `"4b_w8a8"` (`154 ms` p50, `92.08%` exact trit)
      * `"08b_w8fp32"` (`88 ms` p50, `90.50%` exact trit)
      * `"c99"` (`ZeroVRAMRouter81`, `4.13 us` p50, `74.50%` exact trit; also provides `route_exact_21_batch`)
"""

from __future__ import annotations

import ctypes
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = BASE_DIR / "trit_router_weights.bin"
DEFAULT_SO = BASE_DIR / "libtrit_router_81.so"
DEFAULT_TABLE_JSON = BASE_DIR / "exp1_zero_vram_81_table.json"
DEFAULT_CARDS_JSON = BASE_DIR / "exp1_zero_vram_81_cards.json"

LORA_NAMES = (
    "code_systems_lora",
    "math_analytical_lora",
    "procedural_howto_lora",
    "creative_narrative_lora",
    "professional_drafting_lora",
    "general_interpersonal_lora",
)

SOLVER_NAMES = (
    "DIRECT_INSTRUCT",
    "TELEGRAPHIC_COT",
    "CODE_SANDBOX_VERIFY",
    "STRUCTURED_OUTLINE",
)

EVAL_RUBRIC_NAMES = (
    "code_systems_rubric",
    "math_analytical_rubric",
    "procedural_howto_rubric",
    "creative_narrative_rubric",
    "document_drafting_rubric",
    "interpersonal_advice_rubric",
)

TRIT_CHARS = ("L", "M", "H")


class _CRoutingPrior81(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("budget_log_base", ctypes.c_float),
        ("budget_log_slope", ctypes.c_float),
        ("cot_verbosity_scale", ctypes.c_float),
        ("target_decomp_breadth", ctypes.c_float),
        ("token_budget_p90", ctypes.c_uint16),
        ("cell_id", ctypes.c_uint8),
        ("few_shot_card_id", ctypes.c_uint8),
        ("lora_route_id", ctypes.c_uint8),
        ("solver_route_id", ctypes.c_uint8),
        ("packed_trits", ctypes.c_uint8),
        ("eval_rubric_id", ctypes.c_uint8),
    ]


@dataclass(slots=True)
class RouteDecision:
    cell_id: int
    trits: tuple[int, int, int, int]
    trit_key: str
    z4: tuple[float, float, float, float]
    temperature: float
    top_p: float
    token_budget: int
    token_budget_static_p90: int
    cot_verbosity_scale: float
    target_decomp_breadth: float
    lora_route_id: int
    lora_route_name: str
    solver_route_id: int
    solver_route_name: str
    eval_rubric_id: int
    eval_rubric_name: str
    few_shot_card_id: int


class ZeroVRAMRouter81:
    """Zero-VRAM 81-cell router backed by `libtrit_router_81.so` (with NumPy exact-21 support)."""

    def __init__(
        self,
        weights_path: Path = DEFAULT_WEIGHTS,
        so_path: Path = DEFAULT_SO,
        load_cards: bool = False,
    ):
        self.weights_path = Path(weights_path)
        self._lib = ctypes.CDLL(str(so_path))

        self._lib.tr81_create.argtypes = [ctypes.c_char_p]
        self._lib.tr81_create.restype = ctypes.c_void_p
        self._lib.tr81_free.argtypes = [ctypes.c_void_p]
        self._lib.tr81_free.restype = None

        self._lib.tr81_route_exact_21.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(_CRoutingPrior81),
        ]
        self._lib.tr81_route_exact_21.restype = ctypes.c_int

        self._lib.tr81_route_pre_prefill.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(_CRoutingPrior81),
            ctypes.POINTER(ctypes.c_uint16),
        ]
        self._lib.tr81_route_pre_prefill.restype = ctypes.c_int

        ctx_addr = self._lib.tr81_create(str(self.weights_path).encode("utf-8"))
        if not ctx_addr:
            raise RuntimeError(f"tr81_create failed for {self.weights_path}")
        self._ctx_ptr = ctypes.c_void_p(ctx_addr)

        self.table_meta = json.loads(DEFAULT_TABLE_JSON.read_text(encoding="utf-8"))
        self.A_4x21 = np.array(self.table_meta["exact_4x21"]["A_4x21"], dtype=np.float32)
        self.b_4 = np.array(self.table_meta["exact_4x21"]["b_4"], dtype=np.float32)
        self.p25 = np.array(self.table_meta["exact_4x21"]["p25"], dtype=np.float32)
        self.p75 = np.array(self.table_meta["exact_4x21"]["p75"], dtype=np.float32)
        self.l10_channels = self.table_meta["exact_4x21"]["l10_channels"]
        self.rows = self.table_meta["rows"]
        self.cards = json.loads(DEFAULT_CARDS_JSON.read_text(encoding="utf-8")) if load_cards else None

    def __del__(self) -> None:
        if getattr(self, "_ctx_ptr", None) and getattr(self, "_lib", None):
            self._lib.tr81_free(self._ctx_ptr)
            self._ctx_ptr = None

    def route_prompt(self, prompt: str, soft_boundary_eps: float = 0.0) -> RouteDecision:
        """Pre-prefill zero-VRAM routing directly from raw prompt text (~500 ns in C)."""
        b = prompt.encode("utf-8", errors="ignore")
        z_arr = (ctypes.c_float * 4)()
        pr = _CRoutingPrior81()
        dyn_bud = ctypes.c_uint16()
        cid = self._lib.tr81_route_pre_prefill(self._ctx_ptr, b, len(b), z_arr, ctypes.byref(pr), ctypes.byref(dyn_bud))
        pt = pr.packed_trits
        trits = (pt & 3, (pt >> 2) & 3, (pt >> 4) & 3, (pt >> 6) & 3)
        temp = round(float(pr.temperature), 3)
        if soft_boundary_eps > 0.0:
            temp = self._blend_temperature(z_arr, trits, temp, soft_boundary_eps)
        return RouteDecision(
            cell_id=cid,
            trits=trits,
            trit_key=",".join(TRIT_CHARS[t] for t in trits),
            z4=(float(z_arr[0]), float(z_arr[1]), float(z_arr[2]), float(z_arr[3])),
            temperature=temp,
            top_p=round(float(pr.top_p), 3),
            token_budget=int(dyn_bud.value),
            token_budget_static_p90=int(pr.token_budget_p90),
            cot_verbosity_scale=round(float(pr.cot_verbosity_scale), 2),
            target_decomp_breadth=round(float(pr.target_decomp_breadth), 4),
            lora_route_id=int(pr.lora_route_id),
            lora_route_name=LORA_NAMES[pr.lora_route_id],
            solver_route_id=int(pr.solver_route_id),
            solver_route_name=SOLVER_NAMES[pr.solver_route_id],
            eval_rubric_id=int(pr.eval_rubric_id),
            eval_rubric_name=EVAL_RUBRIC_NAMES[pr.eval_rubric_id],
            few_shot_card_id=int(pr.few_shot_card_id),
        )

    def route_exact_21_batch(self, X_21: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized exact `4 x 21` mid-prefill router returning `(cell_ids [N], Z_4d [N, 4])`."""
        X_f32 = np.asarray(X_21, dtype=np.float32)
        Z = X_f32 @ self.A_4x21.T + self.b_4
        t0 = (Z[:, 0] > self.p25[0]).astype(np.int32) + (Z[:, 0] >= self.p75[0]).astype(np.int32)
        t1 = (Z[:, 1] > self.p25[1]).astype(np.int32) + (Z[:, 1] >= self.p75[1]).astype(np.int32)
        t2 = (Z[:, 2] > self.p25[2]).astype(np.int32) + (Z[:, 2] >= self.p75[2]).astype(np.int32)
        t3 = (Z[:, 3] > self.p25[3]).astype(np.int32) + (Z[:, 3] >= self.p75[3]).astype(np.int32)
        cids = 27 * t0 + 9 * t1 + 3 * t2 + t3
        return cids, Z

    def _blend_temperature(self, z_arr, trits: tuple[int, int, int, int], base_temp: float, eps: float) -> float:
        """Optional smooth linear interpolation across quartile boundaries within `|z_j - thresh| < eps`."""
        acc_w = 1.0
        acc_t = base_temp
        for ax in range(4):
            zj = float(z_arr[ax])
            for thresh, low_t, high_t in ((float(self.p25[ax]), 0, 1), (float(self.p75[ax]), 1, 2)):
                dist = abs(zj - thresh)
                if dist < eps and trits[ax] in (low_t, high_t):
                    alt = list(trits)
                    alt[ax] = high_t if trits[ax] == low_t else low_t
                    alt_cid = 27 * alt[0] + 9 * alt[1] + 3 * alt[2] + alt[3]
                    w = 0.5 * (1.0 - dist / eps)
                    acc_t += w * float(self.rows[alt_cid]["temperature"])
                    acc_w += w
        return round(acc_t / acc_w, 3)

    def get_few_shot_card(self, card_id: int) -> dict:
        if self.cards is None:
            self.cards = json.loads(DEFAULT_CARDS_JSON.read_text(encoding="utf-8"))
        return self.cards[card_id]

    def get_eval_noul_schema(self, decision: RouteDecision) -> dict:
        from cell_routed_rubric import build_routed_decision_noul
        return build_routed_decision_noul(decision.eval_rubric_id, decision.trits)


DEFAULT_PRE_PREFILL_BACKEND = "4b_c99_w8a32"
_DEFAULT_ROUTER_SINGLETON = None


def create_pre_prefill_router(
    backend: str = DEFAULT_PRE_PREFILL_BACKEND,
    num_threads: int = 4,
    load_cards: bool = False,
):
    """
    Instantiate a zero-VRAM CPU pre-prefill 81-cell router.
    Defaults to `4b_c99_w8a32` (`Qwen4BC99W8A32Router81`: pure C99 + AVX2/FMA/OpenMP `mmap` W8A32
    engine, 0.6 ms C init, zero PyTorch dependency, ~215 ms p50 single / ~275 ms ragged batch,
    99.50% exact trit, 98.00% exact 81-cell, r = 0.9999, 0 bytes GPU VRAM).
    """
    if backend in ("4b_c99_w8a32", "4b_w8fp32"):
        from qwen4b_c99_w8a32_router import Qwen4BC99W8A32Router81
        return Qwen4BC99W8A32Router81(load_cards=load_cards, num_threads=num_threads)
    if backend == "4b_torch_w8fp32":
        from qwen4b_l10_int8_cpu_router import Qwen4BL10SlicedCPURouter81
        return Qwen4BL10SlicedCPURouter81(load_cards=load_cards, num_threads=min(4, num_threads), quant_mode="w8a32")
    if backend == "4b_w8a8":
        from qwen4b_l10_int8_cpu_router import Qwen4BL10SlicedCPURouter81
        return Qwen4BL10SlicedCPURouter81(load_cards=load_cards, num_threads=min(4, num_threads), quant_mode="w8a8_per_channel")
    if backend == "08b_w8fp32":
        from qwen08b_cpu_router import Qwen08BSlicedCPURouter81
        return Qwen08BSlicedCPURouter81(load_cards=load_cards, num_threads=min(4, num_threads), quant_mode="w8a32")
    if backend == "c99":
        return ZeroVRAMRouter81(load_cards=load_cards)
    raise ValueError(
        f"Unknown backend {backend!r}; choose from ('4b_c99_w8a32', '4b_w8fp32', '4b_torch_w8fp32', '4b_w8a8', '08b_w8fp32', 'c99')."
    )


def route_prompt(prompt: str) -> RouteDecision:
    """Module-level zero-VRAM pre-prefill convenience entrypoint using the default `4b_w8fp32` router."""
    global _DEFAULT_ROUTER_SINGLETON
    if _DEFAULT_ROUTER_SINGLETON is None:
        _DEFAULT_ROUTER_SINGLETON = create_pre_prefill_router(DEFAULT_PRE_PREFILL_BACKEND)
    return _DEFAULT_ROUTER_SINGLETON.route_prompt(prompt)


if __name__ == "__main__":
    import argparse
    import dataclasses
    import time

    ap = argparse.ArgumentParser(description="Zero-VRAM 81-Cell Pre-Prefill CPU Router")
    ap.add_argument("prompt", nargs="?", default="Implement a lock-free MPMC ring buffer in C++20 with acquire-release atomics and prove linearizability.")
    ap.add_argument(
        "--backend",
        choices=["4b_c99_w8a32", "4b_w8fp32", "4b_torch_w8fp32", "4b_w8a8", "08b_w8fp32", "c99"],
        default=DEFAULT_PRE_PREFILL_BACKEND,
    )
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    t_init = time.perf_counter()
    router = create_pre_prefill_router(backend=args.backend, num_threads=args.threads)
    init_s = time.perf_counter() - t_init

    t_route = time.perf_counter()
    dec = router.route_prompt(args.prompt)
    route_ms = (time.perf_counter() - t_route) * 1000.0

    print(json.dumps({
        "backend": args.backend,
        "init_seconds": round(init_s, 2),
        "route_ms": round(route_ms, 2),
        "decision": dataclasses.asdict(dec),
    }, indent=2))


