"""
Purpose: Cheap CPU tests for the WIDER geometry diagnostic. Not a WIDER reproduction.
Inputs: configs/concat_k4_3k.yaml.
Outputs: Pass/fail on stdout.
"""

from __future__ import annotations

import copy
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PY = sys.executable
PROBE = ROOT / "probes" / "k4_3k_wider.py"


def _official_l_spec(H, eps=1e-7):
    import torch
    import torch.nn.functional as F

    normalized_Z = F.normalize(H.float(), p=2, dim=-1, eps=eps)
    col_sum = normalized_Z.sum(dim=0, keepdim=True).t()
    q = col_sum / (torch.sqrt((col_sum ** 2).sum()) + eps)
    q = q.detach()
    regterm = normalized_Z @ q
    return float((regterm ** 2).mean().item())


def _independent_r_eff(H):
    import torch
    import torch.nn.functional as F

    Z = F.normalize(H.float(), p=2, dim=-1, eps=1e-7)
    sigma = torch.linalg.svdvals(Z)
    total = float(sigma.sum().item())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for value in sigma.tolist():
        p = value / total
        if p > 0:
            entropy -= p * math.log(p)
    return math.exp(entropy)


def test_rank1_collapse(torch):
    from probes.k4_3k_wider import trajectory_metrics

    vec = torch.tensor([0.2, -0.4, 0.1, 0.7, 0.0, 0.3, -0.5, 0.8])
    H = torch.stack([vec, 2.0 * vec, 0.5 * vec, 3.0 * vec], dim=0)
    m = trajectory_metrics(H)
    assert abs(m["r_eff"] - 1.0) < 1e-5, m["r_eff"]
    assert abs(m["D_dom"] - 1.0) < 1e-5, m["D_dom"]
    assert abs(m["R"] - 1.0) < 1e-5, m["R"]
    assert abs(m["L_spec"] - 1.0) < 1e-5, m["L_spec"]
    assert abs(m["cos_consec"] - 1.0) < 1e-5, m["cos_consec"]
    print("ok rank-1 collapse", m["r_eff"], m["D_dom"], m["L_spec"])


def test_diverse_orthonormal(torch):
    from probes.k4_3k_wider import trajectory_metrics

    H = torch.eye(4, 8)
    m = trajectory_metrics(H)
    assert abs(m["r_eff"] - 4.0) < 1e-5, m["r_eff"]
    assert abs(m["D_dom"] - 0.25) < 1e-5, m["D_dom"]
    assert abs(m["L_spec"] - 0.25) < 1e-5, m["L_spec"]
    assert abs(m["R"] - 0.5) < 1e-5, m["R"]
    print("ok diverse orthonormal", m["r_eff"], m["D_dom"], m["L_spec"], m["R"])


def test_two_rank_mix(torch):
    from probes.k4_3k_wider import trajectory_metrics

    u = torch.zeros(8)
    v = torch.zeros(8)
    u[0] = 1.0
    v[1] = 1.0
    H = torch.stack([u, u, v, v], dim=0)
    m = trajectory_metrics(H)
    assert abs(m["r_eff"] - 2.0) < 1e-4, m["r_eff"]
    assert abs(m["D_dom"] - 0.5) < 1e-4, m["D_dom"]
    print("ok two-rank mix", m["r_eff"], m["D_dom"])


def test_formula_lock(torch):
    from probes.k4_3k_wider import trajectory_metrics

    torch.manual_seed(0)
    H = torch.randn(5, 11)
    got = trajectory_metrics(H)["r_eff"]
    expect = _independent_r_eff(H)
    assert abs(got - expect) < 1e-6, (got, expect)
    print("ok formula lock", got)


def test_collapse_vs_diverse(torch):
    from probes.k4_3k_wider import trajectory_metrics

    collapse = torch.ones(4, 8)
    diverse = torch.eye(4, 8)
    c = trajectory_metrics(collapse)
    d = trajectory_metrics(diverse)
    assert c["r_eff"] < d["r_eff"]
    assert c["D_dom"] > d["D_dom"]
    assert c["L_spec"] > d["L_spec"]
    print("ok collapse vs diverse order")


def test_signed_cancellation(torch):
    from probes.k4_3k_wider import trajectory_metrics

    u = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    H = torch.stack([u, -u, u, -u], dim=0)
    m = trajectory_metrics(H)
    assert abs(m["r_eff"] - 1.0) < 1e-5, m["r_eff"]
    assert abs(m["D_dom"] - 1.0) < 1e-5, m["D_dom"]
    assert abs(m["R"] - 0.0) < 1e-5, m["R"]
    assert abs(m["L_spec"] - 0.0) < 1e-5, m["L_spec"]
    assert m["a3_cancel_flag"] is True
    print("ok signed cancellation: L_spec hides rank-1", m["L_spec"], m["D_dom"], m["R"])


def test_t1_excluded_from_means():
    from probes.k4_3k_wider import aggregate_matrix, prefix_table

    rows = [
        {
            "T": 1,
            "fused": {
                "r_eff": 1.0,
                "D_dom": 1.0,
                "tail": 0.0,
                "R": 1.0,
                "rho_1": 1.0,
                "L_spec": 1.0,
                "cos_consec": None,
                "cos_pair": None,
                "a3_cancel_flag": False,
                "prefix": {},
            },
        },
        {
            "T": 3,
            "fused": {
                "r_eff": 2.0,
                "D_dom": 0.5,
                "tail": 0.5,
                "R": 0.4,
                "rho_1": 0.5,
                "L_spec": 0.4,
                "cos_consec": 0.1,
                "cos_pair": 0.2,
                "a3_cancel_flag": False,
                "prefix": {"2": {"r_eff": 1.5, "D_dom": 0.6}, "3": {"r_eff": 2.0, "D_dom": 0.5}},
            },
        },
        {
            "T": 2,
            "fused": {
                "r_eff": 1.8,
                "D_dom": 0.7,
                "tail": 0.3,
                "R": 0.3,
                "rho_1": 0.7,
                "L_spec": 0.5,
                "cos_consec": 0.0,
                "cos_pair": 0.0,
                "a3_cancel_flag": False,
                "prefix": {"2": {"r_eff": 1.8, "D_dom": 0.7}},
            },
        },
    ]
    mixed = aggregate_matrix(rows, "fused")
    only = aggregate_matrix([row for row in rows if row["T"] >= 2], "fused")
    assert mixed["n_T_ge_2"] == 2
    assert mixed["r_eff"]["mean"] == only["r_eff"]["mean"]
    assert mixed["D_dom"]["mean"] == only["D_dom"]["mean"]
    table = prefix_table(rows, "fused", (2, 3))
    assert table["2"]["n"] == 2
    assert table["3"]["n"] == 1
    print("ok T=1 excluded from means and prefix")


def test_halt_truncation(torch):
    from probes.k4_3k_wider import flatten_fused, geometry_from_chain, trajectory_metrics

    torch.manual_seed(1)
    live = torch.randn(3, 4, 4)
    padded = torch.randn(16, 4, 4)
    padded[:3] = live
    geom, _, fused = geometry_from_chain(padded, halt_step=3, halves=False)
    assert geom["T"] == 3
    assert tuple(fused.shape) == (3, 16)
    live_Z = flatten_fused(live)
    pad_Z = flatten_fused(padded)
    assert tuple(pad_Z.shape) != tuple(live_Z.shape)
    live_m = trajectory_metrics(live_Z)
    pad_m = trajectory_metrics(pad_Z)
    assert abs(geom["fused"]["r_eff"] - live_m["r_eff"]) < 1e-6
    assert abs(pad_m["r_eff"] - live_m["r_eff"]) > 1e-4
    print("ok halt truncation uses length 3, pad changes Z")


def test_k_slot_flatten(torch):
    from probes.k4_3k_wider import flatten_fused, flatten_half, trajectory_metrics

    # Slots inside a step differ, but flattened steps copy each other.
    step = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    chain = torch.stack([step, step, step], dim=0)
    fused = flatten_fused(chain)
    assert tuple(fused.shape) == (3, 16)
    fused_m = trajectory_metrics(fused)
    slot_rows = chain.reshape(12, 4)
    slot_m = trajectory_metrics(slot_rows)
    assert abs(fused_m["r_eff"] - 1.0) < 1e-5, fused_m["r_eff"]
    assert slot_m["r_eff"] > fused_m["r_eff"] + 1.0, (slot_m["r_eff"], fused_m["r_eff"])

    torch.manual_seed(2)
    concat_chain = torch.randn(3, 4, 384)
    ell = flatten_half(concat_chain, "ell")
    last = flatten_half(concat_chain, "L")
    assert tuple(ell.shape) == (3, 768)
    assert tuple(last.shape) == (3, 768)
    for t in range(3):
        ell_manual = torch.cat([concat_chain[t, k, :192] for k in range(4)], dim=0)
        last_manual = torch.cat([concat_chain[t, k, 192:] for k in range(4)], dim=0)
        assert torch.allclose(ell[t], ell_manual)
        assert torch.allclose(last[t], last_manual)
    print("ok K-slot flatten, slot-row reshape is a different matrix")


def test_z0_exclusion(torch):
    from probes.k4_3k_wider import flatten_fused, geometry_from_chain

    pred = torch.zeros(3, 4, 4)
    pred[:, 0, 0] = 1.0
    z0 = torch.zeros(4, 4)
    z0[0, 1] = 1.0
    geom, sidecar, fused = geometry_from_chain(
        pred, halt_step=3, halves=False, z0_slots=z0
    )
    assert geom["T"] == 3
    assert geom["include_z0"] is False
    assert sidecar["T"] == 4
    assert sidecar["include_z0"] is True
    assert abs(geom["fused"]["r_eff"] - 1.0) < 1e-5
    assert sidecar["fused"]["r_eff"] > geom["fused"]["r_eff"] + 0.5
    mixed = torch.cat([fused[:1] * 0 + flatten_fused(z0.unsqueeze(0)), fused], dim=0)
    # Mixing z0 into the primary matrix must change rank.
    from probes.k4_3k_wider import trajectory_metrics

    mixed_m = trajectory_metrics(mixed)
    assert mixed_m["r_eff"] > geom["fused"]["r_eff"] + 0.5
    print("ok z0 exclusion: sidecar rank rises, primary stays rank-1")


def test_official_l_spec(torch):
    from probes.k4_3k_wider import EPS, official_l_spec

    assert EPS == 1e-7
    torch.manual_seed(4)
    mats = [
        torch.randn(4, 8),
        torch.ones(4, 8),
        torch.eye(4, 8),
        torch.tensor(
            [[1.0, 0, 0, 0], [-1.0, 0, 0, 0], [1.0, 0, 0, 0], [-1.0, 0, 0, 0]]
        ),
    ]
    for H in mats:
        a = official_l_spec(H)
        b = _official_l_spec(H, eps=1e-7)
        assert abs(a - b) < 1e-6, (a, b)
    print("ok official L_spec matches reimplementation")


def test_source_guards():
    source = PROBE.read_text()
    assert "infer_answer" in source
    assert "evaluate.effective_rank" not in source
    assert "covariance_eigh" not in source
    assert "latent_stats_from_chains" not in source
    assert "from evaluate import" not in source
    assert "encoder.forward(batch[\"s0_ids\"]" in source or "encoder.forward(batch['s0_ids']" in source
    # Gold canvases must not be encoded as primary trajectory rows.
    assert "step_ids" not in source
    assert "gold_steps" in source  # recorded unused as T
    print("ok source guards: infer_answer, no gold encode, SVD-on-Z")


def test_default_config_guard():
    from load_config import load_config, md_mode
    from probes.k4_3k_wider import default_config_guard, job_config_guard

    cfg = load_config()
    assert md_mode(cfg) == "off"
    assert int(cfg["stepjepa"]["K"]) == 2
    default_config_guard()
    jobs = job_config_guard()
    assert jobs["concat"]["md_mode"] == "concat"
    assert jobs["concat"]["K"] == 4
    assert jobs["concat"]["layers"] == [3, 8]
    assert jobs["vanilla"]["md_mode"] == "off"
    print("ok default config guard md.mode off K=2")


def test_gpu_phase_refuses_cpu():
    proc = subprocess.run(
        [PY, "-m", "probes.k4_3k_wider", "--phase", "concat", "--out", "/tmp/e003_wider_cpu_refuse"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    text = (proc.stdout or "") + (proc.stderr or "")
    assert "CUDA" in text
    print("ok GPU phase refuses CPU")


def test_check_cli():
    proc = subprocess.run(
        [PY, "-m", "probes.k4_3k_wider", "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload_path = ROOT / "runs" / "k4_3k_wider" / "local_check.json"
    assert payload_path.is_file()
    import json

    payload = json.loads(payload_path.read_text())
    assert payload["cuda_required"] is False
    assert payload["loaded_3k_val_forward"] is False
    assert payload["loaded_3k_weights"] is False
    assert payload["default_config"]["md_mode"] == "off"
    assert payload["default_config"]["K"] == 2
    print("ok --check CLI")


def test_nmi_gates():
    from probes.k4_3k_wider import compute_nmi, nmi_pair_n

    halt = [1] * 10 + [2] * 195 + [3] * 140 + [4] * 83 + [5] * 42 + [6] * 15 + [7] * 5 + [8] * 4
    assert len(halt) == 494
    assert nmi_pair_n(halt, 1, 2) == 484
    assert nmi_pair_n(halt, 5, 5) == 66
    assert nmi_pair_n(halt, 6, 6) == 24
    torch = __import__("torch")
    fused = []
    for t in halt:
        fused.append(torch.nn.functional.normalize(torch.randn(t, 16), dim=-1))
    ids = [f"validation-{i}" for i in range(494)]
    payload = compute_nmi(fused, halt, ids)
    pair56 = [p for p in payload["pairs"] if p["i"] == 5 and p["j"] == 6][0]
    pair15 = [p for p in payload["pairs"] if p["i"] == 1 and p["j"] == 5][0]
    pair12 = [p for p in payload["pairs"] if p["i"] == 1 and p["j"] == 2][0]
    assert pair56["n"] == 24
    assert pair56["k16"]["status"] == "skipped"
    assert pair56["k32"]["status"] == "skipped"
    assert pair15["n"] == 66
    assert pair15["k16"]["status"] == "ok"
    assert pair15["k32"]["status"] == "skipped"
    assert pair12["n"] == 484
    assert pair12["k16"]["status"] == "ok"
    assert pair12["k32"]["status"] == "ok"
    print("ok NMI gates match concat halt hist")


def _concat_cfg():
    from load_config import load_config

    cfg = copy.deepcopy(load_config(ROOT / "configs/concat_k4_3k.yaml"))
    cfg["runtime"] = dict(cfg.get("runtime") or {})
    cfg["runtime"]["activation_checkpoint"] = False
    cfg["lora"] = dict(cfg["lora"])
    cfg["lora"]["dropout"] = 0.0
    return cfg


def test_fixture_infer_shapes(torch):
    from data.collator import collate_records
    from data.gsm8k_aug import load_records
    from model.stepjepa import StepJEPA
    from probes.k4_3k_wider import flatten_fused, flatten_half, geometry_from_chain

    cfg = _concat_cfg()
    model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    model.eval()
    rec = load_records()[0]
    raw = collate_records(
        [rec],
        model.backbone.tokenize,
        cfg["checkpoint"]["pad_token_id"],
        cfg["canvases"]["L_s"],
        cfg["canvases"]["L_a"],
        cfg["canvases"]["cot_token_cap"],
        eos_id=cfg["checkpoint"]["eos_token_id"],
    )
    batch = {
        key: (value if key in ("answers", "ids") else torch.tensor(value))
        for key, value in raw.items()
    }
    with torch.no_grad():
        out = model.infer_answer(
            batch["x_ids"], batch["x_mask"], batch["s0_ids"], batch["s0_mask"]
        )
        z0 = model.encoder.forward(batch["s0_ids"], batch["s0_mask"])[0]
    chain = out["chain"][0]
    halt = int(out["halt_step"])
    assert tuple(chain.shape[1:]) == (4, 384)
    assert int(chain.shape[0]) == halt
    geom, sidecar, fused = geometry_from_chain(
        chain, halt, halves=True, z0_slots=z0
    )
    assert tuple(fused.shape) == (halt, 1536)
    assert tuple(flatten_half(chain, "ell").shape) == (halt, 768)
    assert geom["include_z0"] is False
    assert sidecar["T"] == halt + 1
    print("ok fixture random-init infer shapes", halt, tuple(fused.shape))


def main():
    try:
        import torch
    except ImportError:
        print("BLOCKED: torch missing; WIDER diagnostic tests not run")
        return 0

    test_rank1_collapse(torch)
    test_diverse_orthonormal(torch)
    test_two_rank_mix(torch)
    test_formula_lock(torch)
    test_collapse_vs_diverse(torch)
    test_signed_cancellation(torch)
    test_t1_excluded_from_means()
    test_halt_truncation(torch)
    test_k_slot_flatten(torch)
    test_z0_exclusion(torch)
    test_official_l_spec(torch)
    test_source_guards()
    test_default_config_guard()
    test_nmi_gates()
    test_fixture_infer_shapes(torch)
    test_gpu_phase_refuses_cpu()
    test_check_cli()
    print("ok k4 3k wider tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
