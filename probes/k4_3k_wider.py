"""
Purpose: WIDER-style geometry on frozen K=4 3K predicted trajectories. Not a WIDER reproduction.
Inputs: 3K checkpoints, pretok val, CUDA.
Outputs: runs/k4_3k_wider/ rank, D_dom, prefix, and NMI JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Official WIDER spectral_perspective_loss uses eps=1e-7.
EPS = 1e-7
CONCAT_SHA = "bc9d2cc9fed1c41d61c5168fa353974560538f328adcf82142e5be87d3a2a99a"
VANILLA_SHA = "afe2a69fea8ea5280294c137783650a60e42bbbf3400e4d21639ba130e5cad8a"
VAL_JSONL_SHA = "2e8a350ceb9cc8b788f6f984b59a54f701f326064d9c4865a27bd62fd46eb0d2"
PRETOK_N_VAL = 494
CONCAT_HALT_HIST = {1: 10, 2: 195, 3: 140, 4: 83, 5: 42, 6: 15, 7: 5, 8: 4}
CONCAT_N_EXACT = 15
VANILLA_HALT_HIST = {
    1: 7,
    2: 130,
    3: 141,
    4: 87,
    5: 61,
    6: 25,
    7: 8,
    8: 13,
    9: 8,
    10: 7,
    11: 6,
    12: 1,
}
VANILLA_N_EXACT = 11
A3_RHO1 = 0.9
A3_R = 0.1195
PRIMARY_PREFIX = (2, 3, 4, 5, 6)
THIN_PREFIX = (7, 8)
NMI_POSITIONS = (1, 2, 3, 4, 5, 6)
K_SLOTS = 4
SLOT_DIM = 384
HALF_DIM = 192
FUSED_DIM = 1536
HALF_FLAT = 768

DEFAULT_CONCAT_CFG = "configs/concat_k4_3k.yaml"
DEFAULT_VANILLA_CFG = "configs/vanilla_k4_3k.yaml"
DEFAULT_CONCAT_CKPT = "runs/md_concat_k4_3k/A/0/checkpoint_last.pt"
DEFAULT_VANILLA_CKPT = "runs/k4_off_3k/A/0/checkpoint_last.pt"
DEFAULT_OUT = "runs/k4_3k_wider"
CONCAT_VAL_DIAG = "runs/md_concat_k4_3k/A/0/val_diagnostic.json"
VANILLA_VAL_DIAG = "runs/k4_off_3k/A/0/val_diagnostic.json"

METRIC_CONTRACT = {
    "include_z0_primary": False,
    "flatten": "k_slots_concat",
    "fused_dim": FUSED_DIM,
    "half_dim": HALF_FLAT,
    "eps": EPS,
    "row_norm": "F.normalize_p2",
    "svd_matrix": "row_normalized_step_trajectory",
    "r_eff": "entropy_of_singular_values",
    "r_eff_note": (
        "p_i = sigma_i / sum sigma; r_eff = exp(-sum p log p). "
        "Headline rank is SVD-on-Z of the per-example step trajectory."
    ),
    "d_dom": "sigma1_sq_over_sum_sigma_sq",
    "R": "l2_norm_of_signed_mean_row",
    "l_spec": "official_wider_spectral_perspective_loss",
    "cosine": "row_normalized_fused_or_half",
    "t1_excluded_from_means": True,
    "prefix_primary": list(PRIMARY_PREFIX),
    "prefix_thin": list(THIN_PREFIX),
    "a3_cancel_flag": {"rho_1_ge": A3_RHO1, "R_le": A3_R, "retuned": False},
    "higher_rank_is_not_better_reasoning": True,
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def load_json(path):
    return json.loads(Path(path).read_text())


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")


def resolve_path(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return path


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def default_config_guard():
    from load_config import load_config, md_mode

    cfg = load_config(ROOT / "configs" / "default.yaml")
    mode = md_mode(cfg)
    k = int(cfg["stepjepa"]["K"])
    if mode != "off" or k != 2:
        raise RuntimeError(f"default configs/default.yaml drifted: md.mode={mode} K={k}")
    return {"md_mode": mode, "K": k, "ok": True}


def job_config_guard():
    from load_config import load_config, md_mode

    concat = load_config(ROOT / DEFAULT_CONCAT_CFG)
    vanilla = load_config(ROOT / DEFAULT_VANILLA_CFG)
    checks = {
        "concat": {
            "K": int(concat["stepjepa"]["K"]),
            "md_mode": md_mode(concat),
            "layers": list(concat["md"]["layers"]),
        },
        "vanilla": {
            "K": int(vanilla["stepjepa"]["K"]),
            "md_mode": md_mode(vanilla),
            "layers": list(vanilla["md"]["layers"]),
        },
    }
    if checks["concat"]["K"] != 4 or checks["concat"]["md_mode"] != "concat":
        raise RuntimeError(f"concat 3K config mismatch: {checks['concat']}")
    if checks["vanilla"]["K"] != 4 or checks["vanilla"]["md_mode"] != "off":
        raise RuntimeError(f"vanilla 3K config mismatch: {checks['vanilla']}")
    if checks["concat"]["layers"] != [3, 8]:
        raise RuntimeError("concat layers must stay [3, 8]")
    return checks


def hash_check(path, expected, label):
    path = resolve_path(path)
    if not path.is_file():
        raise RuntimeError(f"missing {label}: {path}")
    got = sha256_file(path)
    matched = got == expected
    if (not matched) and ("checkpoint" not in label):
        raise RuntimeError(f"{label} SHA256 {got} != pin {expected}")
    return {"path": str(path), "sha256": got, "ok": True, "matched_published_pin": matched}


def ids_sha256(ids):
    blob = "\n".join(ids).encode()
    return hashlib.sha256(blob).hexdigest()


def _as_tensor(H):
    import torch

    if torch.is_tensor(H):
        return H.detach().float().cpu()
    return torch.as_tensor(H, dtype=torch.float32)


def flatten_fused(chain_ex):
    """Flatten K slots of one example chain [T, K, d] to [T, K*d]."""
    chain_ex = _as_tensor(chain_ex)
    if chain_ex.ndim != 3:
        raise ValueError(f"chain must be [T, K, d], got {tuple(chain_ex.shape)}")
    t_len, k, dim = chain_ex.shape
    return chain_ex.reshape(t_len, k * dim)


def flatten_half(chain_ex, which):
    """Concat halves: first 192 of each slot -> ell, last 192 -> L. Flatten 768."""
    chain_ex = _as_tensor(chain_ex)
    if chain_ex.ndim != 3:
        raise ValueError(f"chain must be [T, K, d], got {tuple(chain_ex.shape)}")
    t_len, k, dim = chain_ex.shape
    if dim != SLOT_DIM:
        raise ValueError(f"concat half split expects slot width {SLOT_DIM}, got {dim}")
    if which == "ell":
        half = chain_ex[:, :, :HALF_DIM]
    elif which == "L":
        half = chain_ex[:, :, HALF_DIM:]
    else:
        raise ValueError(f"half must be ell or L, got {which}")
    return half.reshape(t_len, k * HALF_DIM)


def flatten_z0(z0_slots, which="fused"):
    """Flatten one encoded s0 tensor [K, d] with the same K-slot rule."""
    z0_slots = _as_tensor(z0_slots)
    if z0_slots.ndim != 2:
        raise ValueError(f"z0 must be [K, d], got {tuple(z0_slots.shape)}")
    fake = z0_slots.unsqueeze(0)
    if which == "fused":
        return flatten_fused(fake)[0]
    return flatten_half(fake, which)[0]


def row_normalize(H, eps=EPS):
    import torch.nn.functional as F

    H = _as_tensor(H)
    return F.normalize(H.float(), p=2, dim=-1, eps=eps)


def singular_values(Z):
    import torch

    Z = _as_tensor(Z)
    return torch.linalg.svdvals(Z.float())


def r_eff_from_sigma(sigma):
    sigma = [float(v) for v in _as_tensor(sigma).reshape(-1).tolist()]
    total = sum(sigma)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for value in sigma:
        p = value / total
        if p > 0:
            entropy -= p * math.log(p)
    return math.exp(entropy)


def d_dom_from_sigma(sigma):
    sigma = [float(v) for v in _as_tensor(sigma).reshape(-1).tolist()]
    energy = sum(v * v for v in sigma)
    if energy <= 0:
        return 0.0
    return (sigma[0] * sigma[0]) / energy


def signed_mean_R(Z):
    Z = _as_tensor(Z)
    if Z.shape[0] == 0:
        return 0.0
    return float(Z.mean(dim=0).norm().item())


def official_l_spec(H, eps=EPS):
    """Official WIDER spectral_perspective_loss, including detach on q."""
    import torch
    import torch.nn.functional as F

    H = _as_tensor(H)
    normalized_Z = F.normalize(H.float(), p=2, dim=-1, eps=eps)
    col_sum = normalized_Z.sum(dim=0, keepdim=True).t()
    q = col_sum / (torch.sqrt((col_sum ** 2).sum()) + eps)
    q = q.detach()
    regterm = normalized_Z @ q
    return float((regterm ** 2).mean().item())


def cosine_stats(Z):
    Z = _as_tensor(Z)
    m = int(Z.shape[0])
    if m < 2:
        return {"cos_consec": None, "cos_pair": None}
    consec = [float((Z[t] * Z[t + 1]).sum().item()) for t in range(m - 1)]
    pair = []
    for i in range(m):
        for j in range(i + 1, m):
            pair.append(float((Z[i] * Z[j]).sum().item()))
    return {
        "cos_consec": sum(consec) / len(consec),
        "cos_pair": sum(pair) / len(pair),
    }


def prefix_metrics(Z, t):
    Z = _as_tensor(Z)
    if int(Z.shape[0]) < t:
        return None
    prefix = Z[:t]
    sigma = singular_values(prefix)
    return {
        "r_eff": r_eff_from_sigma(sigma),
        "D_dom": d_dom_from_sigma(sigma),
    }


def trajectory_metrics(H, include_prefix=True):
    """Per-example WIDER geometry on unnormalized rows H [m, d]."""
    H = _as_tensor(H)
    m = int(H.shape[0])
    z_norms = [float(v) for v in H.norm(dim=-1).tolist()]
    Z = row_normalize(H)
    sigma = singular_values(Z)
    sigma_list = [float(v) for v in sigma.tolist()]
    r_eff = r_eff_from_sigma(sigma)
    d_dom = d_dom_from_sigma(sigma)
    energy = float((sigma ** 2).sum().item())
    rho_1 = float((sigma[0] ** 2).item()) / m if m else 0.0
    payload = {
        "m": m,
        "z_norms": z_norms,
        "r_eff": r_eff,
        "D_dom": d_dom,
        "tail": 1.0 - d_dom,
        "R": signed_mean_R(Z),
        "rho_1": rho_1,
        "sum_sigma_sq": energy,
        "L_spec": official_l_spec(H),
        "sigma": sigma_list,
        "a3_cancel_flag": bool(rho_1 >= A3_RHO1 and signed_mean_R(Z) <= A3_R),
    }
    payload.update(cosine_stats(Z))
    if include_prefix:
        prefix = {}
        max_t = min(m, max(PRIMARY_PREFIX + THIN_PREFIX))
        for t in range(2, max_t + 1):
            prefix[str(t)] = prefix_metrics(Z, t)
        payload["prefix"] = prefix
    return payload


def truncate_chain(chain_ex, halt_step):
    chain_ex = _as_tensor(chain_ex)
    halt_step = int(halt_step)
    if chain_ex.shape[0] < halt_step:
        raise ValueError(f"chain length {chain_ex.shape[0]} < halt_step {halt_step}")
    return chain_ex[:halt_step]


def geometry_from_chain(chain_ex, halt_step, halves=False, z0_slots=None):
    """Primary trajectory uses halt-truncated predicted chain. z0 is optional sidecar."""
    chain_ex = truncate_chain(chain_ex, halt_step)
    fused = flatten_fused(chain_ex)
    out = {
        "T": int(fused.shape[0]),
        "include_z0": False,
        "fused": trajectory_metrics(fused),
    }
    if halves:
        out["ell"] = trajectory_metrics(flatten_half(chain_ex, "ell"))
        out["L"] = trajectory_metrics(flatten_half(chain_ex, "L"))
    sidecar = None
    if z0_slots is not None:
        z0_fused = flatten_z0(z0_slots, "fused")
        fused_z0 = _as_tensor(fused)
        import torch

        stacked = torch.cat([z0_fused.unsqueeze(0), fused_z0], dim=0)
        sidecar = {
            "T": int(stacked.shape[0]),
            "include_z0": True,
            "fused": trajectory_metrics(stacked),
        }
        if halves:
            z0_ell = flatten_z0(z0_slots, "ell")
            z0_L = flatten_z0(z0_slots, "L")
            sidecar["ell"] = trajectory_metrics(
                torch.cat([z0_ell.unsqueeze(0), flatten_half(chain_ex, "ell")], dim=0)
            )
            sidecar["L"] = trajectory_metrics(
                torch.cat([z0_L.unsqueeze(0), flatten_half(chain_ex, "L")], dim=0)
            )
    return out, sidecar, fused


def _finite_mean_std_median(values):
    values = [float(v) for v in values if v is not None]
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "median": None}
    mean = sum(values) / n
    std = statistics.stdev(values) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "median": statistics.median(values),
    }


SCALAR_KEYS = ("r_eff", "D_dom", "tail", "R", "rho_1", "L_spec", "cos_consec", "cos_pair")


def aggregate_matrix(rows, key):
    usable = [row for row in rows if int(row["T"]) >= 2 and row.get(key) is not None]
    block = {"n_T_ge_2": len(usable)}
    for metric in SCALAR_KEYS:
        block[metric] = _finite_mean_std_median(
            [row[key].get(metric) for row in usable]
        )
    block["a3_cancel_count"] = sum(
        1 for row in usable if row[key].get("a3_cancel_flag")
    )
    return block


def prefix_table(rows, key, times):
    table = {}
    for t in times:
        vals_r = []
        vals_d = []
        for row in rows:
            if int(row["T"]) < t:
                continue
            prefix = (row.get(key) or {}).get("prefix") or {}
            item = prefix.get(str(t))
            if not item:
                continue
            vals_r.append(item["r_eff"])
            vals_d.append(item["D_dom"])
        table[str(t)] = {
            "n": len(vals_r),
            "r_eff": _finite_mean_std_median(vals_r),
            "D_dom": _finite_mean_std_median(vals_d),
        }
    return table


def halt_hist(rows):
    counts = Counter(int(row["halt_step"]) for row in rows)
    return {str(k): int(counts[k]) for k in sorted(counts)}


def stop_hist(rows):
    counts = Counter(str(row["stop_reason"]) for row in rows)
    return {k: int(counts[k]) for k in sorted(counts)}


def nmi_pair_n(halt_steps, i, j):
    need = max(int(i), int(j))
    return sum(1 for t in halt_steps if int(t) >= need)


def compute_nmi(fused_Z_rows, halt_steps, example_ids):
    """Across-example NMI. Count-gated. Separate from per-example SVD."""
    halt_steps = [int(t) for t in halt_steps]
    payload = {
        "status": "ok",
        "positions": list(NMI_POSITIONS),
        "protocol": {
            "vectors": "fused_flatten_row_normalized_predicted_steps",
            "scaler": "StandardScaler",
            "pca_n_components": "min(32, n_pool-1, d)",
            "kmeans": "MiniBatchKMeans(random_state=0, n_init=3)",
            "nmi": "sklearn.metrics.normalized_mutual_info_score",
            "k16_min_n": 64,
            "k32_min_n": 96,
        },
        "pairs": [],
        "k16": {"status": "ok", "assignments": {}},
        "k32": {"status": "ok", "assignments": {}},
    }
    try:
        import numpy as np
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.decomposition import PCA
        from sklearn.metrics import normalized_mutual_info_score
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        payload["status"] = "skipped"
        payload["reason"] = f"sklearn unavailable: {exc}"
        return payload

    pair_ns = {}
    for i in NMI_POSITIONS:
        for j in NMI_POSITIONS:
            if j < i:
                continue
            pair_ns[(i, j)] = nmi_pair_n(halt_steps, i, j)

    def gated_positions(min_n):
        used = set()
        for (i, j), n in pair_ns.items():
            if i == j:
                continue
            if n >= min_n:
                used.add(i)
                used.add(j)
        return sorted(used)

    def fit_codebook(k, positions):
        vectors = []
        index = []
        for ex_i, (Z, t_len) in enumerate(zip(fused_Z_rows, halt_steps)):
            for pos in positions:
                if t_len >= pos:
                    vectors.append(Z[pos - 1])
                    index.append((ex_i, pos))
        if not vectors:
            return None, "empty pool"
        pool = np.stack([_as_tensor(v).numpy() for v in vectors], axis=0)
        n_pool, dim = pool.shape
        if n_pool < k:
            return None, f"n_pool {n_pool} < k {k}"
        scaled = StandardScaler().fit_transform(pool)
        n_comp = min(32, n_pool - 1, dim)
        if n_comp < 1:
            return None, "PCA width < 1"
        reduced = PCA(n_components=n_comp, random_state=0).fit_transform(scaled)
        labels = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=3).fit_predict(
            reduced
        )
        by_pos = {pos: {} for pos in positions}
        for (ex_i, pos), lab in zip(index, labels.tolist()):
            by_pos[pos][ex_i] = int(lab)
        return {
            "n_pool": int(n_pool),
            "pca_n_components": int(n_comp),
            "positions": positions,
            "by_pos": by_pos,
        }, None

    books = {}
    for k, min_n, key in ((16, 64, "k16"), (32, 96, "k32")):
        positions = gated_positions(min_n)
        if not positions:
            payload[key]["status"] = "skipped"
            payload[key]["reason"] = f"no pair with n>={min_n}"
            payload[key]["positions"] = []
            books[k] = None
            continue
        book, reason = fit_codebook(k, positions)
        if book is None:
            payload[key]["status"] = "skipped"
            payload[key]["reason"] = reason
            payload[key]["positions"] = positions
            books[k] = None
            continue
        payload[key]["n_pool"] = book["n_pool"]
        payload[key]["pca_n_components"] = book["pca_n_components"]
        payload[key]["positions"] = book["positions"]
        assign = {}
        for pos, mapping in book["by_pos"].items():
            assign[str(pos)] = [
                mapping.get(ex_i) for ex_i in range(len(example_ids))
            ]
        payload[key]["assignments"] = assign
        books[k] = book

    for i in NMI_POSITIONS:
        for j in NMI_POSITIONS:
            if j < i:
                continue
            n = pair_ns[(i, j)]
            rec = {"i": i, "j": j, "n": n}
            if i == j:
                rec["k16"] = {"status": "ok", "nmi": 1.0, "n": n}
                rec["k32"] = {"status": "ok", "nmi": 1.0, "n": n}
                payload["pairs"].append(rec)
                continue
            for k, min_n, field in ((16, 64, "k16"), (32, 96, "k32")):
                if n < min_n:
                    rec[field] = {
                        "status": "skipped",
                        "n": n,
                        "reason": f"n<{min_n}",
                    }
                    continue
                book = books[k]
                if book is None or i not in book["by_pos"] or j not in book["by_pos"]:
                    rec[field] = {
                        "status": "skipped",
                        "n": n,
                        "reason": "codebook unavailable",
                    }
                    continue
                left = []
                right = []
                for ex_i, t_len in enumerate(halt_steps):
                    if t_len >= max(i, j):
                        left.append(book["by_pos"][i][ex_i])
                        right.append(book["by_pos"][j][ex_i])
                rec[field] = {
                    "status": "ok",
                    "n": len(left),
                    "nmi": float(normalized_mutual_info_score(left, right)),
                }
            payload["pairs"].append(rec)
    return payload


def summarize_job(rows, job, halves, nmi_payload, z0_rows, identity):
    t1_ids = [row["example_id"] for row in rows if int(row["T"]) == 1]
    summary = {
        "pilot_diagnostic": True,
        "not_wider_reproduction": True,
        "diagnostic": True,
        "higher_rank_is_not_better_reasoning": True,
        "job": job,
        "include_z0": False,
        "n": len(rows),
        "n_T1": len(t1_ids),
        "n_T_ge_2": sum(1 for row in rows if int(row["T"]) >= 2),
        "t1_ids": t1_ids,
        "halt_step_hist": halt_hist(rows),
        "stop_reason_hist": stop_hist(rows),
        "n_exact": sum(1 for row in rows if row.get("exact_match") is True),
        "exact_match": (
            sum(1 for row in rows if row.get("exact_match") is True) / max(len(rows), 1)
        ),
        "fused": aggregate_matrix(rows, "fused"),
        "prefix": {
            "primary": prefix_table(rows, "fused", PRIMARY_PREFIX),
            "thin": prefix_table(rows, "fused", THIN_PREFIX),
        },
        "nmi_status": None if nmi_payload is None else nmi_payload.get("status"),
        "metric_contract": METRIC_CONTRACT,
        "identity": identity,
        "identity_ok": bool(identity.get("ok")),
    }
    if halves:
        summary["ell"] = aggregate_matrix(rows, "ell")
        summary["L"] = aggregate_matrix(rows, "L")
        summary["halves_prefix"] = {
            "ell": {
                "primary": prefix_table(rows, "ell", PRIMARY_PREFIX),
                "thin": prefix_table(rows, "ell", THIN_PREFIX),
            },
            "L": {
                "primary": prefix_table(rows, "L", PRIMARY_PREFIX),
                "thin": prefix_table(rows, "L", THIN_PREFIX),
            },
        }
    if z0_rows is not None:
        summary["z0_sidecar_pointer"] = "z0_sidecar_summary.json"
        summary["z0_sidecar_n"] = len(z0_rows)
    if not summary["identity_ok"]:
        summary["geometry_interpretation"] = "blocked_identity_failed"
    return summary


def identity_check(rows, records, job, ckpt_sha_before, ckpt_sha_after, expected_sha):
    ids = [row["example_id"] for row in rows]
    pretok_ids = [rec["id"] for rec in records]
    diag_path = resolve_path(CONCAT_VAL_DIAG if job == "concat" else VANILLA_VAL_DIAG)
    expected_ids = None
    ids_match_diag = None
    if diag_path.is_file():
        expected_ids = load_json(diag_path).get("example_ids")
        ids_match_diag = ids == expected_ids
    hist = {int(k): int(v) for k, v in halt_hist(rows).items()}
    expected_hist = CONCAT_HALT_HIST if job == "concat" else VANILLA_HALT_HIST
    expected_exact = CONCAT_N_EXACT if job == "concat" else VANILLA_N_EXACT
    n_exact = sum(1 for row in rows if row.get("exact_match") is True)
    stop_ok = all(row.get("stop_reason") == "learned_halt" for row in rows)
    shape_ok = all(
        row.get("chain_K") == K_SLOTS
        and row.get("chain_d") == SLOT_DIM
        and row.get("fused_dim") == FUSED_DIM
        and int(row["T"]) == int(row["halt_step"])
        for row in rows
    )
    checks = {
        "n_eq_494": len(rows) == PRETOK_N_VAL,
        "ids_match_pretok": ids == pretok_ids,
        "ids_match_3k_val": ids_match_diag,
        "halt_hist_match": hist == expected_hist,
        "halt_hist_got": hist,
        "halt_hist_expected": expected_hist,
        "em_match": n_exact == expected_exact,
        "n_exact": n_exact,
        "n_exact_expected": expected_exact,
        "all_learned_halt": stop_ok,
        "chain_shapes_ok": shape_ok,
        "checkpoint_sha_before": ckpt_sha_before,
        "checkpoint_sha_after": ckpt_sha_after,
        "checkpoint_sha_unchanged": ckpt_sha_before == ckpt_sha_after,
        "matched_published_checkpoint_pin": ckpt_sha_before == expected_sha,
    }
    required = [
        checks["n_eq_494"],
        checks["ids_match_pretok"],
        checks["chain_shapes_ok"],
        checks["checkpoint_sha_unchanged"],
    ]
    if ids_match_diag is not None:
        required.append(bool(ids_match_diag))
    if job == "concat":
        required.append(stop_ok)
    if checks["matched_published_checkpoint_pin"]:
        required.append(checks["halt_hist_match"])
        required.append(checks["em_match"])
    checks["ok"] = all(required)
    return checks


def l_spec_hand_check():
    import torch

    collapse = torch.tensor(
        [[3.0, 0.0, 0.0, 0.0], [6.0, 0.0, 0.0, 0.0], [1.5, 0.0, 0.0, 0.0], [9.0, 0.0, 0.0, 0.0]]
    )
    diverse = torch.eye(4, 8)
    cancel = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]
    )
    collapse_v = official_l_spec(collapse)
    diverse_v = official_l_spec(diverse)
    cancel_v = official_l_spec(cancel)
    if abs(collapse_v - 1.0) > 1e-5:
        raise RuntimeError(f"collapse L_spec {collapse_v} != 1")
    if abs(diverse_v - 0.25) > 1e-5:
        raise RuntimeError(f"diverse L_spec {diverse_v} != 0.25")
    if abs(cancel_v - 0.0) > 1e-5:
        raise RuntimeError(f"cancel L_spec {cancel_v} != 0")
    return {
        "eps": EPS,
        "collapse": collapse_v,
        "diverse": diverse_v,
        "cancel": cancel_v,
        "ok": True,
    }


def val_id_check():
    from data.pretokenize import load_cache

    path = ROOT / "data" / "cache" / "validation.jsonl"
    if not path.is_file():
        return {"status": "missing_until_train", "ok": True}
    hash_info = hash_check(path, VAL_JSONL_SHA, "pretok val")
    rows = load_cache(path)
    if len(rows) != PRETOK_N_VAL:
        raise RuntimeError(f"pretok val rows {len(rows)} != {PRETOK_N_VAL}")
    ids = [r["id"] for r in rows]
    matched = None
    diag = ROOT / CONCAT_VAL_DIAG
    if diag.is_file():
        expected = load_json(diag).get("example_ids")
        matched = ids == expected
        if not matched:
            raise RuntimeError("pretok val IDs do not match 3K concat val_diagnostic.json")
    return {
        "n": len(rows),
        "sha256": hash_info["sha256"],
        "first_id": ids[0],
        "last_id": ids[-1],
        "ids_sha256": ids_sha256(ids),
        "ids_match_3k_val_diagnostic": matched,
        "ok": True,
    }


def run_check(out_dir):
    import torch

    out_dir = resolve_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vanilla_hash = None
    vanilla_path = resolve_path(DEFAULT_VANILLA_CKPT)
    if vanilla_path.is_file():
        vanilla_hash = hash_check(vanilla_path, VANILLA_SHA, "vanilla 3K checkpoint")
    payload = {
        "pilot_diagnostic": True,
        "not_wider_reproduction": True,
        "diagnostic": True,
        "higher_rank_is_not_better_reasoning": True,
        "phase": "check",
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_required": False,
        "loaded_3k_val_forward": False,
        "loaded_3k_weights": False,
        "torch": torch.__version__,
        "default_config": default_config_guard(),
        "job_configs": job_config_guard(),
        "concat_ckpt": hash_check(DEFAULT_CONCAT_CKPT, CONCAT_SHA, "concat 3K checkpoint")
        if resolve_path(DEFAULT_CONCAT_CKPT).is_file()
        else {"status": "missing_until_train"},
        "vanilla_ckpt": vanilla_hash,
        "val": val_id_check(),
        "l_spec": l_spec_hand_check(),
        "metric_contract": METRIC_CONTRACT,
        "utc": utc_now(),
    }
    write_json(out_dir / "local_check.json", payload)
    print("ok --check", out_dir / "local_check.json", flush=True)
    return payload


def require_cuda():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("WIDER geometry diagnostic GPU phase requires CUDA")
    return torch.device("cuda")


def load_pretok_val():
    from data.pretokenize import load_cache

    rows = load_cache(ROOT / "data" / "cache" / "validation.jsonl")
    if len(rows) != PRETOK_N_VAL:
        raise RuntimeError(f"pretok val rows {len(rows)} != {PRETOK_N_VAL}")
    return rows


def build_loaded_model(cfg, ckpt_path, device):
    from training.epoch_train import load_train_checkpoint
    from training.trainer import build_model

    model = build_model(cfg, "A", load_pretrained=True, root=ROOT).to(device)
    ckpt_path = resolve_path(ckpt_path)
    load_train_checkpoint(ckpt_path, model, optimizer=None, restore_rng=False)
    model.eval()
    return model


def unload(model):
    import gc

    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def collate_one(rec, model, cfg, device):
    from training.trainer import collate_stepjepa, to_device_batch

    raw = collate_stepjepa([rec], model, cfg)
    return to_device_batch(raw, device)


def infer_predicted_chain(model, batch):
    import torch

    model.eval()
    with torch.no_grad():
        out = model.infer_answer(
            batch["x_ids"], batch["x_mask"], batch["s0_ids"], batch["s0_mask"]
        )
    return out


def encode_z0(model, batch):
    import torch

    with torch.no_grad():
        z0 = model.encoder.forward(batch["s0_ids"], batch["s0_mask"])
    return z0[0].detach().float().cpu()


def example_row(rec, out, geom, halves):
    from training.metrics import numeric_match

    chain = out["chain"][0]
    row = {
        "example_id": rec["id"],
        "halt_step": int(out["halt_step"]),
        "stop_reason": out["stop_reason"],
        "p_done": out["p_done"],
        "T": int(geom["T"]),
        "include_z0": False,
        "pred_text": out["texts"][0],
        "exact_match": bool(numeric_match(out["texts"][0], rec["y"])),
        "gold_step_count": int(rec.get("trace_length") or len(rec.get("gold_steps") or [])),
        "chain_K": int(chain.shape[1]),
        "chain_d": int(chain.shape[2]),
        "fused_dim": FUSED_DIM,
        "fused": geom["fused"],
        "t1_excluded_from_means": int(geom["T"]) == 1,
    }
    if halves:
        row["ell"] = geom["ell"]
        row["L"] = geom["L"]
    return row


def run_val_geometry(model, cfg, records, device, job, halves, z0_sidecar, nmi):
    import torch

    rows = []
    z0_rows = [] if z0_sidecar else None
    fused_Z = []
    halt_steps = []
    ids = []
    for rec in records:
        batch = collate_one(rec, model, cfg, device)
        out = infer_predicted_chain(model, batch)
        chain = out["chain"][0].detach().float().cpu()
        halt_step = int(out["halt_step"])
        if int(chain.shape[0]) != halt_step:
            raise RuntimeError(
                f"{rec['id']} chain length {chain.shape[0]} != halt_step {halt_step}"
            )
        z0_slots = encode_z0(model, batch) if z0_sidecar else None
        geom, sidecar, fused = geometry_from_chain(
            chain, halt_step, halves=halves, z0_slots=z0_slots
        )
        row = example_row(rec, out, geom, halves)
        rows.append(row)
        fused_Z.append(row_normalize(fused))
        halt_steps.append(halt_step)
        ids.append(rec["id"])
        if z0_sidecar:
            z0_rows.append(
                {
                    "example_id": rec["id"],
                    "include_z0": True,
                    "T": sidecar["T"],
                    "fused": sidecar["fused"],
                    **(
                        {"ell": sidecar["ell"], "L": sidecar["L"]}
                        if halves
                        else {}
                    ),
                }
            )
        if len(rows) % 50 == 0:
            print(f"{job} {len(rows)}/{len(records)}", flush=True)
    nmi_payload = None
    if nmi:
        nmi_payload = compute_nmi(fused_Z, halt_steps, ids)
    return rows, z0_rows, nmi_payload


def write_job_artifacts(job_dir, rows, z0_rows, nmi_payload, summary, halves):
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    write_json(job_dir / "summary.json", summary)
    write_jsonl(job_dir / "examples.jsonl", rows)
    t1_rows = [row for row in rows if int(row["T"]) == 1]
    write_json(
        job_dir / "t1.json",
        {
            "include_z0": False,
            "n_T1": len(t1_rows),
            "ids": [row["example_id"] for row in t1_rows],
            "excluded_from_means": True,
            "rows": [
                {
                    "example_id": row["example_id"],
                    "halt_step": row["halt_step"],
                    "stop_reason": row["stop_reason"],
                    "p_done": row["p_done"],
                    "T": row["T"],
                    "fused_z_norms": row["fused"]["z_norms"],
                }
                for row in t1_rows
            ],
        },
    )
    write_json(
        job_dir / "prefix.json",
        {
            "include_z0": False,
            "fused": summary["prefix"],
            "halves": summary.get("halves_prefix"),
        },
    )
    if nmi_payload is not None:
        write_json(job_dir / "nmi.json", nmi_payload)
    else:
        write_json(job_dir / "nmi.json", {"status": "skipped", "reason": "nmi flag off"})
    if halves:
        write_json(
            job_dir / "halves_summary.json",
            {
                "include_z0": False,
                "ell": summary.get("ell"),
                "L": summary.get("L"),
                "prefix": summary.get("halves_prefix"),
            },
        )
    if z0_rows is not None:
        z0_summary = {
            "include_z0": True,
            "label": "z0_sidecar",
            "note": "z0 is encoded s0, not a predicted state. Not mixed into primary means.",
            "n": len(z0_rows),
            "fused": aggregate_matrix(
                [
                    {
                        "T": row["T"],
                        "fused": row["fused"],
                    }
                    for row in z0_rows
                ],
                "fused",
            ),
            "examples": z0_rows,
        }
        write_json(job_dir / "z0_sidecar_summary.json", z0_summary)


def environment_payload():
    import torch

    payload = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "utc": utc_now(),
    }
    if torch.cuda.is_available():
        payload["gpu_name"] = torch.cuda.get_device_name(0)
    return payload


def run_one_job(args, job, records, device):
    from load_config import load_config, md_mode

    if job == "concat":
        cfg_path = args.concat_config
        ckpt_path = args.concat_ckpt
        expected_sha = CONCAT_SHA
        halves = bool(args.halves)
    else:
        cfg_path = args.vanilla_config
        ckpt_path = args.vanilla_ckpt
        expected_sha = VANILLA_SHA
        halves = False

    cfg = load_config(resolve_path(cfg_path))
    mode = md_mode(cfg)
    k = int(cfg["stepjepa"]["K"])
    if k != 4:
        raise SystemExit(f"{job} requires K=4, got {k}")
    if job == "concat" and mode != "concat":
        raise SystemExit("concat phase requires md.mode concat")
    if job == "vanilla" and mode != "off":
        raise SystemExit("vanilla phase requires md.mode off")

    ckpt_path = resolve_path(ckpt_path)
    sha_before = sha256_file(ckpt_path)
    if sha_before != expected_sha:
        print(f"note: {job} checkpoint SHA differs from the published pilot snapshot", flush=True)

    model = build_loaded_model(cfg, ckpt_path, device)
    if job == "concat" and model.heads.md_fuse is None:
        unload(model)
        raise SystemExit("concat phase refused: md_fuse missing")
    if job == "vanilla" and model.heads.md_fuse is not None:
        unload(model)
        raise SystemExit("vanilla phase refused: md_fuse present")

    rows, z0_rows, nmi_payload = run_val_geometry(
        model,
        cfg,
        records,
        device,
        job,
        halves=halves,
        z0_sidecar=bool(args.z0_sidecar),
        nmi=bool(args.nmi),
    )
    unload(model)
    sha_after = sha256_file(ckpt_path)
    identity = identity_check(rows, records, job, sha_before, sha_after, expected_sha)
    summary = summarize_job(
        rows, job, halves, nmi_payload, z0_rows, identity
    )
    job_dir = resolve_path(args.out) / job
    write_job_artifacts(job_dir, rows, z0_rows, nmi_payload, summary, halves)
    meta = {
        "job": job,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha_after,
        "config": str(resolve_path(cfg_path)),
        "md_mode": mode,
        "K": k,
        "md_layers": list(cfg["md"]["layers"]),
        "identity_ok": identity["ok"],
        "n": len(rows),
    }
    print(
        f"ok {job} n={len(rows)} identity_ok={identity['ok']} out={job_dir}",
        flush=True,
    )
    return meta, summary


def run_gpu(args):
    import torch

    device = require_cuda()
    default_config_guard()
    job_config_guard()
    torch.manual_seed(int(args.seed))
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "environment.json", environment_payload())
    records = load_pretok_val()
    val_hash = sha256_file(ROOT / "data" / "cache" / "validation.jsonl")
    if val_hash != VAL_JSONL_SHA:
        raise SystemExit(f"pretok val SHA256 {val_hash} != pin")

    phase = args.phase
    jobs = []
    if phase in ("concat", "all"):
        jobs.append("concat")
    if phase == "vanilla" or phase == "all" or (phase == "concat" and args.vanilla):
        jobs.append("vanilla")
    if phase == "vanilla":
        jobs = ["vanilla"]

    start = utc_now()
    metas = []
    summaries = {}
    identity_ok = True
    for job in jobs:
        meta, summary = run_one_job(args, job, records, device)
        metas.append(meta)
        summaries[job] = {
            "identity_ok": summary["identity_ok"],
            "n": summary["n"],
            "n_T1": summary["n_T1"],
            "n_exact": summary["n_exact"],
            "halt_step_hist": summary["halt_step_hist"],
        }
        identity_ok = identity_ok and bool(summary["identity_ok"])

    ids = [rec["id"] for rec in records]
    primary = metas[0]
    manifest = {
        "pilot_diagnostic": True,
        "not_wider_reproduction": True,
        "diagnostic": True,
        "higher_rank_is_not_better_reasoning": True,
        "job": phase,
        "checkpoint": primary["checkpoint"],
        "checkpoint_sha256": primary["checkpoint_sha256"],
        "hub_id": primary["hub_id"],
        "hub_revision": primary["hub_revision"],
        "config": primary["config"],
        "md_mode": primary["md_mode"],
        "K": primary["K"],
        "md_layers": primary["md_layers"],
        "jobs": metas,
        "split": "val",
        "n": PRETOK_N_VAL,
        "example_ids_sha256": ids_sha256(ids),
        "first_id": ids[0],
        "last_id": ids[-1],
        "include_z0_primary": False,
        "flatten": "k_slots_concat",
        "fused_dim": FUSED_DIM,
        "half_dim": HALF_FLAT,
        "eps": EPS,
        "row_norm": "F.normalize_p2",
        "svd_matrix": "row_normalized_step_trajectory",
        "r_eff": "entropy_of_singular_values",
        "d_dom": "sigma1_sq_over_sum_sigma_sq",
        "l_spec": "official_wider_spectral_perspective_loss",
        "delta": 0,
        "halt": "learned",
        "T_max": 16,
        "precision": "float32",
        "git_commit": git_commit(),
        "val_jsonl_sha256": val_hash,
        "identity_ok": identity_ok,
        "summaries": summaries,
        "started_utc": start,
        "ended_utc": utc_now(),
        "metric_contract": METRIC_CONTRACT,
        "cli": vars(args),
    }
    write_json(out_dir / "manifest.json", manifest)
    write_json(
        out_dir / "summary.json",
        {
            "pilot_diagnostic": True,
            "diagnostic": True,
            "phase": phase,
            "identity_ok": identity_ok,
            "jobs": summaries,
            "include_z0_primary": False,
            "higher_rank_is_not_better_reasoning": True,
        },
    )
    if not identity_ok:
        raise SystemExit("identity_ok false; artifacts kept; do not interpret geometry")
    print("ok phase", phase, out_dir, flush=True)
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="E-003 K=4 3K frozen-checkpoint WIDER geometry diagnostic"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--phase", choices=("check", "concat", "vanilla", "all"), default=None
    )
    parser.add_argument("--concat-config", default=DEFAULT_CONCAT_CFG)
    parser.add_argument("--vanilla-config", default=DEFAULT_VANILLA_CFG)
    parser.add_argument("--concat-ckpt", default=DEFAULT_CONCAT_CKPT)
    parser.add_argument("--vanilla-ckpt", default=DEFAULT_VANILLA_CKPT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--halves", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--z0-sidecar", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--nmi", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--vanilla",
        action="store_true",
        help="With --phase concat, also run the labeled vanilla baseline.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    phase = "check" if args.check else args.phase
    if phase is None:
        raise SystemExit("pass --check or --phase check|concat|vanilla|all")
    if phase == "check":
        run_check(args.out)
        return 0
    run_gpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
