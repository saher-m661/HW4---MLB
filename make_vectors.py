"""make_vectors.py: Offline deterministic construction of 16D shared stock & investor embeddings.

Reads only the supplied CSVs in data/ and external.parquet, enforces strict cutoff dates
(2026-03-02 for holdings/established/2025H2/managers; strictly before listing_date for ipo_2026),
and outputs stocks.csv and managers.csv.
"""
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 43, 44, 45, 46]
K_CF = 15
K_TOTAL = 16


def set_deterministic(seed: int) -> None:
    """Fix all RNG seeds and PyTorch deterministic mode for reproducible execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def compute_ease_svd(X: np.ndarray, S_mgr: np.ndarray, smooth_w: float = 0.25,
                     lam: float = 15.0, k_dim: int = 15, power: float = 0.75):
    """Compute 13F-smoothed EASE item-item reconstruction followed by rank-k SVD."""
    S_norm = S_mgr / np.maximum(S_mgr.sum(axis=1, keepdims=True), 1e-8)
    X_smooth = X + smooth_w * (S_norm @ X)
    G = X_smooth.T @ X_smooth
    P = np.linalg.inv(G + lam * np.eye(X_smooth.shape[1], dtype=np.float64))
    B = P / (-np.diag(P))[None, :]
    np.fill_diagonal(B, 0.0)
    R_ease = X_smooth @ B
    u, s, vt = np.linalg.svd(R_ease, full_matrices=False)
    U = u[:, :k_dim] * (s[:k_dim] ** power)[None, :]
    V = vt[:k_dim, :].T * (s[:k_dim] ** (1.0 - power))[None, :]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-8)
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)
    return U.astype(np.float32), V.astype(np.float32)


def build_stock_features(stk_ext: pd.DataFrame, E_stk: np.ndarray, obs_idx: np.ndarray, pca_dim: int = 28) -> np.ndarray:
    """Construct compact cold-start stock features from LM PCA, filing metadata, and SIC buckets."""
    pca = PCA(n_components=pca_dim, random_state=42)
    pca.fit(E_stk[obs_idx])
    Z_txt = pca.transform(E_stk)
    Z_txt = Z_txt / np.maximum(np.std(Z_txt, axis=0, keepdims=True), 1e-6)

    num = stk_ext[["is_foreign", "is_egc", "log_full_len", "is_clinical"]].to_numpy(dtype=np.float32)
    mu = num[obs_idx].mean(axis=0, keepdims=True)
    sd = np.maximum(num[obs_idx].std(axis=0, keepdims=True), 1e-6)
    num = (num - mu) / sd

    sic = stk_ext["sic"].to_numpy(dtype=np.int64)
    sic_b = np.column_stack([
        (sic >= 2830) & (sic <= 2839),
        (sic >= 3840) & (sic <= 3859),
        (sic >= 7370) & (sic <= 7379),
        (sic >= 3570) & (sic <= 3679),
        (sic >= 6000) & (sic <= 6299),
        (sic >= 6300) & (sic <= 6499),
        (sic >= 1000) & (sic <= 1499),
        (sic >= 4900) & (sic <= 4999),
        ((sic >= 3720) & (sic <= 3769)) | (sic == 3812),
    ]).astype(np.float32)

    return np.hstack([Z_txt, num * 0.4, sic_b * 1.2]).astype(np.float32)


def build_lm_matrices(stk_ext: pd.DataFrame, mgr_ext: pd.DataFrame):
    """Load and blend normalized 5-LM embeddings from external.parquet."""
    weights = [
        ("e5_emb", 1.0),
        ("bge_emb", 0.9),
        ("mpnet_emb", 0.7),
        ("gte_emb", 0.7),
        ("finbert_emb", 0.3),
    ]
    stk_blocks, mgr_blocks = [], []
    for col, wt in weights:
        se = np.vstack(stk_ext[col].to_numpy()).astype(np.float32)
        se /= np.maximum(np.linalg.norm(se, axis=1, keepdims=True), 1e-8)
        me = np.vstack(mgr_ext[col].to_numpy()).astype(np.float32)
        me /= np.maximum(np.linalg.norm(me, axis=1, keepdims=True), 1e-8)
        stk_blocks.append(se * wt)
        mgr_blocks.append(me * wt)
    E_stk = np.hstack(stk_blocks)
    E_stk /= np.maximum(np.linalg.norm(E_stk, axis=1, keepdims=True), 1e-8)
    E_mgr_13f = np.hstack(mgr_blocks)
    E_mgr_13f /= np.maximum(np.linalg.norm(E_mgr_13f, axis=1, keepdims=True), 1e-8)
    return E_stk.astype(np.float32), E_mgr_13f.astype(np.float32)


def sample_test2_pairs(Y_np: np.ndarray, epochs: int, seed: int):
    """Deterministically sample stock pairs and exclusive buyers for Test-2 pairwise margin loss."""
    rng = np.random.default_rng(seed)
    n_obs = Y_np.shape[1]
    t2_pairs = []
    for _ in range(epochs):
        a_idx = rng.integers(0, n_obs, size=64)
        b_idx = rng.integers(0, n_obs, size=64)
        valid = []
        for a, b in zip(a_idx, b_idx):
            if a == b:
                continue
            oa = np.where((Y_np[:, a] == 1) & (Y_np[:, b] == 0))[0]
            ob = np.where((Y_np[:, a] == 0) & (Y_np[:, b] == 1))[0]
            if len(oa) > 0 and len(ob) > 0:
                ia = rng.choice(oa, size=min(12, len(oa)), replace=False)
                jb = rng.choice(ob, size=min(12, len(ob)), replace=False)
                valid.append((int(a), int(b), torch.tensor(ia, dtype=torch.long), torch.tensor(jb, dtype=torch.long)))
        t2_pairs.append(valid)
    return t2_pairs


def train_single_seed(
    U_init_hat: np.ndarray, V_init_hat: np.ndarray,
    E_stk: np.ndarray, E_mgr_blend: np.ndarray,
    X_stk_feat: np.ndarray, Y_obs: np.ndarray, obs_idx: np.ndarray, acq_pairs: list,
    seed: int, w_ease: float = 1.5, w_lm: float = 1.8, w_lm_uv: float = 0.10,
    w_bce: float = 0.2, w_t2: float = 0.25, w_t3: float = 0.30,
    w_align: float = 0.2, l2_g: float = 0.05, epochs: int = 350,
):
    """Jointly optimize 15D manager, observed-stock, and cold-start encoder embeddings."""
    set_deterministic(seed)
    n_mgr, n_obs = U_init_hat.shape[0], len(obs_idx)
    cos_ease_target = torch.tensor(U_init_hat @ V_init_hat.T, dtype=torch.float32)

    E_s_c = E_stk - E_stk[obs_idx].mean(axis=0, keepdims=True)
    E_m_c = E_mgr_blend - E_mgr_blend.mean(axis=0, keepdims=True)
    E_s_c /= np.maximum(np.linalg.norm(E_s_c, axis=1, keepdims=True), 1e-8)
    E_m_c /= np.maximum(np.linalg.norm(E_m_c, axis=1, keepdims=True), 1e-8)
    S_lm = torch.tensor(E_m_c @ E_s_c.T, dtype=torch.float32)

    X_mu = X_stk_feat[obs_idx].mean(axis=0, keepdims=True)
    X_c = torch.tensor(X_stk_feat - X_mu, dtype=torch.float32)
    Y_t = torch.tensor(Y_obs[:, obs_idx], dtype=torch.float32)

    U = nn.Parameter(torch.tensor(U_init_hat, dtype=torch.float32))
    V_obs = nn.Parameter(torch.tensor(V_init_hat, dtype=torch.float32))
    W_g = nn.Linear(X_c.shape[1], K_CF, bias=False)
    nn.init.normal_(W_g.weight, std=0.02)
    alpha_lm = nn.Parameter(torch.tensor(1.0))
    tau = nn.Parameter(torch.tensor(5.0))
    b_s = nn.Parameter(torch.zeros(n_obs))
    b_m = nn.Parameter(torch.zeros(n_mgr))

    t2_pairs = sample_test2_pairs(Y_obs[:, obs_idx], epochs, seed)
    acq_t = [
        (torch.tensor((na == 1).astype(np.float32)), torch.tensor(((hb == 0) & (na == 0)).astype(np.float32)))
        for hb, na in acq_pairs
    ]

    opt = torch.optim.AdamW(
        [U, V_obs, alpha_lm, tau, b_s, b_m] + list(W_g.parameters()),
        lr=0.015, weight_decay=0.0,
    )

    for ep in range(epochs):
        opt.zero_grad()
        u_hat = F.normalize(U, dim=-1)
        v_obs_hat = F.normalize(V_obs, dim=-1)
        g_all_hat = F.normalize(W_g(X_c), dim=-1)

        cos_uv = u_hat @ v_obs_hat.T
        cos_ug_obs = u_hat @ g_all_hat[obs_idx].T
        loss_ease = F.mse_loss(cos_uv, cos_ease_target)
        loss_lm = (
            F.mse_loss(u_hat @ g_all_hat.T, alpha_lm * S_lm)
            + w_lm_uv * F.mse_loss(cos_uv, alpha_lm * S_lm[:, obs_idx])
        )
        logits = tau * cos_ug_obs + b_m[:, None] + b_s[None, :]
        loss_bce = F.binary_cross_entropy_with_logits(logits, Y_t)
        loss_align = w_align * F.mse_loss(g_all_hat[obs_idx], v_obs_hat.detach())
        loss_reg = l2_g * (W_g.weight ** 2).sum()

        loss = w_ease * loss_ease + w_lm * loss_lm + w_bce * loss_bce + loss_align + loss_reg

        if t2_pairs[ep]:
            cos_t2 = u_hat.detach() @ g_all_hat[obs_idx].T
            t2_losses = []
            for a, b, ia, jb in t2_pairs[ep]:
                da = cos_t2[ia, a] - cos_t2[ia, b]
                db = cos_t2[jb, a] - cos_t2[jb, b]
                t2_losses.append(-F.logsigmoid(6.0 * (da[:, None] - db[None, :])).mean())
            loss = loss + w_t2 * torch.stack(t2_losses).mean()

        if acq_t:
            t3_losses = []
            for pos, neg in acq_t:
                has_both = ((pos.sum(dim=1) > 0) & (neg.sum(dim=1) > 0)).float()
                mean_pos = (cos_uv * pos).sum(dim=1) / pos.sum(dim=1).clamp(min=1.0)
                mean_neg = (cos_uv * neg).sum(dim=1) / neg.sum(dim=1).clamp(min=1.0)
                l_m = -F.logsigmoid(6.0 * (mean_pos - mean_neg)) * has_both
                t3_losses.append(l_m.sum() / has_both.sum().clamp(min=1.0))
            loss = loss + w_t3 * torch.stack(t3_losses).mean()

        loss.backward()
        opt.step()

    with torch.no_grad():
        return (
            F.normalize(U, dim=-1).numpy(),
            F.normalize(V_obs, dim=-1).numpy(),
            F.normalize(W_g(X_c), dim=-1).numpy(),
        )


def compute_manager_ipo_propensity(H: dict, est_idx: np.ndarray, ipo25_idx: np.ndarray,
                                   mgr_ext: pd.DataFrame, mgr_ids: list) -> np.ndarray:
    """Compute standardized 1D manager IPO-participation propensity from pre-cutoff data."""
    quarters = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]
    turnovers = np.zeros(len(mgr_ids), dtype=np.float32)
    for m in range(len(mgr_ids)):
        t_vals = []
        for qa, qb in zip(quarters[:-1], quarters[1:]):
            ha = H[qa][m, est_idx] > 0
            hb = H[qb][m, est_idx] > 0
            denom = max(int(ha.sum()), int(hb.sum()), 1)
            t_vals.append(float((ha ^ hb).sum()) / (2.0 * denom))
        turnovers[m] = float(np.mean(t_vals))

    ipo_ever = (H["2025-09-30"][:, ipo25_idx] + H["2025-12-31"][:, ipo25_idx]) > 0
    ipo25_cnt = ipo_ever.sum(axis=1).astype(np.float32)
    frac_est = mgr_ext["frac_in_est"].to_numpy(dtype=np.float32)

    def zscore(x):
        return (x - x.mean()) / max(float(x.std()), 1e-6)

    s_ipo = 0.65 * zscore(np.log1p(ipo25_cnt)) - 0.35 * zscore(frac_est) + 0.15 * zscore(turnovers)
    return zscore(s_ipo).astype(np.float32)


def main() -> None:
    torch.set_num_threads(1)
    comp = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), dtype={"stock_id": str})
    mgr = pd.read_csv(os.path.join(HERE, "data", "manager_info.csv"), dtype={"manager_id": str})
    hold = pd.read_csv(os.path.join(HERE, "data", "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
    ext = pd.read_parquet(os.path.join(HERE, "external.parquet"))

    hold = hold[hold["filing_date"] <= "2026-03-02"].copy()
    stk_ext = ext[ext["entity_type"] == "stock"].set_index("entity_id").reindex(comp["stock_id"]).reset_index()
    mgr_ext = ext[ext["entity_type"] == "manager"].set_index("entity_id").reindex(mgr["manager_id"]).reset_index()

    for _, r in comp.merge(stk_ext[["stock_id", "source_filing_date"]], on="stock_id").iterrows():
        if r["status"] == "ipo_2026":
            assert str(r["source_filing_date"]) < str(r["listing_date"])
        else:
            assert str(r["source_filing_date"]) <= "2026-03-02"

    mgr_ids = mgr["manager_id"].tolist()
    stk_ids = comp["stock_id"].tolist()
    mgr_map = {m: i for i, m in enumerate(mgr_ids)}
    stk_map = {s: i for i, s in enumerate(stk_ids)}

    H = {}
    for q in ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]:
        hm = np.zeros((len(mgr_ids), len(stk_ids)), dtype=np.float32)
        sub = hold[hold["quarter_end"] == q]
        for m, s in zip(sub["manager_id"], sub["stock_id"]):
            hm[mgr_map[m], stk_map[s]] = 1.0
        H[q] = hm

    est_idx = np.array([stk_map[s] for s in comp[comp["status"] == "established"]["stock_id"]])
    ipo25_idx = np.array([stk_map[s] for s in comp[comp["status"] == "ipo_2025H2"]["stock_id"]])
    ipo26_idx = np.array([stk_map[s] for s in comp[comp["status"] == "ipo_2026"]["stock_id"]])
    held_ipo25_idx = np.array([
        i for i in ipo25_idx if (H["2025-09-30"][:, i].sum() + H["2025-12-31"][:, i].sum()) > 0
    ])
    obs_idx = np.concatenate([est_idx, held_ipo25_idx])

    X_est = 0.25 * sum(H[q][:, est_idx] for q in ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"])
    X_ipo25 = np.maximum(H["2025-09-30"][:, held_ipo25_idx], H["2025-12-31"][:, held_ipo25_idx])
    X_ease_in = np.hstack([X_est, 0.8 * X_ipo25])

    cusip_svd = np.vstack(mgr_ext["cusip_svd"].to_numpy()).astype(np.float32)
    S_mgr = np.maximum(cusip_svd @ cusip_svd.T, 0.0)
    np.fill_diagonal(S_mgr, 0.0)

    E_stk, E_mgr_13f = build_lm_matrices(stk_ext, mgr_ext)
    E_mgr_hold = X_ease_in @ E_stk[obs_idx]
    E_mgr_hold /= np.maximum(np.linalg.norm(E_mgr_hold, axis=1, keepdims=True), 1e-8)
    E_mgr_blend = 0.55 * E_mgr_hold + 0.45 * E_mgr_13f
    E_mgr_blend /= np.maximum(np.linalg.norm(E_mgr_blend, axis=1, keepdims=True), 1e-8)

    X_stk_feat = build_stock_features(stk_ext, E_stk, obs_idx, pca_dim=28)
    U_init, V_init = compute_ease_svd(X_ease_in, S_mgr, smooth_w=0.25, lam=15.0, k_dim=K_CF, power=0.75)
    Y_comb = np.maximum(H["2025-09-30"], H["2025-12-31"])

    acq_pairs = [
        (H["2025-03-31"][:, obs_idx], (H["2025-06-30"][:, obs_idx] == 1) & (H["2025-03-31"][:, obs_idx] == 0)),
        (H["2025-06-30"][:, obs_idx], (H["2025-09-30"][:, obs_idx] == 1) & (H["2025-06-30"][:, obs_idx] == 0)),
        (H["2025-09-30"][:, obs_idx], (H["2025-12-31"][:, obs_idx] == 1) & (H["2025-09-30"][:, obs_idx] == 0)),
    ]

    U_list, Vo_list, Vc_list = [], [], []
    U_ref = None
    for sd in SEEDS:
        Uk, Vk_o, Vk_c = train_single_seed(
            U_init, V_init, E_stk, E_mgr_blend, X_stk_feat, Y_comb, obs_idx, acq_pairs, seed=sd
        )
        if U_ref is None:
            U_ref = Uk
            R = np.eye(K_CF, dtype=np.float32)
        else:
            R, _ = orthogonal_procrustes(Uk, U_ref)
        U_list.append(Uk @ R)
        Vo_list.append(Vk_o @ R)
        Vc_list.append(Vk_c @ R)

    U15 = np.mean(U_list, axis=0)
    U15 /= np.maximum(np.linalg.norm(U15, axis=1, keepdims=True), 1e-8)
    V15_obs = np.mean(Vo_list, axis=0)
    V15_obs /= np.maximum(np.linalg.norm(V15_obs, axis=1, keepdims=True), 1e-8)
    V15_cold = np.mean(Vc_list, axis=0)
    V15_cold /= np.maximum(np.linalg.norm(V15_cold, axis=1, keepdims=True), 1e-8)

    s_ipo = compute_manager_ipo_propensity(H, est_idx, ipo25_idx, mgr_ext, mgr_ids)
    U_final = np.column_stack([U15, 0.9 * s_ipo])
    U_final /= np.maximum(np.linalg.norm(U_final, axis=1, keepdims=True), 1e-8)

    V_final = np.zeros((len(stk_ids), K_TOTAL), dtype=np.float32)
    pop_dec = H["2025-12-31"].sum(axis=0)
    obs_set = set(obs_idx.tolist())
    ipo25_set = set(ipo25_idx.tolist())

    for pos, s_idx in enumerate(obs_idx):
        if s_idx in ipo25_set:
            n_h = float(pop_dec[s_idx])
            w_cf = n_h / (n_h + 10.0)
            v_mix = w_cf * V15_obs[pos] + (1.0 - w_cf) * V15_cold[s_idx]
            V_final[s_idx, :K_CF] = v_mix / max(float(np.linalg.norm(v_mix)), 1e-8)
            V_final[s_idx, K_CF] = 0.4 * (1.0 - w_cf)
        else:
            V_final[s_idx, :K_CF] = V15_obs[pos]

    zero_ipo25 = [i for i in ipo25_idx if i not in obs_set]
    for s_idx in zero_ipo25:
        V_final[s_idx, :K_CF] = V15_cold[s_idx]
        V_final[s_idx, K_CF] = 0.4

    V_final[ipo26_idx, :K_CF] = V15_cold[ipo26_idx]
    V_final[ipo26_idx, K_CF] = 0.65
    V_final /= np.maximum(np.linalg.norm(V_final, axis=1, keepdims=True), 1e-8)

    cols = [f"d{j}" for j in range(1, K_TOTAL + 1)]
    stocks_df = pd.DataFrame(V_final, columns=cols)
    stocks_df.insert(0, "stock_id", stk_ids)
    stocks_df.to_csv(os.path.join(HERE, "stocks.csv"), index=False, float_format="%.7f", encoding="utf-8")

    managers_df = pd.DataFrame(U_final, columns=cols)
    managers_df.insert(0, "manager_id", mgr_ids)
    managers_df.to_csv(os.path.join(HERE, "managers.csv"), index=False, float_format="%.7f", encoding="utf-8")
    print(f"Saved stocks.csv ({stocks_df.shape}) and managers.csv ({managers_df.shape}).")


if __name__ == "__main__":
    main()
