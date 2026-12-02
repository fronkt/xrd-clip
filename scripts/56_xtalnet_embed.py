"""XtalNet's contrastive model (CPCP) as an external learned baseline on the real PXRD benchmark.

XtalNet (Lai et al., Adv. Sci. 2025, doi:10.1002/advs.202410722; arXiv 2401.03862) is the only public model that
scores a powder pattern against a crystal structure. Code: github.com/dptech-corp/XtalNet @ abb058317f (GPL-3.0).
Weights: Zenodo 13629658, XtalNet_ckpt.zip -> ckpt/hmof_{100,400}/CPCP/*.ckpt (CC-BY-4.0). It was trained on simulated
patterns of hypothetical MOFs (hMOF-100: <= 100 atoms per cell; hMOF-400: <= 400), so organic molecular crystals are
outside its training domain; it is run here as released.

The two encoders are re-implemented below in plain torch (no torch_scatter, Lightning or hydra) under the checkpoint's
own parameter names, so the released state dict loads with no missing or unexpected keys, and the same code runs on
CPU and CUDA. What the released code expects (file:line in XtalNet @ abb058317f):

  Pattern  a profile on 2theta 3-30 deg in 0.02 deg steps, 1,351 points (paper Section 2.2; gradio_demo.py:68-74;
           example/case.txt), Cu K-alpha (the paper names no wavelength; example/case.txt fits its case_gt.cif at
           1.5406 A, median peak error 0.007 deg, against 0.034 deg for Mo). y -> (y - min) / max (dataset.py:68,
           eval_utils.py:321); peaks = scipy find_peaks(height=0.01, prominence=0.02) (dataset.py:70,
           eval_utils.py:322). One token per peak: its INDEX on that grid as a learned position embedding
           (bert.py:32,77-94; at most 2,048) plus an MLP of its height (bert.py:24-29,93); a CLS token is prepended
           (bert.py:97-100) and its output is the pattern feature (bert.py:111; cpcp_module.py:147-148). Pre-LN
           Transformer, 8 layers, 512-d, 64 heads, GELU (bert.py:120-133; transformer_encoder*.py).
  Crystal  every atom of the unit cell, H included (hMOF cells are P1 and Niggli-reduced, paper Section 4 and
           example/case_gt.cif). Atom type Z -> embedding row Z - 1 of 100 (cpcp_module.py:56,89); fractional
           coordinates; lattice from (a, b, c, alpha, beta, gamma) (cpcp_module.py:149; data_utils.py:260-288).
           Fully connected graph inside the cell, self-pairs included, no distance cutoff (cpcp_module.py:77-83,
           edge_style fc). Edge input: both node features, the 9 entries of L L^T and a sin/cos embedding of
           x_j - x_i at 128 integer frequencies (cspnet_ccsg.py:15-27,62-78); 6 pre-LN residual layers with mean
           aggregation (cspnet_ccsg.py:80-94); final LayerNorm, mean over atoms, bias-free linear
           (cpcp_module.py:94-98). The network has no atom cap; training cut cells at 100 / 400 atoms (paper Section 2.2;
           dataset.py:30-37). Only H C N O F Cl Br V Cu Zn (+ Zr in hMOF-400) have trained embedding rows; every other
           row of the released embedding is zero, so S, P, I, B and Si atoms all enter as the same untrained token.
  Score    cosine of the two L2-normalised 512-d features (cpcp_module.py:157-158,177; retrieval in paper Section 2.3).

Choices made here (the benchmark's own conventions where XtalNet leaves a choice):
  Queries  each measured pattern is put on Cu K-alpha1 2theta through its d-spacings, exactly as
           real_patterns.to_cu_grid does (recorded wavelength, else Cu), but interpolated onto XtalNet's 3-30 deg grid
           rather than our 5-50 deg one, so a pattern measured below 5 deg keeps those peaks and everything above 30 deg
           is dropped, as in XtalNet's training data. Two variants as in the benchmark: bkg (rolling-minimum background
           removed, real_patterns.preprocess; the XtalNet authors also remove the background of experimental data, paper
           Section 2.2) and raw. XtalNet's own normalisation and peak picking follow.
  Library  the stored asymmetric unit (cache/sticks) expanded by the entry's own CIF operators (cache/sticks_symops),
           sites closer than 0.3 A merged, reduced to a primitive cell with the centring translations read from the
           operators, Niggli-reduced (pymatgen). All atoms, no cap; n_cell is stored per entry. An entry whose centring is
           not recognised, or whose primitive count is not n_conventional / multiplicity, keeps its conventional cell
           (flag 1).

Outputs (in --emb_dir, one directory per checkpoint and library; a manifest refuses to mix them):
  emb_<stickdir>_<shard>_<n>.npy     unit structure embeddings, library order (19's naming)
  cells_<stickdir>_<shard>_<n>.npz   n_cell, n_conv, flag per entry
  parts/                             resumable partial results (removed once a shard is assembled)
  queries.npz                        unit pattern embeddings of the measured queries, raw and bkg, in 19's query order
eval writes the ranks in 28 eval's format: keys "<std|sc>|model_<bkg|raw>" (0-based rank; -1 = no truth in library),
the classical keys copied from <work>/rescore_<tag>/ranks.npz, and a JSON with per_pattern / macro / paired_vs_base
(vs our model's ranks in that file), so scripts/43, 45 and 48 can read XtalNet like a retrained model.

  PYTHONPATH=src python scripts/56_xtalnet_embed.py lib     --ckpt <hmof_400_cpcp.ckpt> --emb_dir cache/xtalnet_hmof400 \
      [--device cuda] [--shard K ...] [--limit N]
  PYTHONPATH=src python scripts/56_xtalnet_embed.py queries --ckpt <...> --emb_dir cache/xtalnet_hmof400
  PYTHONPATH=src python scripts/56_xtalnet_embed.py eval    --emb_dir cache/xtalnet_hmof400 [--work cache/real_bench]
  PYTHONPATH=src python scripts/56_xtalnet_embed.py sanity  --ckpt <...> --emb_dir <smoke dir> --limit 200
  open COD replica: XRD_STICK_DIRS=cod/sticks, --emb_dir cache/xtalnet_hmof400_cod, --work cache/real_bench_cod,
      --truth C:/Users/frank/xrd-clip-data/cod/opxrd_truth_cod.json
"""
from __future__ import annotations

import argparse
import collections
import functools
import itertools
import json
import math
import os
import pickle
import sys
import time
import types
from importlib import import_module

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
bench = import_module("19_real_bench")

XGRID = 3.0 + 0.02 * np.arange(1351)       # XtalNet's 2theta grid (deg); a peak token is its index on this grid
PEAK_HEIGHT, PEAK_PROMINENCE = 0.01, 0.02
MERGE_TOL = 0.3                            # angstrom: symmetry copies closer than this are one site
DIM = 512


# ------------------------------------------------------------------------------------------------
# checkpoint: a Lightning pickle, loaded without letting the file name any code
# ------------------------------------------------------------------------------------------------
class _Inert:
    """Stands in for the omegaconf containers of the checkpoint's hyper_parameters (not needed for the weights)."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _CkptUnpickler(pickle.Unpickler):
    SAFE = {("torch._utils", "_rebuild_tensor_v2"), ("collections", "OrderedDict"), ("collections", "defaultdict"),
            ("builtins", "dict"), ("__builtin__", "dict"), ("typing", "Any")}

    def find_class(self, module, name):
        if (module, name) in self.SAFE:
            return super().find_class(module, name)
        if module.split(".")[0] == "omegaconf":
            return _Inert
        raise pickle.UnpicklingError(f"checkpoint names {module}.{name}; refusing to load it")


_RESTRICTED_PICKLE = types.SimpleNamespace(__name__="restricted_pickle", Unpickler=_CkptUnpickler, load=pickle.load)


def load_model(path: str, device: str) -> "XtalNetCPCP":
    sd = torch.load(path, map_location="cpu", pickle_module=_RESTRICTED_PICKLE, weights_only=False)["state_dict"]
    model = XtalNetCPCP()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[xtalnet] {path}: {len(sd)} tensors, {sum(v.numel() for v in sd.values()) / 1e6:.2f} M parameters; "
          f"missing keys {missing}, unexpected keys {unexpected}", flush=True)
    if missing or unexpected:
        raise SystemExit("[xtalnet] checkpoint does not match the architecture")
    return model.to(device).eval()


# ------------------------------------------------------------------------------------------------
# model (inference path of xtalnet/pl_modules; parameter names as in the checkpoint)
# ------------------------------------------------------------------------------------------------
class _SelfAttention(nn.Module):
    """transformer/multihead_attention.py:12-118 (SelfMultiheadAttention, no dropout at inference)."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads, self.hd = heads, d // heads
        self.in_proj = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)

    def forward(self, x, pad):
        B, T, d = x.shape
        q, k, v = self.in_proj(x).chunk(3, dim=-1)

        def split(t):
            return t.view(B, T, self.heads, self.hd).transpose(1, 2).contiguous().view(B * self.heads, T, self.hd)
        q, k, v = split(q) * self.hd ** -0.5, split(k), split(v)
        w = torch.bmm(q, k.transpose(1, 2))
        if pad is not None:
            w = w.view(B, self.heads, T, T).masked_fill(pad[:, None, None, :], float("-inf")).view(B * self.heads, T, T)
        o = torch.bmm(F.softmax(w, dim=-1), v)
        return self.out_proj(o.view(B, self.heads, T, self.hd).transpose(1, 2).contiguous().view(B, T, d))


class _EncoderLayer(nn.Module):
    """transformer/transformer_encoder_layer.py (post_ln False: pre-LN; GELU)."""

    def __init__(self, d: int, ffn: int, heads: int):
        super().__init__()
        self.self_attn = _SelfAttention(d, heads)
        self.self_attn_layer_norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ffn)
        self.fc2 = nn.Linear(ffn, d)
        self.final_layer_norm = nn.LayerNorm(d)

    def forward(self, x, pad):
        x = x + self.self_attn(self.self_attn_layer_norm(x), pad)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class _SentenceEncoder(nn.Module):
    """transformer/transformer_encoder.py (rel_pos False, post_ln False)."""

    def __init__(self, d: int = DIM, ffn: int = 2048, heads: int = 64, layers: int = 8):
        super().__init__()
        self.emb_layer_norm = nn.LayerNorm(d)
        self.final_layer_norm = nn.LayerNorm(d)
        self.layers = nn.ModuleList([_EncoderLayer(d, ffn, heads) for _ in range(layers)])

    def forward(self, x, pad):
        x = self.emb_layer_norm(x)
        if pad is not None:
            x = x * (1 - pad.unsqueeze(-1).type_as(x))
        for layer in self.layers:
            x = layer(x, pad)
        return self.final_layer_norm(x)


class PxrdEncoder(nn.Module):
    """bert.py BertModel: peak tokens (grid index -> position embedding, height -> MLP) behind a CLS token."""

    def __init__(self, d: int = DIM, max_seq_len: int = 2048):
        super().__init__()
        self.embed_tokens = nn.Sequential(nn.Linear(1, d), nn.LayerNorm(d), nn.ReLU(True), nn.Linear(d, d))
        self.vnode_encoder = nn.Embedding(1, d)
        self.embed_positions = nn.Embedding(max_seq_len, d)
        self.sentence_encoder = _SentenceEncoder(d)

    def forward(self, pos, height, pad=None):
        """pos (B, P) long grid indices, height (B, P) normalised heights, pad (B, P) bool -> CLS output (B, d)."""
        x = self.embed_tokens(height.unsqueeze(-1)) + self.embed_positions(pos)
        x = torch.cat([self.vnode_encoder.weight.unsqueeze(0).expand(x.shape[0], 1, -1), x], dim=1)
        if pad is not None and pad.any():
            pad = F.pad(pad, (1, 0), value=False)
        else:
            pad = None
        return self.sentence_encoder(x, pad)[:, 0]


class CSPLayer(nn.Module):
    """cspnet_ccsg.py:30-94, evaluated densely on a padded batch of cells.

    The first edge Linear acts on cat(h_i, h_j, L L^T, emb(x_j - x_i)); its node and lattice blocks are applied once per
    node / cell and only the 768-wide sin/cos block per pair, which is the same sum in another order. Pairs are processed
    in row chunks so that a single large cell never holds more than `edges` pairs in memory."""

    def __init__(self, d: int = DIM, n_freq: int = 128):
        super().__init__()
        self.edge_mlp = nn.Sequential(nn.Linear(2 * d + 9 + 6 * n_freq, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        self.node_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        self.layer_norm = nn.LayerNorm(d)

    def forward(self, h, frac, gram, mask, freqs, rows: int):
        B, N, d = h.shape
        hn = self.layer_norm(h)
        lin1, lin2 = self.edge_mlp[0], self.edge_mlp[2]
        w = lin1.weight
        p_i = hn @ w[:, :d].T + lin1.bias                       # (B, N, d)  row atom i
        p_j = hn @ w[:, d:2 * d].T                              # (B, N, d)  column atom j
        p_g = gram @ w[:, 2 * d:2 * d + 9].T                    # (B, d)
        w_e = w[:, 2 * d + 9:]                                  # (d, 6 n_freq)
        m = mask.to(h.dtype)
        cnt = m.sum(1).clamp(min=1.0)
        agg = torch.empty_like(h)
        for r0 in range(0, N, rows):
            r1 = min(N, r0 + rows)
            diff = frac[:, None, :, :] - frac[:, r0:r1, None, :]                    # (B, R, N, 3): x_j - x_i
            e = diff.unsqueeze(-1) * freqs                                           # SinusoidsEmbedding
            e = e.reshape(B, r1 - r0, N, -1)
            e = torch.cat((e.sin(), e.cos()), dim=-1) @ w_e.T
            e = F.silu(e + p_i[:, r0:r1, None, :] + p_j[:, None, :, :] + p_g[:, None, None, :])
            e = F.silu(lin2(e))
            agg[:, r0:r1] = torch.einsum("brnd,bn->brd", e, m) / cnt[:, None, None]
        return h + self.node_mlp(torch.cat([hn, agg], dim=-1))


class CrystalEncoder(nn.Module):
    """cpcp_module.py CSPCPCPNet (hidden 512, 6 layers, sin embedding with 128 frequencies, fc edges, ln, ip)."""

    def __init__(self, d: int = DIM, n_types: int = 100, n_layers: int = 6, n_freq: int = 128):
        super().__init__()
        self.node_embedding = nn.Embedding(n_types, d)
        for i in range(n_layers):
            self.add_module(f"csp_layer_{i}", CSPLayer(d, n_freq))
        self.n_layers = n_layers
        self.out_node = nn.Linear(d, d, bias=False)
        self.final_layer_norm = nn.LayerNorm(d)
        self.register_buffer("freqs", 2 * math.pi * torch.arange(n_freq), persistent=False)

    def forward(self, z, frac, gram, mask, rows: int):
        h = self.node_embedding(z - 1)
        for i in range(self.n_layers):
            h = self._modules[f"csp_layer_{i}"](h, frac, gram, mask, self.freqs, rows)
        h = self.final_layer_norm(h)
        m = mask.unsqueeze(-1).to(h.dtype)
        return self.out_node((h * m).sum(1) / m.sum(1))


class XtalNetCPCP(nn.Module):
    def __init__(self):
        super().__init__()
        self.pxrd_encoder = PxrdEncoder()
        self.crystal_encoder = CrystalEncoder()
        self.logit_scale = nn.Parameter(torch.ones(1))


def lattice_gram(lengths: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """L L^T, flattened, with L built as data_utils.py:260-288 lattice_params_to_matrix_torch builds it."""
    ang = torch.deg2rad(angles)
    c, s = torch.cos(ang), torch.sin(ang)
    val = torch.clamp((c[:, 0] * c[:, 1] - c[:, 2]) / (s[:, 0] * s[:, 1]), -1.0, 1.0)
    g_star = torch.arccos(val)
    zero = torch.zeros_like(lengths[:, 0])
    va = torch.stack([lengths[:, 0] * s[:, 1], zero, lengths[:, 0] * c[:, 1]], dim=1)
    vb = torch.stack([-lengths[:, 1] * s[:, 0] * torch.cos(g_star), lengths[:, 1] * s[:, 0] * torch.sin(g_star),
                      lengths[:, 1] * c[:, 0]], dim=1)
    vc = torch.stack([zero, zero, lengths[:, 2]], dim=1)
    L = torch.stack([va, vb, vc], dim=1)
    return (L @ L.transpose(-1, -2)).reshape(-1, 9)


# ------------------------------------------------------------------------------------------------
# library entries -> XtalNet's cell
# ------------------------------------------------------------------------------------------------
def _merge_sites(frac: np.ndarray, lat: np.ndarray, tol: float = MERGE_TOL) -> np.ndarray:
    """Indices of the sites kept when every site within `tol` (A, minimum image) of an earlier one is dropped."""
    from scipy.spatial import cKDTree
    f = np.asarray(frac, np.float64) % 1.0
    f[f >= 1.0] -= 1.0
    keep = np.ones(len(f), bool)
    s_min = np.linalg.svd(lat, compute_uv=False).min()
    pairs = cKDTree(f, boxsize=1.0).query_pairs(tol / s_min, output_type="ndarray")   # superset in fractional space
    if len(pairs):
        d = f[pairs[:, 1]] - f[pairs[:, 0]]
        d -= np.round(d)
        close = np.linalg.norm(d @ lat, axis=1) < tol
        keep[pairs[close].max(axis=1)] = False
    return np.nonzero(keep)[0]


@functools.lru_cache(maxsize=None)
def primitive_basis(centring: tuple) -> "np.ndarray | None":
    """Rows = a primitive basis of the lattice Z^3 + {centring translations, in sixths}, in conventional fractional
    coordinates; None if no basis of the right volume is found among short lattice vectors."""
    cs = [np.array(c, np.float64) / 6.0 for c in centring]
    mult = len(cs) + 1
    vecs = {tuple(np.round(c + n, 6)) for c in [np.zeros(3)] + cs for n in itertools.product((-1, 0, 1), repeat=3)}
    vecs = sorted((np.array(v) for v in vecs if any(v)), key=lambda v: (np.linalg.norm(v), tuple(v)))[:40]
    for a, b, c in itertools.combinations(vecs, 3):
        P = np.stack([a, b, c])
        if abs(abs(np.linalg.det(P)) - 1.0 / mult) > 1e-6:
            continue
        inv = np.linalg.inv(P)
        if all(np.allclose(g @ inv, np.round(g @ inv), atol=1e-6) for g in cs + list(np.eye(3))):
            return P if np.linalg.det(P) > 0 else P[[1, 0, 2]]
    return None


def cell_atoms(rec: dict) -> dict:
    """Stick-shard record (atom_z, atom_frac = asymmetric unit, cell, ops) -> all atoms of the primitive Niggli cell."""
    from pymatgen.core import Lattice
    a, b, c, al, be, ga = (float(x) for x in rec["cell"])
    lat = Lattice.from_parameters(a, b, c, al, be, ga).matrix
    ops = np.asarray(rec["ops"], np.float64)
    z0 = np.asarray(rec["atom_z"], np.int64)
    pts = np.einsum("oij,aj->oai", ops[:, :, :3], np.asarray(rec["atom_frac"], np.float64)) + ops[:, None, :, 3]
    z, f = np.tile(z0, len(ops)), pts.reshape(-1, 3)
    k = _merge_sites(f, lat)
    z, f = z[k], f[k] % 1.0
    n_conv, flag = len(z), 0
    cent = sorted({tuple(int(v) for v in np.round(o[:, 3] % 1.0 * 6.0) % 6) for o in ops
                   if np.allclose(o[:, :3], np.eye(3))} - {(0, 0, 0)})
    if cent:
        P = primitive_basis(tuple(cent))
        ok = P is not None
        if ok:
            lat_p, f_p = P @ lat, f @ np.linalg.inv(P)
            k = _merge_sites(f_p, lat_p)
            ok = len(k) * (len(cent) + 1) == n_conv
        if ok:
            lat, z, f = lat_p, z[k], f_p[k] % 1.0
        else:
            flag = 1
    red = Lattice(lat).get_niggli_reduced_lattice()
    f = (f @ lat) @ np.linalg.inv(red.matrix) % 1.0
    return {"z": z, "frac": f.astype(np.float32), "lengths": np.array(red.abc, np.float32),
            "angles": np.array(red.angles, np.float32), "n_conv": n_conv, "flag": flag}


@torch.no_grad()
def encode_cells(model: XtalNetCPCP, cells: "list[dict]", device: str, edges: int) -> np.ndarray:
    """Unit structure embeddings. Cells are sorted by size and batched so that a batch holds at most `edges` atom pairs
    (one cell per batch if it alone has more; its pairs are then chunked by rows)."""
    n = np.array([len(c["z"]) for c in cells])
    order = np.argsort(n, kind="stable")
    out = np.zeros((len(cells), DIM), np.float32)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * int(n[order[j]]) ** 2 <= edges:
            j += 1
        idx = order[i:j]
        N = int(n[idx[-1]])
        z = torch.ones(len(idx), N, dtype=torch.long)
        frac = torch.zeros(len(idx), N, 3)
        mask = torch.zeros(len(idx), N, dtype=torch.bool)
        for r, k in enumerate(idx):
            m = int(n[k])
            z[r, :m] = torch.from_numpy(cells[k]["z"])
            frac[r, :m] = torch.from_numpy(cells[k]["frac"])
            mask[r, :m] = True
        lengths = torch.from_numpy(np.stack([cells[k]["lengths"] for k in idx]))
        angles = torch.from_numpy(np.stack([cells[k]["angles"] for k in idx]))
        gram = lattice_gram(lengths, angles)
        emb = model.crystal_encoder(z.to(device), frac.to(device), gram.to(device), mask.to(device),
                                    rows=max(1, edges // (len(idx) * N)))
        out[idx] = F.normalize(emb, dim=-1).cpu().numpy()
        i = j
    return out


# ------------------------------------------------------------------------------------------------
# patterns -> XtalNet's peak tokens
# ------------------------------------------------------------------------------------------------
def to_xgrid(tt, y, wavelength: float) -> "tuple[np.ndarray, np.ndarray]":
    """real_patterns.to_cu_grid ("interp") onto XGRID: 2theta at `wavelength` -> Cu K-alpha1 through d, then sampled."""
    from xrdclip.data import augment as A
    tt, y = np.asarray(tt, float), np.asarray(y, float)
    s = A.WAVELENGTH / (2 * (wavelength / (2 * np.sin(np.radians(tt / 2)))))
    ok = (s > 0) & (s < 1)
    tt_cu = np.degrees(2 * np.arcsin(s[ok]))
    order = np.argsort(tt_cu)
    tt_cu, yy = tt_cu[order], y[ok][order]
    out = np.zeros(XGRID.size)
    if not len(tt_cu):
        return out.astype(np.float32), np.zeros(XGRID.size, bool)
    mask = (XGRID >= tt_cu[0]) & (XGRID <= tt_cu[-1])
    out[mask] = np.interp(XGRID[mask], tt_cu, yy)
    return out.astype(np.float32), mask


def peak_tokens(y: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """XtalNet's tokenisation of a profile on XGRID: (y - min) / max, scipy find_peaks -> (grid index, height)."""
    from scipy.signal import find_peaks
    y = np.asarray(y, np.float64)
    if y.max() <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    y = (y - y.min()) / y.max()
    pk = find_peaks(y, height=PEAK_HEIGHT, prominence=PEAK_PROMINENCE)[0]
    return pk.astype(np.int64), y[pk].astype(np.float32)


def query_tokens(pattern: dict, wavelength, variant: str) -> "tuple[np.ndarray, np.ndarray, float]":
    """A measured opXRD record -> peak tokens (+ degrees of 3-30 deg covered), preprocessed as the benchmark does."""
    from xrdclip.data import augment as A
    from xrdclip.eval.real_patterns import preprocess
    y, mask = to_xgrid(pattern["two_theta"], pattern["intensity"], float(wavelength or A.WAVELENGTH))
    if mask.any():
        y = preprocess(y, mask, bkg=(variant == "bkg"))
    pos, h = peak_tokens(y)
    return pos, h, float(mask.sum() * 0.02)


@torch.no_grad()
def encode_tokens(model: XtalNetCPCP, toks: "list[tuple]", device: str) -> np.ndarray:
    """One pattern at a time (no padding), unit pattern embeddings."""
    out = []
    for pos, h in toks:
        p = torch.from_numpy(np.asarray(pos, np.int64))[None].to(device)
        x = torch.from_numpy(np.asarray(h, np.float32))[None].to(device)
        out.append(F.normalize(model.pxrd_encoder(p, x), dim=-1).cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------------------------------------
# library bookkeeping
# ------------------------------------------------------------------------------------------------
def selected_shards(args) -> "list[tuple[int, str, int, int]]":
    rows = bench.shard_table(args.limit)
    keep = range(len(rows)) if not args.shard else args.shard
    return [(i,) + tuple(rows[i]) for i in keep]


def stem(path: str, n: int) -> str:
    return f"{os.path.basename(os.path.dirname(path))}_{os.path.basename(path)[:-4]}_{n}"


def check_manifest(args) -> None:
    """One --emb_dir = one checkpoint + one library: refuse to add to a directory made with another."""
    os.makedirs(args.emb_dir, exist_ok=True)
    p = os.path.join(args.emb_dir, "manifest.json")
    m = {"ckpt": os.path.basename(args.ckpt), "stick_dirs": list(bench.STICK_DIRS)}
    if os.path.exists(p):
        old = json.load(open(p))
        if {k: old.get(k) for k in m} != m:
            raise SystemExit(f"[xtalnet] {args.emb_dir} was made with {old}, not {m}")
    else:
        json.dump(m, open(p, "w"), indent=1)


def save_npy(path: str, arr: np.ndarray) -> None:
    np.save(path + ".tmp.npy", arr)
    os.replace(path + ".tmp.npy", path)


def setup(args) -> None:
    bench.unthrottle()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False      # CPU parity (as scripts/44)
    torch.backends.cudnn.allow_tf32 = False


def cmd_lib(args) -> int:
    setup(args)
    check_manifest(args)
    model = load_model(args.ckpt, args.device)
    cpu_model = load_model(args.ckpt, "cpu") if (args.parity and args.device != "cpu") else None
    for si, path, n, _ in selected_shards(args):
        name = stem(path, n)
        final = os.path.join(args.emb_dir, f"emb_{name}.npy")
        if os.path.exists(final):
            print(f"[lib] have {final}", flush=True)
            continue
        recs = bench.load_records(path, 0, n, bench.EMBED_FIELDS)
        if any(r["ops"] is None for r in recs):
            raise SystemExit(f"[lib] {path}: entries without symmetry operators (run scripts/40_symops.py)")
        part_dir = os.path.join(args.emb_dir, "parts", name)
        os.makedirs(part_dir, exist_ok=True)
        t_shard, n_done, pairs_done = time.time(), 0, 0
        for lo in range(0, n, args.part):
            hi = min(n, lo + args.part)
            pf = os.path.join(part_dir, f"part_{lo:07d}.npz")
            if os.path.exists(pf):
                continue
            t0 = time.time()
            cells = [cell_atoms(r) for r in recs[lo:hi]]
            t1 = time.time()
            emb = encode_cells(model, cells, args.device, args.edges)
            t2 = time.time()
            if not np.isfinite(emb).all():
                raise SystemExit(f"[lib] {pf}: non-finite embeddings")
            if cpu_model is not None and lo == 0:
                k = min(args.parity, hi - lo)
                d = float(np.abs(emb[:k] - encode_cells(cpu_model, cells[:k], "cpu", 1 << 17)).max())
                print(f"[parity] {name}: {args.device} vs cpu max |diff| {d:.2e} over {k} entries", flush=True)
                if not d <= args.tol:
                    raise SystemExit("[parity] FAILED")
            nc = np.array([len(c["z"]) for c in cells], np.int32)
            bench.save_npz(pf, emb=emb, n_cell=nc, n_conv=np.array([c["n_conv"] for c in cells], np.int32),
                           flag=np.array([c["flag"] for c in cells], np.int8))
            n_done += hi - lo
            pairs_done += int((nc.astype(np.int64) ** 2).sum())
            print(f"[lib] {name} {hi:,}/{n:,}: cells {t1 - t0:.1f} s, encode {t2 - t1:.1f} s "
                  f"({(t2 - t0) / (hi - lo):.3f} s/structure; {(t2 - t1) / max(1, (nc.astype(np.int64) ** 2).sum()) * 1e6:.2f}"
                  f" us/pair; atoms median {int(np.median(nc))} max {nc.max()})", flush=True)
        parts = [np.load(os.path.join(part_dir, f"part_{lo:07d}.npz")) for lo in range(0, n, args.part)]
        emb = np.concatenate([p["emb"] for p in parts])
        assert emb.shape == (n, DIM), emb.shape
        info = {k: np.concatenate([p[k] for p in parts]) for k in ("n_cell", "n_conv", "flag")}
        bench.save_npz(os.path.join(args.emb_dir, f"cells_{name}.npz"), **info)
        save_npy(final, emb.astype(np.float32))
        for p in parts:
            p.close()
        for lo in range(0, n, args.part):
            os.remove(os.path.join(part_dir, f"part_{lo:07d}.npz"))
        os.rmdir(part_dir)
        print(f"[lib] {final}: {n:,} entries ({time.time() - t_shard:.0f} s this run); cells > 100 atoms "
              f"{int((info['n_cell'] > 100).sum())}, > 400 atoms {int((info['n_cell'] > 400).sum())}, max "
              f"{info['n_cell'].max()}; conventional-cell fallbacks {int(info['flag'].sum())}", flush=True)
    return 0


def library(args):
    """(refcodes, embeddings, cell info) over the selected shards, in library order."""
    rc, emb, info = [], [], collections.defaultdict(list)
    for _, path, n, _ in selected_shards(args):
        with np.load(path, allow_pickle=True) as z:
            rc += [str(x) for x in z["refcode"][:n]]
        name = stem(path, n)
        emb.append(np.load(os.path.join(args.emb_dir, f"emb_{name}.npy")))
        with np.load(os.path.join(args.emb_dir, f"cells_{name}.npz")) as z:
            for k in z.files:
                info[k].append(z[k])
    return rc, np.concatenate(emb), {k: np.concatenate(v) for k, v in info.items()}


def cmd_queries(args) -> int:
    setup(args)
    check_manifest(args)
    model = load_model(args.ckpt, args.device)
    rc = []
    for _, path, n, _ in selected_shards(args):
        with np.load(path, allow_pickle=True) as z:
            rc += [str(x) for x in z["refcode"][:n]]
    qinfo, excluded, _ = bench.build_queries(args.truth, args.patterns, {r: i for i, r in enumerate(rc)})
    pats ={o["id"]: o for o in json.load(open(args.patterns))["organic"]}
    out = {"ids": np.array([q["id"] for q in qinfo])}
    t0 = time.time()
    for v in ("raw", "bkg"):
        toks = [query_tokens(pats[q["id"]], q["wavelength"], v) for q in qinfo]
        out[f"emb_{v}"] = encode_tokens(model, [(p, h) for p, h, _ in toks], args.device)
        out[f"n_peaks_{v}"] = np.array([len(p) for p, _, _ in toks], np.int32)
        out["coverage_deg"] = np.array([c for _, _, c in toks], np.float32)
    bench.save_npz(os.path.join(args.emb_dir, "queries.npz"), **out)
    print(f"[queries] {len(qinfo)} patterns ({len(excluded)} excluded) in {time.time() - t0:.1f} s; peaks per pattern "
          f"bkg median {int(np.median(out['n_peaks_bkg']))} (min {out['n_peaks_bkg'].min()}, max "
          f"{out['n_peaks_bkg'].max()}), raw median {int(np.median(out['n_peaks_raw']))}; 3-30 deg coverage median "
          f"{np.median(out['coverage_deg']):.1f} deg, {int((out['coverage_deg'] < 26.99).sum())} patterns partial", flush=True)
    return 0


def cmd_eval(args) -> int:
    resc = import_module("28_rescore")
    pn = import_module("22_paper_numbers")
    rc, emb, info = library(args)
    N = len(rc)
    gidx = {r: i for i, r in enumerate(rc)}
    qinfo, excluded, _ = bench.build_queries(args.truth, args.patterns, gidx)
    nq = len(qinfo)
    z = np.load(os.path.join(args.emb_dir, "queries.npz"))
    if list(z["ids"]) != [q["id"] for q in qinfo]:
        raise SystemExit("[eval] queries.npz was built for another query list")
    sets = {td: [(np.array([gidx[r] for r in q["sets"][td][0]], dtype=np.int64),
                  np.array([gidx[r] for r in q["sets"][td][1]], dtype=np.int64)) for q in qinfo] for td in ("std", "sc")}
    ranks = {}
    for v in ("bkg", "raw"):
        S = z[f"emb_{v}"].astype(np.float32) @ emb.T
        for td, r in resc.ranks_from_scores(S, sets, nq).items():
            ranks[f"{td}|model_{v}"] = r
    base_path = os.path.join(args.work, f"rescore_{args.tag}", "ranks.npz")
    base = {}
    if os.path.exists(base_path) and not args.limit and not args.shard:
        with np.load(base_path) as b:
            base = {k: b[k] for k in b.files if "@" not in k and b[k].shape == (nq,)}
    out_ranks = {k: v for k, v in base.items() if "model" not in k}
    out_ranks.update(ranks)
    label = args.label or os.path.basename(os.path.normpath(args.emb_dir))
    ranks_out = args.ranks_out or os.path.join(args.emb_dir, f"ranks_{label}.npz")
    np.savez_compressed(ranks_out, **out_ranks)

    stems = np.array([q["compound"] for q in qinfo])
    boot = bench.compound_bootstrap(stems)
    cboot = np.random.default_rng(0).integers(0, len(np.unique(stems)), (2000, len(np.unique(stems))))
    man = json.load(open(os.path.join(args.emb_dir, "manifest.json")))
    nc = info["n_cell"]
    res = {"meta": {"model": "XtalNet CPCP (Lai et al. 2025), released checkpoint", "ckpt": man["ckpt"],
                    "stick_dirs": man["stick_dirs"], "n_library": N, "n_queries": nq, "excluded": excluded,
                    "base": base_path if base else None, "ranks": ranks_out,
                    "cells": {"median_atoms": float(np.median(nc)), "over_100": int((nc > 100).sum()),
                              "over_400": int((nc > 400).sum()), "max": int(nc.max()),
                              "conventional_fallbacks": int(info["flag"].sum())},
                    "query_peaks_bkg": {"median": float(np.median(z["n_peaks_bkg"])), "min": int(z["n_peaks_bkg"].min())}},
           "per_pattern": {}, "macro": {}, "paired_vs_base": {}}
    for k, r in ranks.items():
        res["per_pattern"][k] = bench.summarise(r, np.ones(nq, bool), boot)
        res["macro"][k] = {f"top{kk}": pn.macro(r, kk, stems, cboot) for kk in (1, 10)}
        b = base.get(f"{k.split('|')[0]}|model_bkg")
        if b is not None:
            res["paired_vs_base"][k] = {f"top{kk}": pn.paired_macro(r, b, stems, kk) for kk in (1, 10)}
    out = args.out or os.path.join(args.emb_dir, f"rescore_{args.tag}_{label}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"[eval] library {N:,}, {nq} queries -> {ranks_out}, {out}")
    for k in sorted(ranks):
        s, mc = res["per_pattern"][k], res["macro"][k]["top1"]
        if s.get("n"):
            print(f"  {k:14s} n={s['n']:3d} per-pattern top-1 {s['top1']:.3f} top-10 {s['top10']:.3f} median rank "
                  f"{s['median_rank']:.0f}; macro top-1 {mc['value']:.3f} [{mc['ci'][0]:.3f}, {mc['ci'][1]:.3f}]")
    return 0


# ------------------------------------------------------------------------------------------------
# sanity: the cell expansion reproduces the stored sticks; a simulated pattern finds its own entry
# ------------------------------------------------------------------------------------------------
def simulate(cell: dict, lo: float, hi: float):
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    from pymatgen.core import Lattice, Structure
    from xrdclip.data import augment as A
    s = Structure(Lattice.from_parameters(*cell["lengths"], *cell["angles"]), [int(x) for x in cell["z"]], cell["frac"])
    p = XRDCalculator(wavelength=A.WAVELENGTH).get_pattern(s, two_theta_range=(lo, hi))
    return {"two_theta": p.x, "intensity": p.y, "hkl": np.zeros((len(p.x), 3), np.int16),
            "d_hkl": np.asarray(p.d_hkls), "recip": np.eye(3, dtype=np.float32)}


def cmd_sanity(args) -> int:
    from xrdclip.data import augment as A
    setup(args)
    check_manifest(args)
    model = load_model(args.ckpt, args.device)
    si = args.shard[0] if args.shard else 0
    path, n, _ = bench.shard_table(args.limit)[si]
    recs = bench.load_records(path, 0, n, bench.EMBED_FIELDS + bench.RENDER_FIELDS)
    with np.load(path, allow_pickle=True) as z:
        rc = [str(x) for x in z["refcode"][:n]]
    t0 = time.time()
    cells = [cell_atoms(r) for r in recs]
    lib_path = os.path.join(args.emb_dir, f"emb_{stem(path, n)}.npy")
    emb = np.load(lib_path) if os.path.exists(lib_path) else encode_cells(model, cells, args.device, args.edges)
    print(f"[sanity] {n} entries of {path} ({'from ' + lib_path if os.path.exists(lib_path) else 'embedded now'}); "
          f"cells {time.time() - t0:.0f} s", flush=True)

    # 1. expanded cell vs stored sticks, both rendered clean on the benchmark grid
    r_xrd = []
    t0 = time.time()
    for r, c in zip(recs[:args.n_check], cells):
        y_new = A.render_sticks(simulate(c, A.TWO_THETA_MIN, A.TWO_THETA_MAX), A.CLEAN)
        y_old = bench.render([{f: r[f] for f in bench.RENDER_FIELDS}])[0]
        r_xrd.append(float(np.corrcoef(y_new, y_old)[0, 1]))
    r_xrd = np.array(r_xrd)
    print(f"[sanity] expansion check on {len(r_xrd)} entries ({time.time() - t0:.0f} s): Pearson r of the expanded "
          f"cell's pattern vs the stored sticks min {r_xrd.min():.4f}, median {np.median(r_xrd):.5f}, "
          f"r < 0.99: {int((r_xrd < 0.99).sum())}", flush=True)

    # 2. self-retrieval among the n entries from a pattern simulated off the expanded cell, 3-30 deg
    profiles = {"clean": A.CLEAN, "fwhm0.15": A.Params(u=0.0, v=0.0, w=0.15 ** 2)}
    pick = np.linspace(0, n - 1, args.n_sim).round().astype(int)
    rows = []
    for k in pick:
        sticks = simulate(cells[k], float(XGRID[0]), float(XGRID[-1]))
        row = {"refcode": rc[k], "n_cell": int(len(cells[k]["z"]))}
        for name, prm in profiles.items():
            pos, h = peak_tokens(A.render_sticks(sticks, prm, grid=XGRID.astype(np.float32)))
            q = encode_tokens(model, [(pos, h)], args.device)[0]
            s = emb @ q
            row[f"rank_{name}"] = int((s > s[k]).sum()) + 1
            row[f"peaks_{name}"] = int(len(pos))
        rows.append(row)
        print(f"[sanity]   {row}", flush=True)
    summ = {}
    for name in profiles:
        rk = np.array([r[f"rank_{name}"] for r in rows])
        z = (rk.mean() - (n + 1) / 2) / (np.sqrt((n * n - 1) / 12) / np.sqrt(len(rk)))
        summ[name] = {"median_rank": float(np.median(rk)), "mean_rank": float(rk.mean()), "top1": float((rk == 1).mean()),
                      "top10": float((rk <= 10).mean()), "z_vs_chance": float(z)}
        print(f"[sanity] {name}: self rank among {n}: median {np.median(rk):.0f}, mean {rk.mean():.1f} (chance "
              f"{(n + 1) / 2:.1f}, z = {z:.2f}), top-1 {(rk == 1).mean():.2f} (chance {1 / n:.3f}), top-10 "
              f"{(rk <= 10).mean():.2f} (chance {10 / n:.2f})", flush=True)
    out = os.path.join(args.emb_dir, f"sanity_{os.path.basename(args.ckpt)[:-5]}.json")
    json.dump({"library": path, "n": n, "xrd_r": r_xrd.tolist(), "self_retrieval": rows, "summary": summ},
              open(out, "w"), indent=1)
    print(f"[sanity] wrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("lib", "queries", "eval", "sanity"))
    ap.add_argument("--ckpt", default="D:/xrd-clip/xtalnet/ckpt/ckpt/hmof_400/CPCP/hmof_400_cpcp.ckpt")
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--device", default="cpu", help="cpu | cuda | cuda:N")
    ap.add_argument("--shard", type=int, nargs="*", default=None,
                    help="library shard indices (rows of 19's shard_table: CSD 0-5 = cache/sticks, 6 = sticks_extra)")
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N entries of each cache shard (19's --limit)")
    ap.add_argument("--part", type=int, default=2048, help="lib: entries per resumable part file")
    ap.add_argument("--edges", type=int, default=None, help="atom pairs per batch (default 2^17 cpu, 2^21 cuda)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--parity", type=int, default=64, help="lib on cuda: entries of each shard re-embedded on cpu")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--truth", default=f"{bench.DATA}/opxrd/opxrd_truth.json")
    ap.add_argument("--patterns", default=f"{bench.DATA}/opxrd/opxrd_cnrs_organic.json")
    ap.add_argument("--work", default="cache/real_bench", help="eval: where 28's rescore_<tag>/ranks.npz lives")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--label", default=None, help="eval: name of the output files (default: the emb_dir name)")
    ap.add_argument("--ranks_out", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n_check", type=int, default=200, help="sanity: entries whose expansion is checked by XRD")
    ap.add_argument("--n_sim", type=int, default=20, help="sanity: simulated self-retrieval queries")
    args = ap.parse_args()
    if args.edges is None:
        args.edges = 1 << (21 if args.device.startswith("cuda") else 17)
    return {"lib": cmd_lib, "queries": cmd_queries, "eval": cmd_eval, "sanity": cmd_sanity}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
