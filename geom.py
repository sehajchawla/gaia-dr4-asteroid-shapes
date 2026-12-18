"""Geometry helpers: observer distance and viewing/illumination directions for each transit, the body frame of a
spin axis, and a Fibonacci grid of directions (pole grid)."""
import numpy as np

EPS = np.radians(23.4392911)
REQ2ECL = np.array([[1, 0, 0], [0, np.cos(EPS), np.sin(EPS)], [0, -np.sin(EPS), np.cos(EPS)]])

def geometry(obs):
    """obs: DataFrame for one object. Returns t (days), alpha (rad), E (n,3) target->observer, S (n,3) target->Sun, ecliptic."""
    ra, de = np.radians(obs.ra.values), np.radians(obs.dec.values)
    u = np.c_[np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)]
    G = obs[['xg', 'yg', 'zg']].values.astype(float)
    if np.median(np.linalg.norm(G, axis=1)) > 100:  # km -> au
        G = G / 1.495978707e8
    rD = 10 ** ((obs.g.values - obs.gr.values) / 5)
    lo, hi = np.full(len(rD), 1e-3), np.full(len(rD), 50.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f = mid * np.linalg.norm(G + mid[:, None] * u, axis=1) - rD
        hi = np.where(f > 0, mid, hi); lo = np.where(f > 0, lo, mid)
    D = 0.5 * (lo + hi)
    P = G + D[:, None] * u
    E = -u
    S = -P / np.linalg.norm(P, axis=1)[:, None]
    alpha_geo = np.arccos(np.clip((E * S).sum(1), -1, 1))
    return obs.ep.values.astype(float), obs.alpha.values.astype(float), E @ REQ2ECL.T, S @ REQ2ECL.T, alpha_geo


def spin_frame(lam, bet):
    lam, bet = np.atleast_1d(lam), np.atleast_1d(bet)
    k = np.stack([np.cos(bet) * np.cos(lam), np.cos(bet) * np.sin(lam), np.sin(bet)], -1)
    x0 = np.cross(np.array([0, 0, 1.0]), k)
    nx = np.linalg.norm(x0, axis=-1, keepdims=True)
    x0 = np.where(nx > 1e-9, x0 / np.maximum(nx, 1e-12), np.array([1.0, 0, 0]))
    y0 = np.cross(k, x0)
    return k, x0, y0


def fib_sphere(n):
    i = np.arange(n) + 0.5
    bet = np.arcsin(1 - 2 * i / n)
    lam = (np.pi * (1 + 5 ** 0.5) * i) % (2 * np.pi)
    return lam, bet

