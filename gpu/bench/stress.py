"""Random problems for a given number of seconds: dataflow == barriers, valid, right cost."""
import sys, time, numpy as np, shufflesnap_gpu as sg
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
end, k, worst = time.time() + float(sys.argv[1]), 0, 0
while time.time() < end:
    n = int(10 ** rng.uniform(0, 5.7)); asp = 2 ** rng.uniform(-4, 4); win = int(rng.choice([5, 8, 12, 16]))
    w = max(1, int(np.sqrt(n * asp))); h = max(1, n // w)
    m = np.ones((h, w), bool) if rng.random() < .5 else rng.random((h, w)) > rng.random() * .9
    m[0, 0] = True
    G = sg.Grid.from_mask(m, (1, 1) if rng.random() < .6 else tuple(2 ** rng.uniform(-2, 2, 2)))
    n = max(1, int(G.n_cells * (1 if rng.random() < .5 else rng.uniform(.3, 1))))
    kind = rng.integers(0, 6)
    P = [lambda: rng.random((n, 2)), lambda: rng.normal(size=(n, 2)) * .02 + rng.random((20, 2))[rng.integers(0, 20, n)], lambda: rng.standard_cauchy((n, 2)),
         lambda: rng.integers(0, 5, (n, 2)), lambda: np.repeat(rng.random((n, 1)), 2, 1), lambda: np.exp(rng.normal(size=(n, 2)) * 4)][kind]()
    norm = str(rng.choice(["bbox", "fit"])); seed = int(rng.integers(1 << 30))
    info = (n, w, h, win, kind, norm, seed, G.pitch, G.mask is not None)
    print(k, info, end="\r", flush=True)
    r = [sg.assign(P, G, window=win, normalize=norm, seed=seed, _barriers=b) for b in (1, 2)]
    c = r[0].cell
    assert (c == r[1].cell).all() and r[0].stats["finished"] and r[1].stats["finished"], info
    assert c.min() >= 0 and c.max() < G.n_cells and len(np.unique(c)) == n, info
    ax, bx, ay, by = r[0].map
    cost = ((P * [ax, ay] + [bx, by] - G.xy(c) * np.array(G.pitch)) ** 2).sum()
    e = abs(cost - r[0].cost) / (cost + 1e-6 * n); worst = max(worst, e)
    assert e < 1e-4, (info, cost, r[0].cost)
    k += 1
print(f"\n{k} problems ok, worst relative cost difference {worst:.1e}")
