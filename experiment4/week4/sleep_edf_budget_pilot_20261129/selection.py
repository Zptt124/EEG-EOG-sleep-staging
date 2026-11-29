"""Label-blind Sleep-EDF selection using the historical condition-A rules."""

from functools import lru_cache

import numpy as np
import torch


def epochs(block):
    first = int(block["first_epoch"])
    return [(block["record_id"], e) for e in range(first, first + 60)]


def quota8(quota):
    scaled = {t: 8 * q for t, q in quota.items()}
    out = {t: q // 10 for t, q in scaled.items()}
    order = sorted(out, key=lambda t: (-(scaled[t] % 10), t))
    for t in order[:8 - sum(out.values())]:
        out[t] += 1
    return out


def composition(blocks, anchor):
    people = {b["subject_id"] for b in anchor}
    return dict(subjects=len({b["subject_id"] for b in blocks}),
                nights=len({b["record_id"] for b in blocks}),
                new_person_blocks=sum(b["subject_id"] not in people for b in blocks))


class Roster:
    def __init__(self, roster, candidates, anchor, features):
        self.roster = roster
        self.anchor = anchor
        self.ids = sorted(candidates)
        self.blocks = [candidates[b] for b in self.ids if int(candidates[b]["in_A"])]
        self.thirds = np.array([int(b["night_third"]) for b in self.blocks])
        self.block_ids = [b["block_id"] for b in self.blocks]
        self.anchor_keys = [key for b in anchor for key in epochs(b)]
        self.block_keys = [epochs(b) for b in self.blocks]
        self.keys = sorted(set().union(*map(set, self.block_keys)))
        assert len(self.keys) == 60 * len(self.blocks), "Candidate grid blocks overlap"
        assert not set(self.keys).intersection(self.anchor_keys)
        self.x = features(self.keys)
        self.ax = features(self.anchor_keys)
        pos = {key: i for i, key in enumerate(self.keys)}
        self.indices = np.array([[pos[key] for key in keys] for keys in self.block_keys])

    def prepare_distances(self):
        mu, sd = self.x.mean(0), np.maximum(self.x.std(0), 1e-6)

        def unit(x):
            z = (x - mu) / sd
            return z / np.linalg.norm(z, axis=1, keepdims=True)

        z = unit(self.x)
        az = unit(self.ax)
        tsel = np.arange(len(z))
        if len(z) > 10000:
            tsel = np.sort(np.random.default_rng([2026112921, self.roster]).choice(len(z), 10000, replace=False))
        targets = z[tsel]
        t = torch.from_numpy(targets)
        self.coverage0 = (t @ torch.from_numpy(az).T).max(1).values.numpy()
        self.distance0 = 1.0 - (targets @ az.T).max(1)
        self.sim = np.empty((len(self.blocks), len(targets)), np.float32)
        self.dist = np.empty_like(self.sim)
        self.target_order = tsel
        for i, ids in enumerate(self.indices):
            x = z[ids]
            self.sim[i] = (t @ torch.from_numpy(x).T).max(1).values.numpy()
            self.dist[i] = 1.0 - (targets @ x.T).max(1)

    def random(self, draw, quota):
        scores = dict(zip(self.ids, np.random.default_rng([2026112903, self.roster, draw, 1]).random(len(self.ids))))
        ranked = sorted(self.blocks, key=lambda b: (scores[b["block_id"]], b["block_id"]))
        return [b for t, n in sorted(quota.items()) for b in
                [b for b in ranked if int(b["night_third"]) == t][:n]]

    def greedy(self, draw, quota, arm, moments=None):
        rng = np.random.default_rng([{"coverage": 2026112922, "kcenter": 2026112931,
                                     "gradient": 2026120101, "coverage_gradient": 2026120101}[arm],
                                     self.roster, draw])
        remaining = np.ones(len(self.blocks), dtype=bool)
        left = np.array([0, *[quota[t] for t in (1, 2, 3)]])
        coverage, dist = self.coverage0.copy(), self.distance0.copy()
        selected = []
        if moments is not None:
            block_moments, prior = moments
            prior = prior.copy()
        for _ in range(sum(quota.values())):
            legal = np.flatnonzero(remaining & (left[self.thirds] > 0))
            if arm == "kcenter":
                improved = (self.dist[legal] < dist).any(0)
                hits = np.lexsort((self.target_order, -dist))
                hits = hits[improved[hits]]
                if hits.size:
                    t = hits[0]
                    candidates = legal[self.dist[legal, t] < dist[t]]
                    top = candidates[np.argsort(self.dist[candidates, t], kind="stable")][:3]
                else:
                    top = legal
            else:
                candidates = legal
                if arm.startswith("coverage"):
                    gain = np.maximum(self.sim[legal], coverage).mean(1) - coverage.mean()
                    candidates = legal[np.argsort(-gain, kind="stable")][:10 if moments is not None else 3]
                if moments is None:
                    top = candidates
                else:
                    candidates = np.sort(candidates)
                    gain = np.linalg.slogdet(prior + block_moments[candidates])[1]
                    top = candidates[np.argsort(-gain, kind="stable")][:3]
            pick = top[int(rng.integers(len(top)))]
            selected.append(self.blocks[pick])
            remaining[pick] = False
            left[self.thirds[pick]] -= 1
            coverage = np.maximum(coverage, self.sim[pick])
            dist = np.minimum(dist, self.dist[pick])
            if moments is not None:
                prior += block_moments[pick]
        return selected

    def matched(self, draw, quota, template):
        target = composition(template, self.anchor)
        anchor_people = {b["subject_id"] for b in self.anchor}
        rng = np.random.default_rng([2026113001, self.roster, draw])
        ranked = [self.blocks[i] for i in rng.permutation(len(self.blocks))]
        people = {p: i for i, p in enumerate(sorted({b["subject_id"] for b in ranked}))}
        bits = [1 << people[b["subject_id"]] for b in ranked]
        new = [b["subject_id"] not in anchor_people for b in ranked]
        thirds = [int(b["night_third"]) - 1 for b in ranked]

        @lru_cache(maxsize=None)
        def search(start, left, newcomers, seen):
            slots = sum(left)
            remaining_people = target["subjects"] - seen.bit_count()
            if not 0 <= newcomers <= slots or not 0 <= remaining_people <= slots:
                return None
            if not slots:
                return ()
            tried = set()
            for i in range(start, len(ranked) - slots + 1):
                third, person = thirds[i], bits[i]
                if not left[third] or (third, person) in tried:
                    continue
                # The earliest block dominates later blocks with the same attributes.
                tried.add((third, person))
                rest = list(left)
                rest[third] -= 1
                tail = search(i + 1, tuple(rest), newcomers - new[i], seen | person)
                if tail is not None:
                    return (i, *tail)
            return None

        indices = search(0, tuple(quota[t] for t in (1, 2, 3)), target["new_person_blocks"], 0)
        search.cache_clear()
        return None if indices is None else [ranked[i] for i in indices]

    def gradient_moments(self, fit, anchor_labels):
        model, mean, std, _ = fit(self.ax, anchor_labels, 0, 30)
        rng = np.random.default_rng(20261201)
        projection = rng.standard_normal((384 * 5, 32), dtype=np.float32).reshape(5, 384, 32)
        projection /= np.sqrt(32)

        def moments(x, ids):
            z = (x - mean) / std
            with torch.inference_mode():
                prob = torch.softmax(model(torch.from_numpy(z)), dim=1).numpy()
            prob[np.arange(len(z)), prob.argmax(1)] -= 1
            gradients = sum(prob[:, c, None] * (z @ projection[c]) for c in range(5))
            g = gradients[ids].astype(np.float64)
            return np.swapaxes(g, -1, -2) @ g / 60

        anchor = moments(self.ax, np.arange(len(self.ax)).reshape(-1, 60))
        return moments(self.x, self.indices), np.eye(32) + anchor.sum(0)
