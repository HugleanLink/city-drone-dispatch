"""Data-driven Hub, Spoke and corridor deployment."""

from dataclasses import asdict, replace
from itertools import combinations
from math import ceil, floor

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from .model import FlightRules, Network, Route, haversine
from .parameters import OrderValues, PlanningParameters
from .speed import distance_screen, distances_between


def order_values(orders, weights=OrderValues()):
    prices = [o.price for o in orders if o.business != "pinhaofan" and o.price is not None]
    median, upper = map(float, np.quantile(prices, [.5, .75])) if prices else (None, None)
    return [value(o, median, upper, weights) for o in orders], [median, upper]


def value(order, median, upper, weights=OrderValues()):
    if order.business == "health":
        return weights.health
    if order.business == "pinhaofan":
        return weights.group_meal
    if order.price is None or median is None:
        return weights.standard
    if order.price >= upper:
        return weights.high
    return weights.standard if order.price >= median else weights.low


def compromise(objectives, ties=(0, 1, 2)):
    matrix = np.asarray(objectives)
    low = matrix.min(axis=0)
    span = matrix.max(axis=0) - low
    distance = ((matrix - low) / np.where(span > 0, span, 1)).max(axis=1)
    return min(range(len(matrix)), key=lambda i: (distance[i], *(matrix[i, j] for j in ties)))


def _grid(pickup, dropoff, step=.005, report=None):
    keys, inverse = np.unique(np.floor(np.concatenate([pickup, dropoff]) / step).astype(int),
                              axis=0, return_inverse=True)
    p = np.bincount(inverse[:len(pickup)], minlength=len(keys))
    d = np.bincount(inverse[len(pickup):], minlength=len(keys))
    features = np.column_stack([p + d, p / (d + 1)])
    if len(np.unique(features, axis=0)) < 4:
        if report is not None:
            report["grid"] = {"cells": [], "reason": "不同的流量与取送比组合不足四个"}
        return (), ()
    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=4, random_state=42, n_init=10).fit(features)
    flow, ratio = np.median(model.cluster_centers_, axis=0)
    hubs, spokes = [], []
    rows = []
    for i, (key, label) in enumerate(zip(keys, model.labels_)):
        f, r = model.cluster_centers_[label]
        point = tuple((key + .5) * step)
        if f > flow:
            (hubs if r > ratio else spokes).append(point)
        if report is not None:
            rows.append({"纬度": point[0], "经度": point[1], "簇": str(label+1),
                         "类别": ("Hub 候选" if r > ratio else "Spoke 候选") if f > flow else
                                 ("低流量高取送比" if r > ratio else "低流量低取送比"),
                         "取货量": int(p[i]), "送达量": int(d[i]), "总流量": float(features[i, 0]),
                         "取送比": float(features[i, 1])})
    if report is not None:
        report["grid"] = {"cells": rows, "step": step, "flow": float(flow), "ratio": float(ratio),
                          "centres": [{"簇": str(i+1), "总流量": float(f), "取送比": float(r)}
                                      for i, (f, r) in enumerate(model.cluster_centers_)]}
    return hubs, spokes


def dbscan_sites(base, pickup, dropoff, parameters, report=None):
    def points(coords):
        unique, counts = np.unique(coords, axis=0, return_counts=True)
        xy = np.asarray([base.xy(p) for p in unique]) * 1000
        return unique, counts, xy

    p, counts, xy = points(pickup)
    neighbors = NearestNeighbors(n_neighbors=min(5, len(p))).fit(xy)
    distance, index = neighbors.kneighbors(xy)
    needed = min(5, len(pickup))
    kth = (counts[index].cumsum(axis=1) >= needed).argmax(axis=1)
    eps = parameters.dbscan_eps or max(100., np.quantile(np.repeat(distance[np.arange(len(p)), kth], counts), .95))
    minimum = parameters.dbscan_samples or max(3, int(.005 * len(pickup)))

    def centers(role, unique, frequency, coords):
        labels = DBSCAN(eps=float(eps), min_samples=minimum).fit_predict(coords, sample_weight=frequency)
        clusters = sorted(set(labels) - {-1})
        result = [tuple(np.average(unique[labels == cluster], axis=0, weights=frequency[labels == cluster]))
                  for cluster in clusters]
        if report is not None:
            indices = np.random.default_rng(42).choice(len(unique), min(3000, len(unique)), replace=False)
            report[role] = {
                "points": [{"经度": float(unique[i, 1]), "纬度": float(unique[i, 0]),
                            "簇": str(labels[i]+1) if labels[i] >= 0 else "噪声", "订单": int(frequency[i])}
                           for i in indices],
                "centres": [{"经度": point[1], "纬度": point[0], "簇": str(cluster+1),
                             "订单": int(frequency[labels == cluster].sum())}
                            for point, cluster in zip(result, clusters)],
                "total": int(frequency.sum()), "noise": int(frequency[labels == -1].sum()),
            }
        return result

    if report is not None:
        report.update(eps=float(eps), minimum=minimum)
    return centers("取货", p, counts, xy), centers("送达", *points(dropoff))


def _choose_hubs(pickup, candidates, weights, duration, parameters, report=None):
    points, inverse = np.unique(pickup, axis=0, return_inverse=True)
    cover = distances_between(np.asarray(candidates)[:, None], points[None, :]) <= parameters.radius
    valid = np.isfinite(duration)
    slow = duration > np.quantile(duration[valid], parameters.slow_quantile) if valid.any() else valid
    counts = np.bincount(inverse)
    bonus = 1 + parameters.slow_bonus * (cover @ np.bincount(inverse, weights=slow) / np.maximum(cover @ counts, 1))
    value_at_pickup = np.bincount(inverse, weights=weights)
    remaining = list(range(len(candidates)))
    selected = []
    union = np.zeros(len(points), dtype=bool)
    for _ in range(min(parameters.max_hubs, len(candidates))):
        scores = ((cover[remaining] | union) @ value_at_pickup) * bonus[remaining]
        best = remaining.pop(int(scores.argmax()))
        if report is not None:
            new = cover[best] & ~union
            combined = union | cover[best]
            report.append({"轮次": len(selected)+1, "站点": f"H{len(selected)+1}",
                           "新增取货覆盖": int(counts[new].sum()),
                           "新增价值": float(value_at_pickup[new].sum()), "加成": float(bonus[best]),
                           "累计取货覆盖率": float(counts[combined].sum()/len(pickup)),
                           "累计取货价值覆盖率": float(value_at_pickup[combined].sum()/(weights.sum() or 1))})
        union |= cover[best]
        selected.append(candidates[best])
    return selected, union[inverse]


def _coverage(sites, endpoints, radius):
    points, inverse = np.unique(endpoints, axis=0, return_inverse=True)
    cover = distances_between(np.asarray(sites).reshape(-1, 1, 2), points[None, :]) <= radius
    return cover[:, inverse]


class DeploymentProblem(Problem):
    def __init__(self, hubs, parents, corridors, cover, weights, estimated, parameters=PlanningParameters()):
        self.hubs = hubs
        self.parents = np.asarray(parents, dtype=int)
        self.corridors = np.asarray(corridors, dtype=int).reshape(-1, 2)
        packed = np.packbits(cover.T, axis=1)
        patterns, inverse = np.unique(packed, axis=0, return_inverse=True)
        self.cover = np.unpackbits(patterns, axis=1, count=len(parents)).T.astype(float)
        self.counts = np.bincount(inverse)
        self.weights = np.bincount(inverse, weights=weights)
        self.estimated = estimated
        self.parameters = parameters
        super().__init__(n_var=hubs + len(parents) + len(corridors), n_obj=3, xl=0, xu=1)

    def decode(self, population):
        opened = np.atleast_2d(population) > .5
        h = opened[:, :self.hubs]
        s = opened[:, self.hubs:self.hubs + len(self.parents)] & h[:, self.parents]
        e = opened[:, self.hubs + len(self.parents):] & h[:, self.corridors].all(axis=2)
        return h, s, e

    def _evaluate(self, population, out, *args, **kwargs):
        h, s, e = self.decode(population)
        covered = (s @ self.cover) > 0
        counts = covered @ self.counts
        values = covered @ self.weights
        p = self.parameters
        cost = h.sum(axis=1)*p.hub_cost + s.sum(axis=1)*p.spoke_cost + e.sum(axis=1)*p.corridor_cost
        cost = cost + counts * (p.air_order_cost - p.ground_order_cost)
        out["F"] = np.column_stack([cost, 1 - values / (self.weights.sum() or 1),
                                    1 - counts / max(self.estimated, 1)])


def deploy(orders, origin, extent, *, max_hubs=15, weight=2., radius=PlanningParameters.radius,
           population=100, generations=200, parameters=None, speed=65., mission_km=20., report=None):
    p = parameters or PlanningParameters(max_hubs=max_hubs, weight=weight, radius=radius,
                                         population=population, generations=generations)
    base = Network(origin, (0, 0, 0, 0), ())
    low, high = (base.xy(point) for point in extent)
    bounds = (floor(low[0] * 2) / 2 - .5, ceil(high[0] * 2) / 2 + .5,
              floor(low[1] * 2) / 2 - .5, ceil(high[1] * 2) / 2 + .5)
    pickup = np.asarray([o.pickup for o in orders], dtype=float).reshape(-1, 2)
    dropoff = np.asarray([o.dropoff for o in orders], dtype=float).reshape(-1, 2)
    km = distances_between(pickup, dropoff)
    duration = np.asarray([o.reference_minutes for o in orders], dtype=float)
    clean = (km >= p.clean_km[0]) & (km <= p.clean_km[1]) & (duration >= 0) & (duration <= p.delivery_max)
    fit_report = None if report is None else report.setdefault("distance", {})
    lo, hi, ratio, bic, fallback = distance_screen(km[clean], target=p.target_means, posterior=p.posterior,
                                                  quantiles=p.quantiles, report=fit_report)
    rules = FlightRules(weight=p.weight, order_min=lo, order_max=hi, access_km=p.radius,
                        leg_min=.000001, leg_max=mission_km/2, report=True)
    base = replace(base, bounds=bounds, rules=rules)
    suitable = clean & (km >= lo) & (km <= hi)
    values, price_cutoffs = order_values([o for o, ok in zip(orders, suitable) if ok], p.values)
    weights = np.asarray(values)
    take, drop = pickup[suitable], dropoff[suitable]
    info = {"planner": "GMM / K-means / DBSCAN / NSGA-II", "screened_orders": len(take),
            "distance_window": [lo, hi], "candidate_fraction": ratio, "distance_bic": bic,
            "distance_fallback": fallback, "price_cutoffs": price_cutoffs, "hub_corridors": [],
            "order_values": asdict(p.values), "planning_speed": speed}
    if report is not None:
        report["clean_orders"] = int(clean.sum())
    if not len(take):
        return replace(base, diagnostics=info)
    if report is not None:
        report["cluster_input"] = (take, drop)
    hubs, spokes = _grid(take, drop, p.grid_step, report)
    info["grid_candidates"] = [len(hubs), len(spokes)]
    if not hubs or not spokes:
        hubs, spokes = dbscan_sites(base, take, drop, p, None if report is None else report.setdefault("dbscan", {}))
        info["candidate_method"] = "DBSCAN"
    else:
        info["candidate_method"] = "网格 K-means"
    info["site_candidates"] = [len(hubs), len(spokes)]
    if not hubs:
        return replace(base, diagnostics=info)
    hubs, start_cover = _choose_hubs(take, hubs, weights, duration[suitable], p,
                                     None if report is None else report.setdefault("greedy", []))
    end_cover = _coverage(hubs, drop, p.radius).any(axis=0)
    combined = start_cover & end_cover
    info["candidate_order_coverage"] = float(combined.mean())
    info["candidate_value_coverage"] = float(weights[combined].sum() / (weights.sum() or 1))
    distance = distances_between(np.asarray(spokes).reshape(-1, 1, 2), np.asarray(hubs)[None, :])
    parents = distance.argmin(axis=1)
    pairs = [(a, b) for a, b in combinations(range(len(hubs)), 2)
             if (length := haversine(hubs[a], hubs[b])) <= p.corridor_factor * hi
             and 60 * length / speed + p.corridor_transfer <= p.corridor_limit]
    cover = _coverage(spokes, take, p.radius) & _coverage(spokes, drop, p.radius)
    problem = DeploymentProblem(len(hubs), parents, pairs, cover, weights, int(len(take) / ratio), p)
    with threadpool_limits(limits=1):
        result = minimize(problem, NSGA2(pop_size=p.population, crossover=SBX(eta=15, prob=.9),
                                        mutation=PM(eta=20, prob=.1), eliminate_duplicates=True),
                          ("n_gen", p.generations), seed=p.seed)
    objectives = np.atleast_2d(result.F)
    deployed = problem.decode(result.X)
    info["pareto_solutions"] = len(objectives)
    examples = {"A": objectives[:, 0].argmin(), "B": objectives[:, 1].argmin(), "C": compromise(objectives)}
    info["alternatives"] = {label: objectives[index].tolist() for label, index in examples.items()}
    info["alternative_sites"] = {label: [int(mask[index].sum()) for mask in deployed]
                                 for label, index in examples.items()}
    sites = [dict(id=f"H{i+1}", role="Hub", location=point, active=False)
             for i, point in enumerate(hubs)]
    sites.extend(dict(id=f"S{i+1}", role="Spoke", location=point, active=False,
                      assigned_hub=f"H{parents[i]+1}", isolated=bool(distance[i, parents[i]] > p.radius))
                 for i, point in enumerate(spokes))
    selection = np.random.default_rng(42).choice(len(orders), min(4, len(orders)), replace=False)
    initial = tuple(orders[i].pickup for i in selection)
    base = replace(base, candidates=tuple(sites), diagnostics=info, rider_starts=initial if len(initial) == 4 else ())

    def option(index):
        active_h, active_s, active_e = (arr[index] for arr in deployed)
        return {"hubs": tuple(map(bool, active_h)), "spokes": tuple(map(bool, active_s)),
                "corridors": tuple(pair for pair, active in zip(pairs, active_e) if active),
                "objectives": objectives[index].tolist()}

    chosen = option(examples["B"])
    if report is not None:
        unique = {}
        labels = {}
        for index in range(len(objectives)):
            entry = option(index)
            key = (entry["hubs"], entry["spokes"], entry["corridors"])
            labels[index] = unique.setdefault(key, (len(unique)+1, entry))[0]
        report["options"] = {identifier: entry for identifier, entry in unique.values()}
        report["named"] = {label: labels[index] for label, index in examples.items()}
    return select_deployment(base, chosen, selection="B")


def select_deployment(network, option, *, selection=None):
    hubs = [s["location"] for s in network.candidates if s["role"] == "Hub"]
    spokes = [s for s in network.candidates if s["role"] == "Spoke"]
    parents = [int(s["assigned_hub"][1:])-1 for s in spokes]
    enabled = option["corridors"]
    info = {**network.diagnostics, "deployment_objectives": option["objectives"],
            "hub_corridors": [dict(id=f"H{a+1}-H{b+1}", start=hubs[a], end=hubs[b],
                                   km=haversine(hubs[a], hubs[b])) for a, b in enabled]}
    if selection is not None:
        info["active_deployment"] = selection
    sites = tuple({**site, "active": value} for site, value in zip(network.candidates, (*option["hubs"], *option["spokes"])))
    routes = runtime_routes(hubs, [s["location"] for s in spokes], parents, option["hubs"], option["spokes"],
                            enabled, max_km=network.rules.leg_max)
    return replace(network, candidates=sites, routes=tuple(routes), diagnostics=info)


def runtime_routes(hubs, spokes, parents, active_h, active_s, corridors, *, max_km=10.):
    paths = {(i, i): (0., ()) for i, active in enumerate(active_h) if active}
    for a, b in corridors:
        length = haversine(hubs[a], hubs[b])
        paths[a, b], paths[b, a] = (length, (b,)), (length, (a,))
    for k in range(len(hubs)):
        for a in range(len(hubs)):
            for b in range(len(hubs)):
                if (a, k) in paths and (k, b) in paths:
                    first, second = paths[a, k], paths[k, b]
                    length = first[0] + second[0]
                    if length < paths.get((a, b), (float("inf"), ()))[0]:
                        paths[a, b] = (length, first[1] + second[1])
    for i, spoke in enumerate(spokes):
        if not active_s[i]:
            continue
        parent = parents[i]
        term = haversine(hubs[parent], spoke)
        for h in range(len(hubs)):
            if (h, parent) not in paths:
                continue
            distance, stops = paths[h, parent]
            km = distance + term
            if .000001 <= km <= max_km:
                hub, end = f"H{h+1}", f"S{i+1}"
                yield Route(f"{hub}-{end}", hub, end, hubs[h], spoke, km, 0,
                            via=tuple(hubs[j] for j in stops))
