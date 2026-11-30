"""Map layers shared by the offline diagram and the street map."""

import altair as alt
import pandas as pd
from pathlib import Path
from streamlit.components.v1 import declare_component


_street_map = declare_component("city_street_map", path=str(Path(__file__).with_name("street_map")))


def street_map(network, sites, paths, endpoints, key):
    left, right, bottom, top = network.bounds
    return _street_map(
        bounds=(network.latlon(left, bottom), network.latlon(right, top)),
        paths=[{"label": f"{name}（{kind}，{length:.2f} km）", "points": points, "corridor": kind == "Hub 走廊"}
               for name, points, length, kind in paths],
        sites=[{"label": f"{role} {name}（{'已启用' if active else '未启用'}）",
                "point": point, "radius": 7 if role == "Hub" else 5,
                "color": ("#a46208" if role == "Hub" else "#08776d") if active else "#98a6b5"}
               for name, (point, role, active) in sites.items()],
        endpoints=[{"label": label, "point": point, "color": "#2460af" if label.endswith("取货点") else "#bd4c24"}
                   for label, point in endpoints],
        key=key,
        default=None,
    )


def map_sites(network, include_candidates):
    sites = {name: (point, role, True) for route in network.routes for name, point, role in
             ((route.hub, route.pickup, "Hub"), (route.spoke, route.dropoff, "Spoke"))}
    for site in network.candidates:
        if site["active"] or include_candidates:
            sites.setdefault(site["id"], (site["location"], site["role"], site["active"]))
    return sites


def map_paths(network, corridors):
    yield from ((route.id, (route.pickup, *route.via, route.dropoff), route.km, "可调度路径")
                for route in network.routes)
    yield from ((c["id"], (c["start"], c["end"]), c["km"], "Hub 走廊") for c in corridors)


def offline_map(network, sites, paths, endpoints):
    left, right, bottom, top = network.bounds
    x_axis = alt.X("x:Q", scale=alt.Scale(domain=[left, right]), title="东西方向（km）")
    y_axis = alt.Y("y:Q", scale=alt.Scale(domain=[bottom, top]), title="南北方向（km）")
    xy = dict(x=x_axis, y=y_axis)
    lines = []
    for path_id, points, length, kind in paths:
        for seq, point in enumerate(points):
            x, y = network.xy(point)
            lines.append({"x": x, "y": y, "路径": path_id, "序号": seq, "类型": kind, "距离（km）": length})
    markers = []
    for label, (point, role, active) in sites.items():
        x, y = network.xy(point)
        markers.append({"x": x, "y": y, "标记": label,
                        "类型": f"已启用 {role}" if active else f"未启用 {role}",
                        "纬度": point[0], "经度": point[1]})
    for label, point in endpoints:
        x, y = network.xy(point)
        kind = "取货点" if label.endswith("取货点") else "目的地"
        markers.append({"x": x, "y": y, "标记": label, "类型": kind, "纬度": point[0], "经度": point[1]})
    points = pd.DataFrame(markers, columns=["x", "y", "标记", "类型", "纬度", "经度"])
    styles = {"已启用 Hub": ("#a46208", "square"), "已启用 Spoke": ("#08776d", "triangle-up"),
              "未启用 Hub": ("#98a6b5", "square"), "未启用 Spoke": ("#c2cad4", "triangle-up"),
              "取货点": ("#2460af", "circle"), "目的地": ("#bd4c24", "diamond")}
    present = set(points["类型"])
    kinds = [kind for kind in styles if kind in present]
    colors, shapes = zip(*(styles[kind] for kind in kinds)) if kinds else ([], [])
    points_chart = alt.Chart(points).mark_point(filled=True, stroke="#fff", strokeWidth=1, size=165).encode(
        **xy, color=alt.Color("类型:N", scale=alt.Scale(domain=kinds, range=colors), title=None),
        shape=alt.Shape("类型:N", scale=alt.Scale(domain=kinds, range=shapes), legend=None),
        tooltip=["标记:N", "类型:N", alt.Tooltip("纬度:Q", format=".6f"), alt.Tooltip("经度:Q", format=".6f")])
    names = alt.Chart(points[points["类型"].str.startswith("已启用")]).mark_text(
        align="left", dx=9, dy=-8, fontSize=11, color="#263e56").encode(**xy, text="标记:N")
    layers = [points_chart, names]
    if lines:
        routes_chart = alt.Chart(alt.Data(values=lines)).mark_line(strokeWidth=2).encode(
            **xy, order="序号:Q", detail=["路径:N", "类型:N"],
            strokeDash=alt.StrokeDash("类型:N", scale=alt.Scale(domain=["可调度路径", "Hub 走廊"],
                                                               range=[[1, 0], [4, 3]]), legend=None),
            color=alt.Color("类型:N", scale=alt.Scale(domain=["可调度路径", "Hub 走廊"],
                                                      range=["#bc2638", "#725296"]), legend=None),
            tooltip=["路径:N", "类型:N", alt.Tooltip("距离（km）:Q", format=".2f")])
        layers.insert(0, routes_chart)
    return alt.layer(*layers).resolve_scale(color="independent").properties(height=435)
