from datetime import time

import streamlit as st

from .model import BUSINESS


FIELDS = ("取货纬度", "取货经度", "送达纬度", "送达经度")
ROLES = (("pickup", "取货点"), ("dropoff", "送达点"))
STREET_MAP = "OpenStreetMap 街道底图"


def form_revision():
    state = st.session_state
    return f"{state.map_revision}_{state.get('order_revision', 0)}"


def order_count(revision):
    return st.session_state.get(f"count_{revision}") or 1


def request_point(revision, index, role):
    state = st.session_state
    state.map_target = (revision, index, role)
    state["map_style"] = STREET_MAP


def points_for_map(defaults, revision, count):
    state = st.session_state
    if count == 1:
        prefix = f"point_{state.map_revision}_"
        return [(label, tuple(state.get(prefix + role + str(k), point[k]) for k in range(2)))
                for (role, label), point in zip(ROLES, defaults)]
    points = state.get("multi_points", {})
    return [(f"第 {index+1} 单{label}", points[revision, index, role])
            for index in range(count) for role, label in ROLES if (revision, index, role) in points]


def save_map_point(revision, count, single_role, point):
    state = st.session_state
    if count == 1:
        prefix = f"point_{state.map_revision}_{single_role}"
        state[prefix + "0"], state[prefix + "1"] = point
    else:
        target = state.get("map_target")
        if target and target[0] == revision and target[1] < count:
            state.setdefault("multi_points", {})[target] = point
            state.map_target = None


def order_parameters(key, when=None):
    fields = st.columns(2)
    if when is None:
        when = fields[0].time_input("下单时间", time(12), step=60, key=f"time_{key}")
    labels = {info[0]: business for business, info in BUSINESS.items()}
    name = fields[1].selectbox("业务类型", list(labels), key=f"business_{key}")
    kg = fields[0].number_input("包裹重量 kg", min_value=.01, value=1., step=.1, key=f"kg_{key}")
    price = fields[1].number_input("订单价格（元）", min_value=0., value=None, step=.1, key=f"price_{key}")
    return {"下单时间": when.strftime("%H:%M"), "业务": labels[name], "重量 kg": kg, "价格": price}


def single_order(defaults, revision):
    state = st.session_state
    prefix = f"point_{state.map_revision}_"
    when = st.time_input("下单时间", time(12), step=60, key=f"time_{revision}")
    with st.expander("取送坐标与订单参数"):
        points = []
        for (role, _), labels, fallback, column in zip(
                ROLES, (FIELDS[:2], FIELDS[2:]), defaults, st.columns(2)):
            for k, (label, limit) in enumerate(zip(labels, (90., 180.))):
                key = prefix + role + str(k)
                state.setdefault(key, fallback[k])
                points.append(column.number_input(label, -limit, limit, format="%.7f", key=key))
        item = order_parameters(revision, when)
    return {**item, **dict(zip(FIELDS, points))}


def multiple_orders(count, revision):
    state = st.session_state
    points = state.get("multi_points", {})
    active = state.get("map_target")
    entries = []
    for index in range(count):
        with st.container(border=True):
            st.markdown(f"**第 {index+1} 单**")
            coordinates = []
            for (role, label), column in zip(ROLES, st.columns(2)):
                key = (revision, index, role)
                point = points.get(key)
                with column:
                    st.button(f"开始选{label}", key=f"choose_{revision}_{index}_{role}", width="stretch",
                              type="primary" if key == active else "secondary",
                              on_click=request_point, args=key)
                    st.caption(f"{point[0]:.6f}, {point[1]:.6f}" if point else "未选")
                coordinates.extend(point if point is not None else (None, None))
            with st.expander(f"第 {index+1} 单参数"):
                params = order_parameters(f"{revision}_{index}")
            entries.append({**params, **dict(zip(FIELDS, coordinates))})
    return entries
