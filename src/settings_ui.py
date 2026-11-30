import streamlit as st

from .operations import staff_estimate
from .parameters import HUB_FACILITY, SPOKE_FACILITY, Facility, OperatingParameters, OrderValues, PlanningParameters


def planning_controls():
    with st.sidebar.expander("建网参数"):
        base = dict(
            max_hubs=st.number_input("贪心 Hub 数量上限", 1, 50, 15),
            radius=st.number_input("两端直线接驳半径 km", min_value=.1, value=PlanningParameters.radius, step=.1),
            weight=st.number_input("无人机最大载重 kg", min_value=.1, value=2., step=.1),
            slow_bonus=st.number_input("高耗时加成系数", min_value=0., value=.3, step=.05),
        )
        st.markdown("**订单价值分**")
        values = OrderValues(**{
            name: st.number_input(label, min_value=0., value=getattr(OrderValues(), name), step=.1)
            for name, label in (("health", "医药健康"), ("high", "高价格档"), ("standard", "基准档"),
                                ("low", "低价格档"), ("group_meal", "拼好饭"))
        })
        st.markdown("**部署成本**")
        detailed = st.checkbox("按站点成本明细计算")
        if detailed:
            hub_cost = facility_controls("Hub", HUB_FACILITY)
            spoke_cost = facility_controls("Spoke", SPOKE_FACILITY)
        else:
            hub_cost = st.number_input("每个 Hub 设施成本 元", min_value=0., value=HUB_FACILITY.total, step=1000.)
            spoke_cost = st.number_input("每个 Spoke 设施成本 元", min_value=0., value=SPOKE_FACILITY.total, step=1000.)
        air_cost = st.number_input("单票空运成本 元", min_value=0., value=2.8, step=.1)
        ground_cost = st.number_input("单票可替代地面成本 元", min_value=0., value=6.5, step=.1)
    with st.sidebar.expander("建网高级参数"):
        st.markdown("**清洗与适飞筛选**")
        wait_max = st.number_input("支付至取货上限 分钟", 1, 1440, 120)
        delivery_max = st.number_input("取货至送达上限 分钟", 1, 1440, 180)
        clean = st.slider("清洗时的取送距离 km", .0, 50., (.1, 20.), .1)
        target = st.slider("目标 GMM 分量均值范围 km", .0, 25., (1., 6.), .1)
        posterior = st.slider("目标分量合计后验门槛", .05, .99, .5, .01)
        quantiles = st.slider("适飞距离下限与上限分位点 %", 0, 100, (5, 95), 1)
        st.markdown("**候选站与覆盖**")
        grid = st.number_input("网格经纬度步长 °", .001, .05, .005, .001, format="%.3f")
        manual = st.checkbox("手动设置 DBSCAN")
        eps = st.number_input("DBSCAN 邻域半径 m", 1, 10000, 100) if manual else None
        samples = st.number_input("DBSCAN 最小样本数", 1, 100_000, 3) if manual else None
        slow = st.slider("高耗时判定分位点 %", 50, 99, 90)
        corridor_factor = st.number_input("Hub 间走廊距离上限倍数", .1, 15., 1.5, .1)
        corridor_transfer = st.number_input("走廊估算接驳时长 分钟", 0, 180, 15)
        corridor_limit = st.number_input("走廊估算总时限 分钟", 1, 360, 45)
        corridor_cost = st.number_input("每条走廊成本 元", min_value=0., value=0., step=100.)
        st.markdown("**部署 NSGA-II**")
        population = st.number_input("部署种群规模", 2, 300, 100)
        generations = st.number_input("部署最多代数", 1, 500, 200)
        seed = st.number_input("部署随机种子", 0, 2**31-1, 42)
    return PlanningParameters(
        **base, values=values, hub_cost=hub_cost, spoke_cost=spoke_cost, air_order_cost=air_cost,
        ground_order_cost=ground_cost, wait_max=wait_max, delivery_max=delivery_max, clean_km=clean,
        target_means=target, posterior=posterior, quantiles=tuple(q/100 for q in quantiles),
        grid_step=grid, dbscan_eps=eps, dbscan_samples=samples, slow_quantile=slow/100,
        corridor_factor=corridor_factor, corridor_transfer=corridor_transfer, corridor_limit=corridor_limit,
        corridor_cost=corridor_cost, population=population, generations=generations, seed=seed,
    )


def facility_controls(name, defaults):
    fields = (("investment", "一次性投入 元"), ("years", "租期 年"), ("monthly_rent", "每平方米月租 元"),
              ("area", "面积 平方米"), ("maintenance", "年维护 元"), ("insurance", "年保险 元"),
              ("annual_salary", "人均年薪 元"), ("personnel", "配置人员"))
    values = {field: st.number_input(f"{name} {label}", min_value=0., value=float(getattr(defaults, field)),
                                     key=f"facility_{name}_{field}") for field, label in fields}
    return Facility(**values).total


def operating_controls():
    with st.sidebar.expander("估时与调度高级参数"):
        st.markdown("**班次与运力**")
        ends = st.slider("第一、第二班结束时刻", 1, 23, (8, 16))
        roster = st.container()
        st.markdown("**飞行与作业时间**")
        speed = st.number_input("无人机速度 km/h", 1., 250., 65.)
        mission = st.number_input("无人机往返航程上限 km", .1, 100., 20.)
        times = {key: st.number_input(f"{label} 分钟", minimum, 120, default)
                 for key, label, minimum, default in (
            ("preparation", "订单备货", 0, 8), ("pickup", "商家取货交接", 1, 1),
            ("hub_handoff", "Hub 交接", 0, 1), ("launch", "装载与起飞准备", 0, 2),
            ("unload", "降落与卸载", 0, 2), ("spoke_handoff", "Spoke 交接", 1, 1),
            ("turnaround", "返航后周转", 0, 3))}
        st.markdown("**配送运行成本**")
        costs = {key: st.number_input(label, min_value=0., value=default, step=.05)
                 for key, label, default in (
            ("rider_minute", "骑手占用 元/分钟", .20), ("flight_minute", "无人机飞行 元/分钟", .15),
            ("mission_cost", "无人机固定周转 元/次", .50), ("handoff_cost", "空地额外交接 元/单", .50))}
    return OperatingParameters(shift_ends=ends, speed=speed, mission_km=mission, **times, **costs), roster


def fleet_controls(container, network, profile, operating, revision):
    with container:
        if operating.shift_ends[0] >= operating.shift_ends[1]:
            st.warning("两个班次分界时刻需要不同。")
            return None, None
        hours = operating.shift_hours
        starts = zip(hours, hours[1:], staff_estimate(profile, hours))
        riders = tuple(st.number_input(f"{start:02d}:00–{end:02d}:00 骑手数", min_value=0, value=count, step=1,
                                       key=f"riders_{revision}_{start}_{end}")
                       for start, end, count in starts)
        hubs = sorted({s["id"] for s in network.candidates if s["active"] and s["role"] == "Hub"}
                      | {route.hub for route in network.routes})
        fleet = {hub: st.number_input(f"{hub} 无人机数", 0, 100, 5, key=f"fleet_{revision}_{hub}") for hub in hubs}
    return riders, fleet
