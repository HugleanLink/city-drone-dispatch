from dataclasses import dataclass


@dataclass(frozen=True)
class OrderValues:
    health: float = 3.
    high: float = 2.
    standard: float = 1.
    low: float = .5
    group_meal: float = 0.


@dataclass(frozen=True)
class Facility:
    investment: int
    years: int
    monthly_rent: float
    area: float
    maintenance: float
    insurance: float
    annual_salary: float
    personnel: float

    @property
    def total(self):
        return self.investment + self.years * (
            12 * self.monthly_rent * self.area + self.maintenance + self.insurance + self.annual_salary * self.personnel
        )


HUB_FACILITY = Facility(250_000, 5, 180, 50, 24_000, 15_000, 120_000, .5)
SPOKE_FACILITY = Facility(60_000, 5, 120, 20, 8_000, 5_000, 96_000, .3)


@dataclass(frozen=True)
class PlanningParameters:
    max_hubs: int = 15
    weight: float = 2.
    radius: float = 2.
    wait_max: int = 120
    delivery_max: int = 180
    clean_km: tuple = (.1, 20.)
    target_means: tuple = (1., 6.)
    posterior: float = .5
    quantiles: tuple = (.05, .95)
    grid_step: float = .005
    dbscan_eps: float | None = None
    dbscan_samples: int | None = None
    slow_quantile: float = .9
    slow_bonus: float = .3
    corridor_factor: float = 1.5
    corridor_transfer: int = 15
    corridor_limit: int = 45
    hub_cost: float = HUB_FACILITY.total
    spoke_cost: float = SPOKE_FACILITY.total
    corridor_cost: float = 0.
    air_order_cost: float = 2.8
    ground_order_cost: float = 6.5
    population: int = 100
    generations: int = 200
    seed: int = 42
    values: OrderValues = OrderValues()


@dataclass(frozen=True)
class OperatingParameters:
    shift_ends: tuple = (8, 16)
    speed: float = 65.
    mission_km: float = 20.
    preparation: int = 8
    pickup: int = 1
    hub_handoff: int = 1
    launch: int = 2
    unload: int = 2
    spoke_handoff: int = 1
    turnaround: int = 3
    rider_minute: float = .20
    flight_minute: float = .15
    mission_cost: float = .50
    handoff_cost: float = .50

    @property
    def shift_hours(self):
        return (0, *self.shift_ends, 24)
