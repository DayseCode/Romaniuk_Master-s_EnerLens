"""Three test dwellings (S1 old, S2 retrofitted, S3 new) and the measure catalogue."""
from copy import deepcopy
from energy_audit_model import *

CLIM = Climate()
ECO = Economics()


def envelope(wall_u, roof_u, floor_u, win_u, door_u, g):
    return [
        Element("External walls", "wall", 132.0, wall_u),
        Element("Roof / attic floor", "roof", 60.0, roof_u, b=0.9),
        Element("Ground floor", "floor", 60.0, floor_u, b=0.6),
        Element("Windows S", "window", 6.0, win_u, orient="S", g=g),
        Element("Windows N", "window", 4.0, win_u, orient="N", g=g),
        Element("Windows E", "window", 4.0, win_u, orient="E", g=g),
        Element("Windows W", "window", 4.0, win_u, orient="W", g=g),
        Element("Entrance door", "door", 2.0, door_u),
    ]


def appliances_old():
    return [
        Appliance("Refrigerator-freezer (old)", 65, 24, continuous=True),
        Appliance("Wi-Fi router + modem", 12, 24, continuous=True),
        Appliance("TV 40\"", 120, 4, 2.5, switchable=True),
        Appliance("Cable/satellite set-top box", 18, 4, 14.0, switchable=True),
        Appliance("Desktop PC + monitor + speakers", 180, 3, 4.5, switchable=True),
        Appliance("Laptop + charger", 45, 4, 0.6, switchable=True),
        Appliance("Game console", 120, 1, 10.0, switchable=True),
        Appliance("Microwave oven", 1200, 0.25, 2.5, switchable=True),
        Appliance("Washing machine", 450, 1.2, 1.2, switchable=True),
        Appliance("Electric kettle", 2000, 0.4, 0.0),
        Appliance("Hi-fi audio system", 60, 1, 6.0, switchable=True),
        Appliance("Phone chargers (3 pcs)", 15, 4, 1.5, switchable=True),
        Appliance("Vacuum cleaner + misc. small", 800, 0.3, 0.3),
    ]


def appliances_new():
    return [
        Appliance("Refrigerator-freezer (A++)", 25, 24, continuous=True),
        Appliance("Wi-Fi router + modem", 8, 24, continuous=True),
        Appliance("TV 40\"", 55, 4, 0.5, switchable=True),
        Appliance("Streaming box", 5, 4, 0.5, switchable=True),
        Appliance("Laptop + charger", 45, 5, 0.3, switchable=True),
        Appliance("Game console", 90, 1, 0.5, switchable=True),
        Appliance("Microwave oven", 1000, 0.25, 0.8, switchable=True),
        Appliance("Washing machine", 300, 1.2, 0.4, switchable=True),
        Appliance("Dishwasher", 500, 1.0, 0.5, switchable=True),
        Appliance("Electric kettle", 2000, 0.4, 0.0),
        Appliance("Phone chargers (3 pcs)", 15, 4, 0.3, switchable=True),
        Appliance("Vacuum cleaner + misc. small", 800, 0.3, 0.2),
    ]


def case_s1() -> Case:
    b = Building("S1 Old house (1975, uninsulated brick)", 2, 120.0, 2.7,
                 envelope(1.00, 0.70, 0.80, 2.6, 2.5, 0.60), n_air=0.50, dU_tb=0.08)
    return Case(b, HeatingSystem("gas", 0.70, 0.85, 0.95, aux_kwh=266.0),
                DHWSystem("gas", 0.70, loss_frac=0.20),
                [Lamp("Incandescent 60 W", 20, 60.0, 2.5)], appliances_old(), "gas", 450.0)


def case_s2() -> Case:
    b = Building("S2 Retrofitted house (envelope + condensing boiler)", 2, 120.0, 2.7,
                 envelope(0.22, 0.15, 0.40, 1.0, 1.5, 0.50), n_air=0.40, dU_tb=0.05)
    return Case(b, HeatingSystem("gas", 0.80, 0.95, 0.97, aux_kwh=67.0),
                DHWSystem("gas", 0.80, loss_frac=0.10),
                [Lamp("LED 9 W", 20, 9.0, 2.5)], appliances_new(), "gas", 450.0)


def case_s3() -> Case:
    b = Building("S3 New low-energy house (2024, heat pump)", 2, 120.0, 2.7,
                 envelope(0.15, 0.12, 0.18, 0.8, 1.0, 0.50), n_air=0.30, dU_tb=0.03)
    return Case(b, HeatingSystem("electricity", 2.9, 0.95, 0.97, aux_kwh=67.0),
                DHWSystem("electricity", 2.9, loss_frac=0.08),
                [Lamp("LED 9 W", 20, 9.0, 2.5)], appliances_new(), "electricity", 150.0)


# ------------------------------ measures (applied to S1) -----------------------
def _set_u(kinds, u):
    def f(c):
        for e in c.building.elements:
            if e.kind in kinds:
                e.u = u
        return c
    return f


def _windows(c):
    for e in c.building.elements:
        if e.kind == "window":
            e.u, e.g = 1.0, 0.50
    c.building.n_air = min(c.building.n_air, 0.45)
    return c


def _boiler(c):
    c.heating.eta_gen = 0.80
    c.dhw.eta_gen = 0.80
    c.heating.aux_kwh = 67.0
    return c


def _trv(c):
    c.heating.eta_em = 0.95
    return c


def _heatpump(c):
    c.heating.carrier, c.heating.eta_gen, c.heating.aux_kwh = "electricity", 2.9, 67.0
    c.dhw.carrier, c.dhw.eta_gen = "electricity", 2.9
    return c


def _led(c):
    for l in c.lamps:
        l.watts, l.group = 9.0, "LED 9 W"
    return c


def _standby_off(c):
    for a in c.appliances:
        if a.switchable:
            a.p_standby = 0.0
    return c


def measures_s1():
    w, rf, fl = 132.0, 60.0, 60.0
    return {
        "M1 Wall insulation (150 mm)": Measure("M1 Wall insulation (150 mm)", _set_u(("wall",), 0.21), 1200 * w, 30),
        "M2 Attic insulation (250 mm)": Measure("M2 Attic insulation (250 mm)", _set_u(("roof",), 0.15), 700 * rf, 30),
        "M3 Floor insulation": Measure("M3 Floor insulation", _set_u(("floor",), 0.35), 500 * fl, 30),
        "M4 Window replacement": Measure("M4 Window replacement", _windows, 7500 * 18.0, 30),
        "M5 Condensing boiler": Measure("M5 Condensing boiler", _boiler, 55000.0, 15),
        "M9 Air-source heat pump (heating + DHW)": Measure("M9 Air-source heat pump (heating + DHW)", _heatpump, 250000.0, 15),
        "M6 Thermostatic valves + balancing": Measure("M6 Thermostatic valves + balancing", _trv, 15000.0, 15),
        "M7 LED lighting": Measure("M7 LED lighting", _led, 20 * 120.0, 15),
        "M8 Standby cut-off (smart strips)": Measure("M8 Standby cut-off (smart strips)", _standby_off, 6 * 450.0, 8),
    }
