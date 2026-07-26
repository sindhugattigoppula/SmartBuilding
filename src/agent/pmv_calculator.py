"""
pmv_calculator.py
Pure Python ISO 7730 / ASHRAE 55 Fanger Thermal Comfort Calculator (PMV & PPD).

Provides reliable PMV (Predicted Mean Vote) and PPD (Predicted Percentage
Dissatisfied) calculations whenever EnergyPlus IDF doesn't natively output
them, or as a continuous verification fallback.

Standard inputs:
  ta: Zone Air Temperature (°C)
  tr: Mean Radiant Temperature (°C) — defaults to ta if unknown
  rh: Relative Humidity (%)
  vel: Air Velocity (m/s) — default 0.1 m/s for still office air
  met: Metabolic Rate (met) — default 1.1 met (light work/office)
  clo: Clothing Insulation (clo) — default 0.5 (summer) / 1.0 (winter)
"""

import math
from typing import Tuple


def calculate_pmv_ppd(
    ta: float,
    tr: float = None,
    rh: float = 50.0,
    vel: float = 0.1,
    met: float = 1.1,
    clo: float = 0.7,
    wme: float = 0.0,
) -> Tuple[float, float]:
    """
    Calculates PMV [-3.0 to +3.0] and PPD [5.0% to 99.0%] according to ISO 7730.
    Returns (pmv, ppd).
    """
    if tr is None:
        tr = ta

    # Convert units
    fnps = exp_water_vapor_pressure(ta)
    pa = rh * 10.0 * fnps  # Water vapor pressure in Pa

    icl = 0.155 * clo  # Thermal resistance of clothing (m2 K/W)
    m = met * 58.15    # Metabolic rate (W/m2)
    w = wme * 58.15    # External work (W/m2)
    mw = m - w         # Internal heat production

    # Clothing surface area factor
    if icl <= 0.078:
        fcl = 1.0 + 1.29 * icl
    else:
        fcl = 1.05 + 0.645 * icl

    hcf = 12.1 * math.sqrt(vel)
    taa = ta + 273.15
    tra = tr + 273.15

    # Surface temperature of clothing iteration
    tcla = taa + (35.5 - ta) / (3.5 * (icl + 0.1))
    p1 = icl * fcl
    p2 = p1 * 3.96
    p3 = p1 * 100.0
    p4 = p1 * taa
    p5 = 308.7 - 0.028 * mw + p2 * math.pow(tra / 100.0, 4)

    xn = tcla / 100.0
    hc = hcf
    eps = 0.00015

    n = 0
    while n < 150:
        xf = xn
        hcn = 2.38 * math.pow(abs(100.0 * xf - taa), 0.25)
        if hcf > hcn:
            hc = hcf
        else:
            hc = hcn
        xn = (p5 + p4 * hc - p2 * math.pow(xf, 4)) / (100.0 + p3 * hc)
        if abs(xn - xf) < eps:
            break
        n += 1

    tcl = 100.0 * xn - 273.15

    # Heat loss components
    hl1 = 3.05 * 0.001 * (5733.0 - 6.99 * mw - pa)
    if mw > 58.15:
        hl2 = 0.42 * (mw - 58.15)
    else:
        hl2 = 0.0
    hl3 = 1.7 * 0.00001 * m * (5867.0 - pa)
    hl4 = 0.0014 * m * (34.0 - ta)
    hl5 = 3.96 * fcl * (math.pow(xn, 4) - math.pow(tra / 100.0, 4))
    hl6 = fcl * hc * (tcl - ta)

    # Thermal sensation index (PMV)
    ts = 0.303 * math.exp(-0.036 * m) + 0.028
    pmv = ts * (mw - hl1 - hl2 - hl3 - hl4 - hl5 - hl6)

    # Bound PMV between -3.0 and +3.0
    pmv = max(-3.0, min(3.0, round(pmv, 3)))

    # Calculate PPD from PMV
    ppd = 100.0 - 95.0 * math.exp(-0.03353 * math.pow(pmv, 4) - 0.2179 * math.pow(pmv, 2))
    ppd = max(5.0, min(99.0, round(ppd, 1)))

    return pmv, ppd


def exp_water_vapor_pressure(ta: float) -> float:
    """Saturated water vapor pressure in kPa at temperature ta (°C)."""
    return math.exp(16.6536 - 4030.18 / (ta + 235.0))


if __name__ == "__main__":
    # Smoke test against standard ISO 7730 comfortable office condition
    pmv, ppd = calculate_pmv_ppd(ta=23.0, tr=23.0, rh=50.0, vel=0.1, met=1.1, clo=0.7)
    print(f"ISO 7730 Standard Test (23°C, 50% RH): PMV = {pmv}, PPD = {ppd}%")
    assert -0.5 <= pmv <= 0.5, "Standard test condition should be within comfort band"
    print("PMV Calculator Verification SUCCESSful!")
