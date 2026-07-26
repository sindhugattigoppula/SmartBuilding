"""
hysteresis.py
Prevents the classic BMS failure mode: the controller flip-flopping a
setpoint every cycle (24 -> 26 -> 24 -> 26 -> ...), which wastes energy
on compressor/heater cycling and never lets the zone settle.

Two independent protections, both configurable:
  1. Dead-band: a proposed change smaller than `threshold_c` is ignored
     entirely (not worth actuating for).
  2. Reversal lock: a proposed change that reverses the direction of the
     PREVIOUS accepted change, within `min_cycles_between_reversal`
     cycles, is blocked and counted as a caught oscillation.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class HysteresisResult:
    heating_c: float
    cooling_c: float
    heating_changed: bool
    cooling_changed: bool
    heating_blocked_reason: Optional[str] = None
    cooling_blocked_reason: Optional[str] = None


class HysteresisFilter:
    def __init__(self, threshold_c: float = 0.5, min_cycles_between_reversal: int = 3):
        self.threshold_c = threshold_c
        self.min_cycles_between_reversal = min_cycles_between_reversal

        self._last_heat: Optional[float] = None
        self._last_cool: Optional[float] = None
        self._last_heat_direction: Optional[str] = None   # "up" / "down"
        self._last_cool_direction: Optional[str] = None
        self._cycles_since_heat_change = 0
        self._cycles_since_cool_change = 0
        self.oscillations_blocked = 0

    def reset(self):
        self.__init__(self.threshold_c, self.min_cycles_between_reversal)

    def _filter_one(self, proposed: float, last: Optional[float], last_direction: Optional[str],
                     cycles_since_change: int, label: str):
        if last is None:
            return proposed, True, last_direction, 0, None  # first value ever — always accept

        delta = proposed - last

        if abs(delta) < self.threshold_c:
            # Too small to matter — hold the previous value, don't even
            # count this as a "cycle since change" tick.
            return last, False, last_direction, cycles_since_change + 1, "change below hysteresis threshold"

        direction = "up" if delta > 0 else "down"

        if (last_direction is not None and direction != last_direction
                and cycles_since_change < self.min_cycles_between_reversal):
            # This is exactly the 24 -> 26 -> 24 flip-flop pattern —
            # reversing direction too soon after the last accepted change.
            self.oscillations_blocked += 1
            return last, False, last_direction, cycles_since_change + 1, (
                f"blocked oscillation: {label} reversed direction after only "
                f"{cycles_since_change} cycle(s) (needs {self.min_cycles_between_reversal})"
            )

        # Accepted.
        return proposed, True, direction, 0, None

    def filter(self, proposed_heating_c: float, proposed_cooling_c: float) -> HysteresisResult:
        heat, h_changed, h_dir, h_cycles, h_reason = self._filter_one(
            proposed_heating_c, self._last_heat, self._last_heat_direction,
            self._cycles_since_heat_change, "heating setpoint")
        cool, c_changed, c_dir, c_cycles, c_reason = self._filter_one(
            proposed_cooling_c, self._last_cool, self._last_cool_direction,
            self._cycles_since_cool_change, "cooling setpoint")

        self._last_heat, self._last_heat_direction, self._cycles_since_heat_change = heat, h_dir, h_cycles
        self._last_cool, self._last_cool_direction, self._cycles_since_cool_change = cool, c_dir, c_cycles

        return HysteresisResult(
            heating_c=heat, cooling_c=cool,
            heating_changed=h_changed, cooling_changed=c_changed,
            heating_blocked_reason=h_reason, cooling_blocked_reason=c_reason,
        )


if __name__ == "__main__":
    # Reproduces the exact oscillation pattern from the spec and confirms
    # it gets caught: cooling proposed as 24, 26, 24, 26, 24 in a row.
    hf = HysteresisFilter(threshold_c=0.5, min_cycles_between_reversal=3)
    proposals = [24, 26, 24, 26, 24]
    for i, cool in enumerate(proposals):
        result = hf.filter(21.0, cool)
        print(f"cycle {i}: proposed cooling={cool} -> applied={result.cooling_c} "
              f"changed={result.cooling_changed} reason={result.cooling_blocked_reason}")
    print("Total oscillations blocked:", hf.oscillations_blocked)