from dataclasses import dataclass

TZ = "Europe/Berlin"
SERIES = dict(price=4169, solar=4068, wind_onshore=4067, wind_offshore=1225,
              load=410, fc_wind_onshore=123, fc_wind_offshore=3791, fc_solar=125)


@dataclass(frozen=True)
class BatteryParams:
    power: float = 1.0
    energy: float = 2.0
    efficiency: float = 0.88
    cycles: float = 1.0
    initial: float = 0.5

    def __post_init__(self):
        if not (self.power > 0 and self.energy > 0 and 0 < self.efficiency <= 1
                and self.cycles >= 0 and 0 <= self.initial <= 1):
            raise ValueError("Invalid battery parameters")
