"""Shared interface. Teeno members ki marzi ke baghair change na karein."""
from dataclasses import dataclass

Vec3 = tuple[float, float, float]   # (x, y, z), y = height


@dataclass(frozen=True)
class Goal:            # Brain -> Navigator
    agent_id: str
    target: Vec3
    mode: str          # "explore" | "track" | "retreat"


@dataclass(frozen=True)
class Report:          # Brain -> Oracle
    agent_id: str
    estimate: Vec3
