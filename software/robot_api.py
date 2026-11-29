# robot_api.py
from abc import ABC, abstractmethod

class RobotError(Exception):
    """Robot replied ok=false, or the link is unsafe."""
    def __init__(self, code, msg=""):
        super().__init__(f"{code}: {msg}")
        self.code = code

class Robot(ABC):
    """What every robot (real or simulated) must be able to do.

    Reply dicts always contain "yaw", "steps", "battery_v". Extra fields:
      scan   -> "front" (cm, or None = nothing within 200 cm = open space)
      line   -> "line" [0/1 x5, index 0 = leftmost], "on_line" (bool), "pos" (-1..1 or None)
      walk   -> "done" (ticks taken), "reason" ("done" | "blocked")
      follow -> "done" (ticks taken), "reason" ("done" | "junction" | "dead_end" | "goal" | "blocked"),
                "branches" (only on junction: side branches, ["left"] / ["right"] / both)    """
    @abstractmethod
    def scan(self) -> dict: ...
    @abstractmethod
    def line(self) -> dict: ...
    @abstractmethod
    def walk(self, steps: int) -> dict: ...     # straight drive, no line following
    @abstractmethod
    def follow(self, steps: int) -> dict: ...   # line following, runs on the ESP32
    @abstractmethod
    def turn(self, deg: float) -> dict: ...     # positive = left (CCW)
    @abstractmethod
    def stop(self) -> dict: ...
    @abstractmethod
    def reset(self) -> dict: ...                # zero steps/yaw (new origin)
    @abstractmethod
    def close(self) -> None: ...