# sim_robot.py -- in-process fake robot: same world and replies as mock_robot.py, no network
import random
from types import SimpleNamespace
import mock_robot as mock
from robot_api import Robot, RobotError

class SimRobot(Robot):
    def __init__(self, seed=None, battery=8.2, book=True, fail=0.0):
        if seed is not None:
            random.seed(seed)
        args = SimpleNamespace(fail=fail, step_time=0.0, battery=battery, no_book=not book)
        self.world = mock.World(args)
        self.battery0 = battery

    def _state(self):
        return mock.ok_reply(self.world, {})

    def _call(self, cmd, **kw):
        try:
            body = mock.dispatch(self.world, {"cmd": cmd, **kw})
        except mock.ProtoError as e:
            raise RobotError(e.code, e.msg)
        return mock.ok_reply(self.world, body)

    def scan(self):        return self._call("scan")
    def line(self):        return self._call("line")
    def walk(self, steps): return self._call("walk", n=steps)
    def follow(self, steps): return self._call("follow", n=steps)
    def turn(self, deg):   return self._call("turn", deg=deg)
    def stop(self):        return self._call("stop")
    def reset(self):
        self.world.batt = self.battery0      # sim: fresh pack each episode (real reset can't do this)
        return self._call("reset")
    def close(self):       pass