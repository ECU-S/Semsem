import time
from robot_factory import make_robot
from robot_api import RobotError

r = make_robot("real")
try: print("1:", r.walk(20))
except RobotError as e: print("1:", e.code)
try: print("2:", r.walk(2))
except RobotError as e: print("2:", e.code)
input("restart mock in Terminal A, then press Enter")
time.sleep(3)
for i in range(4):
    try: print(f"try {i}:", r.walk(2))
    except RobotError as e: print(f"try {i}:", e.code)
    time.sleep(2)
r.close()