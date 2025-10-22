
import glob
import os
import sys
import time
import carla

_HOST_ = '127.0.0.1'
_PORT_ = 2000
_SLEEP_TIME_ = 1


def main():
    client = carla.Client(_HOST_, _PORT_)
    client.set_timeout(2.0)
    world = client.get_world()
    t = world.get_spectator().get_transform()
    # coordinate_str = "(x,y) = ({},{})".format(t.location.x, t.location.y)
    coordinate_str = f"({t.location.x:0.2f},{t.location.y:0.2f},{t.location.z:0.2f})"
    rotation_str = f"({t.rotation.pitch:0.2f}, {t.rotation.yaw:0.2f}, {t.rotation.roll:0.2f})"
    print(coordinate_str, rotation_str)



if __name__ == '__main__':
	main()

