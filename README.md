repo for me/cs/ee 133a final project

TODOS: LAST WEEK!
1. vgoal from pball / pgoal
2. be able to 0 joints
3. specify joint limits
 - keep joint positions / velocities within limits
 - dkin, back to ikin
4. COM secondary task (over left foot)


Getting started:

    1. Clone at /home/ubuntu/robotws/src/packages


    2. Rebuild

        colcon build --symlink-install
        source ~/robotws/install/setup.bash


    3. Run with:
        ros2 run finalproject finalproject


Make sure that you have g1_description downloaded before rebuilding


Run wit: ros2 launch finalproject launch_final.py