"""
	Placeholder for final project code.
    Based on pirouette and wave demo for now.
"""

import rclpy
import numpy as np

from math import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio                    import Future
from rclpy.node                 import Node
from rclpy.time                 import Duration
from tf2_ros                    import TransformBroadcaster

from geometry_msgs.msg          import TransformStamped
from sensor_msgs.msg            import JointState
from std_msgs.msg               import Header

from utils.TransformHelpers     import *


#
#   G1 Joint Names
#
g1names = ['left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
           'left_knee_joint',
           'left_ankle_pitch_joint', 'left_ankle_roll_joint',
           'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
           'right_knee_joint',
           'right_ankle_pitch_joint', 'right_ankle_roll_joint',
           'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
           'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
           'left_elbow_joint',
           'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint',
           'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shouldern_yaw_joint',
           'right_elbow_joint',
           'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']


#
#   Trajectory Generator Node Class
#
#   This inherits all the standard ROS node stuff, but adds an
#   update() method to be called regularly by an internal timer and a
#   shutdown method to stop the timer.
#
#   Arguments are the node name and a future object (to force a shutdown).
#
class TrajectoryNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future

        ##############################################################
        # INITIALIZE YOUR TRAJECTORY DATA!

        # Define the list of joint names MATCHING THE JOINT NAMES IN THE URDF!
        self.jointnames = g1names


        ##############################################################
        # Setup the logistics of the node:
        # Add publishers and a TF broadcaster.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.tfbroad  = TransformBroadcaster(self)

        # Wait for a connection to happen.  This isn't necessary, but
        # means we don't start until the rest of the system is ready.
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while(not self.count_subscribers('/joint_states')):
            pass

        # Set up the timer to update at 100Hz, with (t=0) occuring in
        # the first update cycle (dt) from now.
        self.dt    = 0.01                       # 100Hz.
        self.t     = -self.dt                   # Seconds since start
        self.now   = self.get_clock().now()     # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1/self.dt))

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()


#     # Update - send a new joint command every time step.
#     def update(self):
#         # Increment time.  We do so explicitly to avoid system jitter.
#         self.t   = self.t   + self.dt
#         self.now = self.now + rclpy.time.Duration(seconds=self.dt)

#         ##############################################################
#         # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.

#         # Compute position/orientation of the pelvis (w.r.t. world).
#         ppelvis = pxyz(0.0, 0.5, 1.5 + 0.5 * np.sin(self.t/2))
#         Rpelvis = Rotz(np.sin(self.t))

#         # Compute the joints.
#         qc    = np.zeros(len(self.jointnames))
#         qcdot = np.zeros(len(self.jointnames))

#         i_relbow = self.jointnames.index('r_arm_elx')

#         qc[i_relbow]    = - pi/2 + pi/8 * sin(2*self.t)
#         qcdot[i_relbow] =          pi/4 * cos(2*self.t)


#         ##############################################################
#         # Finish by publishing the data
#         header=Header(stamp=self.now.to_msg(), frame_id='world')
#         self.pubjoint.publish(JointState(
#             header=header,
#             name=self.jointnames,
#             position=qc.tolist(),
#             velocity=qcdot.tolist()))
#         self.tfbroad.sendTransform(TransformStamped(
#             header=header,
#             child_frame_id='pelvis',
#             transform=Transform_from_Rp(Rpelvis,ppelvis)))


# #
# #  Main Code
# #
# def main(args=None):
#     # Initialize ROS.
#     rclpy.init(args=args)

#     # Create a future object to signal when the node ends.
#     future = Future()

#     # Initialize the trajectory generator node.
#     node = TrajectoryNode('pirouette', future)

#     # Spin, meaning keep running (taking care of the timer callbacks
#     # and message passing), until interrupted or the node is
#     # complete (as signaled by the future object).
#     rclpy.spin_until_future_complete(node, future)

#     # Report the reason for shutting down.
#     if future.done():
#         node.get_logger().info("Stopping: " + future.result())
#     else:
#         node.get_logger().info("Stopping: Interrupted")

#     # Shutdown the node and ROS.
#     node.shutdown()
#     rclpy.shutdown()

# if __name__ == "__main__":
#     main()