"""
	Simple Unitree G1 squatting code:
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
from hw5code.KinematicChain import KinematicChain
from utils.TrajectoryUtils import *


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
           'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint',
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

        self.left = KinematicChain(self, 'pelvis', 'left_ankle_roll_link', g1names[:6])
        self.right = KinematicChain(self, 'pelvis', 'right_ankle_roll_link', g1names[6:12])

        # Don't want to start trajectory near straight leg singularity, so start with slight
        # bend in knees:
        self.q0 = np.zeros(29)

        self.q0[:6 ] = [-0.15, 0, 0, 0.35, -0.2, 0]
        self.q0[6:12] = self.q0[:6]

        self.qc = self.q0.copy()

        self.squat_depth = 0.4 # depth of squat motion
        self.T = 1.0 # total period of squat down and up
        self.lam = 10.0 # gain

        # pelvis and right foot initial pose in left foot frame

        (pL, RL, _, _) = self.left.fkin(self.qc[:6])
        (pR, RR, _, _) = self.right.fkin(self.qc[6:12])
        self.pP0 = -RL.T @ pL
        self.RP0 = RL.T

        self.pP1 = self.pP0 + pxyz(0, 0, -self.squat_depth)

        self.pR0 = RL.T @ (pR - pL)
        self.RR0 = RL.T @ RR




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


    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t   = self.t   + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        ##############################################################
        # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.

        qclast = self.qc.copy()

        T = self.T / 2
        t = self.t % self.T

        # stop squatting after 4 squats
        if (self.t >= 4 * self.T):
            pd = self.pP0
            vd = vzero()
        
        elif (t < T):
            # squat down
            (pd, vd) = goto(t, T, self.pP0, self.pP1)
        else:
            # stand up
            (pd, vd) = goto(t - T, T, self.pP1, self.pP0)

        Rd = self.RP0
        wd = vzero()


        (pL, RL, JvL, JwL) = self.left.fkin(qclast[:6])
        (pR, RR, JvR, JwR) = self.right.fkin(qclast[6:12])

        # invert to get pelvis relative to left foot

        pc = -RL.T @ pL
        Rc = RL.T

        # form pelvis Jacobian in left foot frame
        Jv = RL.T @ (-JvL - crossmat(pL) @ JwL)
        Jw = -RL.T @ JwL
        J = np.vstack((Jv, Jw))

        # find left leg joint velocities
        errL = np.concatenate((ep(pd, pc), eR(Rd, Rc)))
        xdot_dL = np.concatenate((vd, wd))
        xdot_rL = xdot_dL + self.lam * errL

        qcdotL = np.linalg.pinv(J) @ xdot_rL

        # right foot pose relative to left foot

        pcR = RL.T @ (pR - pL)
        RcR = RL.T @ RR

        # right-foot Jacobian due to left leg and right leg

        JL = np.vstack((RL.T @ (-JvL + crossmat(pR - pL) @ JwL), -RL.T @ JwL))
        JR = np.vstack((RL.T @ JvR, RL.T @ JwR))

        # find right leg joint velocities

        errR = np.concatenate((ep(self.pR0, pcR), eR(self.RR0, RcR)))
        xdot_dR = np.zeros(6)
        xdot_rR = xdot_dR + self.lam * errR

        qcdotR = np.linalg.pinv(JR) @ (xdot_rR - JL @ qcdotL)

        qcdot = np.zeros(len(self.jointnames))
        qcdot[:6] = qcdotL
        qcdot[6:12] = qcdotR

        qc = qclast + self.dt * qcdot

        self.qc = qc.copy()

        (pL, RL, _, _) = self.left.fkin(qc[:6])
        ppelvis = pxyz(0.0, 0.0, 0.035) - RL.T @ pL
        Rpelvis = RL.T




        ##############################################################
        # Finish by publishing the data
        header=Header(stamp=self.now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.jointnames,
            position=qc.tolist(),
            velocity=qcdot.tolist()))
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='pelvis',
            transform=Transform_from_Rp(Rpelvis,ppelvis)))


#
#  Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Create a future object to signal when the node ends.
    future = Future()

    # Initialize the trajectory generator node.
    node = TrajectoryNode('finalproject', future)

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted or the node is
    # complete (as signaled by the future object).
    rclpy.spin_until_future_complete(node, future)

    # Report the reason for shutting down.
    if future.done():
        node.get_logger().info("Stopping: " + future.result())
    else:
        node.get_logger().info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    node.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()