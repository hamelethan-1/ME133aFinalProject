"""
	Unitree G1 Leg Swinging
    (fixed to be single kinematic chain)

    GOALS BY MAJOR CHECk-IN:
        TODO FIGURE OUT IF THIS IS THE CORRECT WAY TO HANDLE THE CHAIN
        TODO KEEP EXPERIMENTING WITH PATH
        TODO BALL TRAJECTORY AND GOAL
        TODO SPECIFY FOOT ORIENTATION AND VELOCITY AT TIME OF STRIKING THE BALL
        TODO ADD COM BALANCING AS SECONDARY TASK

    GOALS BY PRESENTATION:
        TODO ADD JOINT POSITIONS AS TERTIARY TASK
        TODO EXPERIMENT WITH REMOVING JOINTS
        TODO STRIKE THE BALL IN DIFFERENT WAYS
"""

import rclpy
import numpy as np

from math import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio                    import Future
from rclpy.node                 import Node
from rclpy.time                 import Duration
from tf2_ros                    import TransformBroadcaster

from geometry_msgs.msg  import PoseStamped, TwistStamped
from geometry_msgs.msg  import TransformStamped
from sensor_msgs.msg    import JointState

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

        # Start at 0
        self.q0 = np.zeros(29)
        self.qc = self.q0.copy()

        self.T = 4.0 # period of kick
        self.lam = 10.0 # gain (100 Hz)
        self.gamma = 0.1 # for damped inverse -- can demo this when it's too small and leg gets all shaky

        # initial position / orientation
        (pL, RL, _, _) = self.left.fkin(self.qc[:6])
        (pR, RR, _, _) = self.right.fkin(self.qc[6:12])

        # right foot position relative to left foot
        # RR is right foot orientation in pelvis frame
        # RL is left foot position in pelvis frame --> RL.T is pelvis position in left foot frame
        # (pR - pL) is gives vector between right and left foot in pelvis frame
        self.p0 = RL.T @ (pR - pL)
        self.R0 = RL.T @ RR

        # starting at rest
        self.v0 = vzero()
        
        # specify position of right ankle (relative to left foot) when we hit the ball
        self.pgoal = np.array([0.0, -0.2, 0.2])

        # specify right foot velocity at the time we hit the ball
        self.vgoal = np.array([5.0, 0.0, 0.0])

        self.a0 = 0.0
        # specify foot orientation (relative to left foot) at the time we hit the ball
        self.agoal = pi / 4

        self.e = np.zeros(6)


        ##############################################################
        # Setup the logistics of the node:
        # Add publishers and a TF broadcaster.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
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

        qclast, elast = self.qc.copy(), self.e.copy()

        T = self.T / 2
        t = self.t % self.T

        # stop after 1 period
        if self.t > self.T:
            self.future.set_result("Trajectory has ended")
            return

        # 2 phases: Kick, Return
        # Phase 1: Swing back to prep to hit ball
        if (t < T):
            (pd, vd) = spline(t, T, self.p0, self.pgoal, self.v0, self.vgoal)
            (alpha, alphadot) = goto(t, T, self.a0, self.agoal)

        # Phase 2: Return to start position
        elif (t < self.T):
            (pd, vd) = spline(t - T, T, self.pgoal, self.p0, self.vgoal, self.v0)
            (alpha, alphadot) = goto(t - T, T, self.agoal, self.a0)

        Rd = self.R0 @ Roty(alpha)
        wd = self.R0 @ ny() * alphadot
        
        (_, _, Jv, Jw) = self.right.fkin(qclast[6:12])

        # Rotate Jacobians into left foot frame
        (pL, RL, _, _) = self.left.fkin(qclast[:6])
        Jv = RL.T @ Jv
        Jw = RL.T @ Jw

        # Compute the reference velocity
        xdot = np.concatenate((vd, wd)) + self.lam * elast
        J = np.vstack((Jv, Jw))

        qcdot = np.zeros(29)
        Jdinv = np.linalg.inv(J.T @ J + self.gamma**2 * np.eye(J.shape[1])) @ J.T
        qcdot[6:12] = Jdinv @ xdot

        # Numerically integrate
        qc = qclast.copy()
        qc = qclast + qcdot * self.dt

        # Apply forward kinematics to find equivalent task commands
        (pL, RL, _, _) = self.left.fkin(qc[:6])
        (pR, RR, _, _) = self.right.fkin(qc[6:12])
        # convert from pelvis frame to left foot frame
        pc = RL.T @ (pR - pL)
        Rc = RL.T @ RR

        # compute pelvis position / orientation
        ppelvis = pxyz(0.0, 0.0, 0.035) - RL.T @ pL
        Rpelvis = RL.T

        # Compute the resulting error
        e = np.concatenate((ep(pd,pc), eR(Rd, Rc)))

        # Store for the next cycle
        self.qc, self.e = qc, e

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

        # Publish the other data in left ankle frame
        header=Header(stamp=self.now.to_msg(), frame_id='left_ankle_roll_link')
        self.pubpose.publish(PoseStamped(
            header=header,
            pose=Pose_from_Rp(Rd,pd)))
        self.pubtwist.publish(TwistStamped(
            header=header,
            twist=Twist_from_vw(vd,wd)))
        self.tfbroad.sendTransform(TransformStamped(
            header=header,
            child_frame_id='desired',
            transform=Transform_from_Rp(Rd,pd)))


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