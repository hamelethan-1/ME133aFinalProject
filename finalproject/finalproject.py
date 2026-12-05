"""
	Unitree G1 Leg Swinging
    (fixed to be single kinematic chain)

    GOALS BY MAJOR CHECK-IN:
        TODO KEEP EXPERIMENTING WITH PATH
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
from visualization_msgs.msg import Marker, MarkerArray

from utils.TransformHelpers     import *
from .KinematicChain import KinematicChain
from utils.TrajectoryUtils import *



#
#   G1 Joint Names
#
G1NAMES = ['left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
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
        self.jointnames = G1NAMES

        # Determine the indices of the chain's joints in the full list:
        # Origin -> Left Foot       contains the left leg joints
        # Origin -> Right Foot      contains the right leg joints
        def indexlist(start, num): return list(range(start, start+num))
        self.i_p2lf = indexlist(0, 6)
        self.i_p2rf = indexlist(6, 6)
        self.i_p2t = indexlist(12, 3)
        self.i_p2lh = indexlist(12, 10)
        self.i_p2rh = indexlist(12, 3) + indexlist(22, 7)

        # Define a blank (zero) but full size Jacobian
        self.Jblank = np.zeros((3, 29))

        self.chain_p2lf = KinematicChain(self, 'pelvis', 'left_ankle_roll_link', [self.jointnames[i] for i in self.i_p2lf])
        self.chain_p2rf = KinematicChain(self, 'pelvis', 'right_ankle_roll_link', [self.jointnames[i] for i in self.i_p2rf])
        self.chain_p2t = KinematicChain(self, 'pelvis', 'torso_link', [self.jointnames[i] for i in self.i_p2t])
        self.chain_p2lh = KinematicChain(self, 'pelvis', 'left_rubber_hand', [self.jointnames[i] for i in self.i_p2lh])
        self.chain_p2rh = KinematicChain(self, 'pelvis', 'right_rubber_hand', [self.jointnames[i] for i in self.i_p2rh])

        # Set the joint limits from the new KinematicChain code
        # CAN MAYBE USE THESE LATER AS REAL CONSTRAINTS
        self.ql_limit = np.zeros(29)
        self.qu_limit = np.zeros(29)
        self.qdot_limit = np.zeros(29)
        for i in self.i_p2lf:
            self.ql_limit[i] = self.chain_p2lf.chain[i].lower
            self.qu_limit[i] = self.chain_p2lf.chain[i].upper
            self.qdot_limit[i] = self.chain_p2lf.chain[i].vel
        for i in self.i_p2rf:
            self.ql_limit[i] = self.chain_p2rf.chain[i - 6].lower
            self.qu_limit[i] = self.chain_p2rf.chain[i - 6].upper
            self.qdot_limit[i] = self.chain_p2rf.chain[i - 6].vel
        # STILL NEED FOR LEFT AND RIGHT ARMS

        self.qgoals = (self.ql_limit + self.qu_limit) / 2

        # REMOVE THIS FOR NOW
        self.lams = 1.0

        # Start at 0
        self.q0 = np.zeros(29)
        self.qc = self.q0.copy()

        # position of com
        self.pcom, _ = self.find_com(self.q0)

        # initial position / orientation
        (p_p2lf, R_p2lf, Jvbar_p2lf, Jwbar_p2lf) = self.chain_p2lf.fkin(self.qc[self.i_p2lf])
        (p_p2rf, R_p2rf, Jvbar_p2rf, Jwbar_p2rf) = self.chain_p2rf.fkin(self.qc[self.i_p2rf])

        # Combine the p2lf and p2rf chains into lf2rf
        self.p0 = R_p2lf.T @ (p_p2rf - p_p2lf)
        self.R0 = R_p2lf.T @ R_p2rf

        # Fix the position and orientation of the left foot in the world frame
        self.p_w2lf = pxyz(0.0, 0.0, 0.035)
        self.R_w2lf = Reye()

        ## BALL AND GOAL SETUP ###
        # ball stuff
        self.vball = vzero()
        self.g = np.array([0.0, 0.0, -9.81]) # gravity
        self.collision = False
        self.landing = False

        # goal stuff
        self.pnet = np.array([2.0, -0.2, 0.0])
        self.wnet = 1.2 # goal width
        self.hnet = 0.8 # goal height
        self.dnet = 0.04 # goal frame thickness

        # Define pball in world frame
        self.rball = 0.11  # radius of size 5 soccer ball
        self.rfoot = sqrt(0.12**2 + 0.03**2 + 0.03**2) + 0.005  # radius of the foot sphere for collision mechanics (distance from exact center of foot joint to toe)
        self.pball = np.array([0.40, -0.20, self.rball])

        # starting at rest
        self.v0 = vzero()
        # starting with right foot aligned with left foot
        self.a0 = 0.0

        #### SPECIFY TARGETS ####
        # Specify right foot velocity at the time we hit the ball
        self.goalvect = ((self.pnet + [0, 0, self.hnet / 2]) - self.pball) / np.linalg.norm(self.pnet - self.pball)
        self.shotstrength = 5
        self.vgoal = self.shotstrength * self.goalvect
        # Specify right foot orientation (relative to left foot) at the time we hit the ball
        self.agoal = pi / 4
        # Specify position of right foot (relative to left foot) when we hit the ball
        self.pgoal = self.R_w2lf.T @ (self.pball - self.p_w2lf) - (self.rball + self.rfoot) * self.goalvect

        ### TIME OF KICK, GAIN, GAMMA ###
        self.T = 3.0 # period of kick
        self.lam = 10.0 # gain (100 Hz)
        self.gamma = 0.2 # for damped inverse -- can demo this when it's too small and leg gets all shaky

        self.e = np.zeros(6)

        self.qtarget = None
        self.qdottarget = None

        pfoot = pxyz(0.0, 0.0, 0.035) + self.p0  # foot position wrt world frame
        if np.linalg.norm(self.pball - pfoot) <= self.rball + self.rfoot:
            raise ValueError("Move ball position because foot and ball initialize as overlapping")



        ##############################################################
        # Setup the logistics of the node:
        # Add publishers and a TF broadcaster.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose  = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.tfbroad  = TransformBroadcaster(self)

        # added for soccer 
        self.pubscene = self.create_publisher(MarkerArray, '/soccer', 10)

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

     # find_com --> new helper function to compute current com
    def find_com(self, q):
        q = q.copy()

        # count the pelvis mass once
        mp = self.chain_p2lf.basemass
        mpp = self.chain_p2lf.basemass * self.chain_p2lf.basepcom

        # left leg
        mll, mpll, Jll = self.chain_p2lf.com(q[self.i_p2lf])
        # right leg
        mrl, mprl, Jrl = self.chain_p2rf.com(q[self.i_p2rf])
        # midsection (to subtract)
        mm, mpm, Jm = self.chain_p2t.com(q[self.i_p2t])
        #left arm
        mla, mpla, Jla = self.chain_p2lh.com(q[self.i_p2lh])
        # right arm (exclude torso)
        mra, mpra, Jra = self.chain_p2rh.com(q[self.i_p2rh])

        msum = mp + mll + mrl + mla + mra - mm
        mpsum = mpp + mpll + mprl + mpla + mpra - mpm

        J = np.zeros((3, 29))
        J[:, self.i_p2lf] = Jll
        J[:, self.i_p2rf] = Jrl
        J[:, self.i_p2t] = Jm
        J[:, self.i_p2lh] = Jla
        J[:, self.i_p2rh] += Jra
        J[:, self.i_p2t] -= Jm


        return mpsum / msum, J / msum

    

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
        pcom, Jcom = self.find_com(qclast) # PELVIS FRAME

        T = self.T / 3
        t = min (self.t, self.T)

        if (t < T):
            (pd, vd) = spline(t, T, self.p0, self.pgoal, self.v0, 0.0)
            (alpha, alphadot) = goto(t, T, self.a0, self.agoal)

            Rd = self.R0 @ Roty(alpha)
            wd = self.R0 @ ny() * alphadot

            # Calculate individual chains
            (p_p2lf, R_p2lf, Jvbar_p2lf, Jwbar_p2lf) = self.chain_p2lf.fkin(qclast[self.i_p2lf])
            (p_p2rf, R_p2rf, Jvbar_p2rf, Jwbar_p2rf) = self.chain_p2rf.fkin(qclast[self.i_p2rf])
    
            # Expand the Jacobians
            Jv_p2lf = self.Jblank.copy(); Jv_p2lf[:, self.i_p2lf] = Jvbar_p2lf
            Jw_p2lf = self.Jblank.copy(); Jw_p2lf[:, self.i_p2lf] = Jwbar_p2lf
            Jv_p2rf = self.Jblank.copy(); Jv_p2rf[:, self.i_p2rf] = Jvbar_p2rf
            Jw_p2rf = self.Jblank.copy(); Jw_p2rf[:, self.i_p2rf] = Jwbar_p2rf
    
            # Combine the p2lf and p2rf chains into lf2rf
            p_lf2rf = R_p2lf.T @ (p_p2rf - p_p2lf)
            R_lf2rf = R_p2lf.T @ R_p2rf
            Jv_lf2rf = R_p2lf.T @ (Jv_p2rf - Jv_p2lf + crossmat(p_p2rf - p_p2lf) @ Jw_p2lf)
            Jw_lf2rf = R_p2lf.T @ (Jw_p2rf - Jw_p2lf)
    
    
            # Compute the reference velocity
            xdot = np.concatenate((vd, wd)) + self.lam * elast
            J = np.vstack((Jv_lf2rf, Jw_lf2rf))
    
            ### SECONDARY TASK
            # Specify joint goal position (middle of the limits)
            # qdots = self.lams * (self.qgoals - qclast)

            # PRINT COM OVER LEFT FOOT
            p_lf2com = R_p2lf.T @ (pcom - p_p2lf)
            print(p_lf2com[:2])
    
            # Damped inverse
            Jdinv = np.linalg.inv(J.T @ J + self.gamma**2 * np.eye(J.shape[1])) @ J.T
    
            # qcdot = Jdinv @ (xdot - J @ qdots) + qdots
            qcdot = Jdinv @ xdot

            # Numerically integrate
            qc = qclast.copy()
            qc = qclast + qcdot * self.dt

            (p_p2lfc, R_p2lfc, Jvbar_p2lfc, Jwbar_p2lfc) = self.chain_p2lf.fkin(qc[self.i_p2lf])
            (p_p2rfc, R_p2rfc, Jvbar_p2rfc, Jwbar_p2rfc) = self.chain_p2rf.fkin(qc[self.i_p2rf])

            # Compute command Jacobians for the ball code
            Jv_p2lfc = self.Jblank.copy(); Jv_p2lfc[:, self.i_p2lf] = Jvbar_p2lfc
            Jw_p2lfc = self.Jblank.copy(); Jw_p2lfc[:, self.i_p2lf] = Jwbar_p2lfc
            Jv_p2rfc = self.Jblank.copy(); Jv_p2rfc[:, self.i_p2rf] = Jvbar_p2rfc
            Jw_p2rfc = self.Jblank.copy(); Jw_p2rfc[:, self.i_p2rf] = Jwbar_p2rfc
            Jv_lf2rfc = R_p2lfc.T @ (Jv_p2rfc - Jv_p2lfc + crossmat(p_p2rfc - p_p2lfc) @ Jw_p2lfc)
            Jw_lf2rfc = R_p2lfc.T @ (Jw_p2rfc - Jw_p2lfc)
    
            # Convert to left foot frame
            p_lf2rfc = R_p2lfc.T @ (p_p2rfc - p_p2lfc)
            R_lf2rfc = R_p2lfc.T @ R_p2rfc

            # Compute the resulting error
            e = np.concatenate((ep(pd,p_lf2rfc), eR(Rd, R_lf2rfc)))
    
            # Store for the next cycle
            self.qc, self.e = qc, e

            self.qtarget = qc
            Jdinvtarget = np.linalg.inv(Jv_lf2rfc.T @ Jv_lf2rfc + self.gamma**2 * np.eye(Jv_lf2rfc.shape[1])) @ Jv_lf2rfc.T                
            self.qdottarget = Jdinvtarget @ self.vgoal

        # Compute the kick trajectory (and return) in joint space
        elif (t < 2 * T):
            (qc, qcdot) = spline(t - T, T, self.qtarget, self.qtarget, np.zeros(29), self.qdottarget)

        elif (t < 3 * T):
            (qc, qcdot) = spline(t - 2 * T, T, self.qtarget, self.q0, self.qdottarget, np.zeros(29))
    

        #
        #
        # additions for soccer

        else:
            qc = self.q0 # not sure if this right
            qcdot = np.zeros(29) # hold final robot pose

        #
        #

        # Apply forward kinematics to find equivalent task commands
        (p_p2lfc, R_p2lfc, Jvbar_p2lfc, Jwbar_p2lfc) = self.chain_p2lf.fkin(qc[self.i_p2lf])
        (p_p2rfc, R_p2rfc, Jvbar_p2rfc, Jwbar_p2rfc) = self.chain_p2rf.fkin(qc[self.i_p2rf])

        # Compute command Jacobians for the ball code
        Jv_p2lfc = self.Jblank.copy(); Jv_p2lfc[:, self.i_p2lf] = Jvbar_p2lfc
        Jw_p2lfc = self.Jblank.copy(); Jw_p2lfc[:, self.i_p2lf] = Jwbar_p2lfc
        Jv_p2rfc = self.Jblank.copy(); Jv_p2rfc[:, self.i_p2rf] = Jvbar_p2rfc
        Jw_p2rfc = self.Jblank.copy(); Jw_p2rfc[:, self.i_p2rf] = Jwbar_p2rfc
        Jv_lf2rfc = R_p2lfc.T @ (Jv_p2rfc - Jv_p2lfc + crossmat(p_p2rfc - p_p2lfc) @ Jw_p2lfc)
        Jw_lf2rfc = R_p2lfc.T @ (Jw_p2rfc - Jw_p2lfc)

        # Convert to left foot frame
        p_lf2rfc = R_p2lfc.T @ (p_p2rfc - p_p2lfc)
        R_lf2rfc = R_p2lfc.T @ R_p2rfc

        # Compute pelvis position / orientation in the world frame
        R_w2p = self.R_w2lf @ R_p2lfc.T
        p_w2p = self.p_w2lf - R_w2p @ p_p2lfc


        #
        #
        # computed foot motion in world
        pfoot = p_w2p + R_w2p @ p_p2rfc
        self.publishscene(pfoot)
        if t > 2*T:
            vfoot = self.R_w2lf @ Jv_lf2rfc @ qcdot
            wfoot = self.R_w2lf @ Jw_lf2rfc @ qcdot
            self.updateball(pfoot, vfoot, wfoot)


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
            transform=Transform_from_Rp(R_w2p,p_w2p)))

        # Publish the other data in left ankle frame
        # header=Header(stamp=self.now.to_msg(), frame_id='left_ankle_roll_link')
        # self.pubpose.publish(PoseStamped(
        #     header=header,
        #     pose=Pose_from_Rp(Rd,pd)))
        # self.pubtwist.publish(TwistStamped(
        #     header=header,
        #     twist=Twist_from_vw(vd,wd)))
        # self.tfbroad.sendTransform(TransformStamped(
        #     header=header,
        #     child_frame_id='desired',
        #     transform=Transform_from_Rp(Rd,pd)))

    # ball path/velocity update function which defines collision mechanics and velocity transfer and subsequent ball trajectory
    def updateball(self, pfoot, vfoot, wfoot):
        if self.landing:
            return
        
        dt = self.dt

        if not self.collision:
            d = self.pball - pfoot
            distance = np.linalg.norm(d)

            if distance > self.rfoot + self.rball:
                # no contact yet so return
                return
            if distance < 1e-12:
                return
            n = d / distance # direction from foot center to ball center
            # we transfer the velocity of the point of the foot that contacts the ball to the center of the ball
            self.vball = vfoot + np.cross(wfoot, self.rfoot*n)  # this is essentially v_contact = v_foot + w_foot x r where r = vector from foot center to contact point 
            self.collision = True
            dt = 0.0 # start dt
        
        pball = self.pball + dt*self.vball + 0.5*dt**2*self.g

        # stop ball trajectory when it hits the ground (no bouncing/rolling yet)

        if pball[2] <= self.rball and self.vball[2] + dt*self.g[2] <= 0.0:
            h = max(0.0, self.pball[2] - self.rball)
            g = -self.g[2]
            dt = (self.vball[2] + sqrt(self.vball[2]**2 + 2.0*g*h))/g
            pball = self.pball + dt*self.vball + 0.5*dt**2*self.g
            pball[2] = self.rball
            self.vball = vzero()
            self.landing = True
        else:
            self.vball = self.vball + dt*self.g

        self.pball = pball

    def publishscene(self, pfoot):
        markers = MarkerArray()
        
        def marker(id, type, p, scale, color):
            m = Marker()
            m.header = Header(stamp=self.now.to_msg(), frame_id='world')
            m.ns = 'soccer'
            m.id = id
            m.type = type
            m.action = Marker.ADD
            m.pose.position.x = float(p[0])
            m.pose.position.y = float(p[1])
            m.pose.position.z = float(p[2])
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = [float(x) for x in scale]
            m.color.r, m.color.g, m.color.b, m.color.a = color
            markers.markers.append(m)
        marker(0, Marker.SPHERE, self.pball, [2*self.rball]*3, [1.0, 1.0, 1.0, 1.0])
        marker(1, Marker.SPHERE, pfoot, [2*self.rfoot]*3, [0.0, 0.7, 1.0, 0.18])
        
        # goal geometry
        for id, side in [(2, -1.0), (3, 1.0)]:
            p = self.pnet + np.array([0.0, side*(self.wnet + self.dnet)/2, (self.hnet + self.dnet)/2])
            marker(id, Marker.CUBE, p, [self.dnet, self.dnet, self.hnet + self.dnet], [1.0, 1.0, 1.0, 1.0])
        p = self.pnet + np.array([0.0, 0.0, self.hnet + self.dnet/2])
        marker(4, Marker.CUBE, p, [self.dnet, self.wnet + 2*self.dnet, self.dnet], [1.0, 1.0, 1.0, 1.0])
        self.pubscene.publish(markers)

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