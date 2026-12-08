"""
	Final Project - Henry and Ethan
    Penalty-kick taking G1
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
        self.ql_limit = np.zeros(29)
        self.qu_limit = np.zeros(29)
        self.qdot_limit = np.zeros(29)
        for chain, idx in [(self.chain_p2lf, self.i_p2lf), (self.chain_p2rf, self.i_p2rf), (self.chain_p2lh, self.i_p2lh), (self.chain_p2rh, self.i_p2rh)]:
            for k, i in enumerate(idx):
                self.ql_limit[i] = chain.chain[k].lower
                self.qu_limit[i] = chain.chain[k].upper
                self.qdot_limit[i] = chain.chain[k].vel

        # Start at 0
        self.q0 = np.zeros(29)
        self.qc = self.q0.copy()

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
        self.pnet = np.array([3.0, -0.2, 0.0])
        self.wnet = 1.5 # goal width
        self.hnet = 0.75 # goal height
        self.dnet = 0.04 # goal frame thickness

        # Define pball in world frame
        self.rball = 0.11  # radius of size 5 soccer ball
        self.rfoot = sqrt(0.12**2 + 0.03**2 + 0.03**2) + 0.005  # radius of the foot sphere for collision mechanics (distance from exact center of foot joint to toe)
        self.pball = np.array([0.25, -0.3, self.rball])

        # starting at rest
        self.v0 = vzero()
        # starting with right foot aligned with left foot
        self.a0 = 0.0

        #### SPECIFY TARGETS ####
        # Define desired point of ball crossing the goal line
        self.goal_center_offset = 0.0  # sideways offset from goal centerline
        self.goal_height = 0.6 # vertical height 
        # Define goal foot velocity
        self.vgoal = self.get_vgoal(self.goal_center_offset, self.goal_height)
        self.goalvect = self.vgoal / np.linalg.norm(self.vgoal)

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


        #### COM BALANCING SECONDARY TASK
        self.lams = 20.0     # want to converge quickly to balancing
        self.p_lf2com_goal = np.array([0.0, 0.0])    # keep COM directly over the left foot (don't care about z)
        self.gammas = 0.1

        ### Joint mid-range tertiary task
        self.qmid = (self.ql_limit + self.qu_limit ) / 2
        self.lamt = 0.0 # leave out for now
        self.gammat = 0.1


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

    
    # helper function to compute required kick velocity for different targets in goal
    def get_vgoal(self, goal_c_o, goal_h):
        # set bounds to keep ball under crossbar and within posts (can remove this if we want)
        if abs(goal_c_o) > self.wnet / 2 - self.rball:
            raise ValueError("Ball must go in-between the posts")
        if not self.rball <= goal_h <= self.hnet - self.rball:
            raise ValueError("Ball must go below the crossbar")

        g = -self.g[2]
        ptarget = self.pnet + np.array([0.0, goal_c_o, goal_h])
        d = ptarget - self.pball
        if d[2] <= 0.0:
            raise ValueError("The target must be above initial ball center for arc-ed shot")

        # We want the apex of the ball trajectory to be the point at which the ball
        # crosses the goal line:
        # Thus, at apex, vz(tgoal) = 0 --> vz0 = g*tgoal --> d[2] = 0.5*g*tgoal^2 --> TOF and v
        tgoal = sqrt(2.0 * d[2] / g)
        vball = np.array([d[0] / tgoal, d[1] / tgoal, g*tgoal])
        return self.R_w2lf.T @ vball # return w frame velocity converted into lf frame



    # helper function for computing fkin for right foot in left foot frame
    def fkin_lf2rf(self, q):
        # Calculate individual chains
        (p_p2lf, R_p2lf, Jvbar_p2lf, Jwbar_p2lf) = self.chain_p2lf.fkin(q[self.i_p2lf])
        (p_p2rf, R_p2rf, Jvbar_p2rf, Jwbar_p2rf) = self.chain_p2rf.fkin(q[self.i_p2rf])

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

        return p_lf2rf, R_lf2rf, Jv_lf2rf, Jw_lf2rf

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
        J[:, self.i_p2lh] = Jla
        J[:, self.i_p2rh] += Jra
        J[:, self.i_p2t] -= Jm


        return mpsum / msum, J / msum
 
    # DON'T ALLOW JOINT VALUES TO EXCEED POSITION OR VELOCITY LIMITS (as specified in the urdf)
    def clip_joints(self, q=None, qdot=None):
        if q is not None:
            qclipped = np.clip(q, self.ql_limit, self.qu_limit)
            return qclipped
        if qdot is not None:
            qdotclipped = np.clip(qdot, -1 * self.qdot_limit, self.qdot_limit)
            return qdotclipped
        return None

    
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

        T = self.T / 3
        t = min (self.t, self.T)

        # SPECIFY "INJURIES" (i.e. joints to not use)
        # # Dont use left hip
        # dont_use = [G1NAMES.index('left_hip_pitch_joint'), G1NAMES.index('left_hip_roll_joint'), G1NAMES.index('left_hip_yaw_joint')]
        # # Dont use right hip (probs isnt gonna work)
        # dont_use = [G1NAMES.index('right_hip_pitch_joint'), G1NAMES.index('right_hip_roll_joint'), G1NAMES.index('right_hip_yaw_joint')]
        # # Dont use right knee
        # dont_use = [G1NAMES.index('right_knee_joint')]
        dont_use = []

        if (t < T):
            (pd, vd) = spline(t, T, self.p0, self.pgoal, self.v0, 0.0)
            (alpha, alphadot) = goto(t, T, self.a0, self.agoal)
            Rd = self.R0 @ Roty(alpha)
            wd = self.R0 @ ny() * alphadot
        # Compute the kick trajectory (and return) in joint space
        elif (t < 2 * T):
            (qd, qddot) = spline(t - T, T, self.qtarget, self.qtarget, np.zeros(29), self.qdottarget)
            (pd, Rd, Jvd, Jwd) = self.fkin_lf2rf(qd)
            vd = Jvd @ qddot
            wd = Jwd @ qddot
        elif (t < 3 * T):
            (qd, qddot) = spline(t - 2 * T, T, self.qtarget, self.q0, self.qdottarget, np.zeros(29))
            (pd, Rd, Jvd, Jwd) = self.fkin_lf2rf(qd)
            vd = Jvd @ qddot
            wd = Jwd @ qddot
        else:
            pd, Rd = self.p0, self.R0
            vd, wd = vzero(), vzero()
            

        _, _, Jv_lf2rf, Jw_lf2rf = self.fkin_lf2rf(qclast)    
            
        # Compute the reference velocity
        xdot = np.concatenate((vd, wd)) + self.lam * elast
        J = np.vstack((Jv_lf2rf, Jw_lf2rf))
        J[:, dont_use] = 0

        # Damped inverse
        Jdinv = np.linalg.inv(J.T @ J + self.gamma**2 * np.eye(J.shape[1])) @ J.T

        ### TERTIARY TASK (joint mid-range)
        qdott = self.lamt * (self.qmid - qclast)
        Jdinvt = np.linalg.inv(J.T @ J + self.gammat**2 * np.eye(J.shape[1])) @ J.T

        # SECONDARY TASK (COM balancing)
        p_p2com, J_p2com = self.find_com(qclast)
        # rotate into left foot frame
        # copy the logic from the fkin_lf2rf helper (just with pcom as our tip)
        (p_p2lf, R_p2lf, Jvbar_p2lf, Jwbar_p2lf) = self.chain_p2lf.fkin(qclast[self.i_p2lf])
        Jv_p2lf = self.Jblank.copy(); Jv_p2lf[:, self.i_p2lf] = Jvbar_p2lf
        Jw_p2lf = self.Jblank.copy(); Jw_p2lf[:, self.i_p2lf] = Jwbar_p2lf
        p_lf2com = R_p2lf.T @ (p_p2com - p_p2lf)

        J_lf2com = R_p2lf.T @ (J_p2com - Jv_p2lf + crossmat(p_p2com - p_p2lf) @ Jw_p2lf)
        # Only care about x, y position
        p_lf2com = p_lf2com[:2]
        J_lf2com = J_lf2com[:2]

        # compute damped inverse for com secondary task
        Jdinvs = np.linalg.inv(J_lf2com.T @ J_lf2com + self.gammas**2 * np.eye(J_lf2com.shape[1])) @ J_lf2com.T

        es = self.p_lf2com_goal - p_lf2com
        qdots = Jdinvs @ (self.lams * es - J_lf2com @ qdott) + qdott
        # store new secondary error for next iteration

        qcdot = Jdinv @ (xdot - J @ qdots) + qdots
        # qcdot = Jdinv @ xdot

        # Clip at the max joint velocities
        qcdot = self.clip_joints(qdot=qcdot)
        
        # Numerically integrate
        qc = qclast + qcdot * self.dt

        # Clip at the max joint positions
        qc = self.clip_joints(q=qc)

        pc_lf2rf, Rc_lf2rf, Jvc_lf2rf, Jwc_lf2rf = self.fkin_lf2rf(qc)

        # Compute the resulting error
        e = np.concatenate((ep(pd,pc_lf2rf), eR(Rd, Rc_lf2rf)))

        # Store for the next cycle
        self.qc, self.e = qc, e

        # the last command joint configuration becomes our target
        if t < T:
            self.qtarget = qc
            Jv_target = Jvc_lf2rf.copy()
            Jv_target[:, dont_use] = 0
            Jdinvtarget = np.linalg.inv(Jv_target.T @ Jv_target + self.gamma**2 * np.eye(Jv_target.shape[1])) @ Jv_target.T                
            self.qdottarget = Jdinvtarget @ self.vgoal


        # Compute pelvis position / orientation in the world frame
        (pc_p2lf, Rc_p2lf, _, _) = self.chain_p2lf.fkin(qc[self.i_p2lf])
        R_w2p = self.R_w2lf @ Rc_p2lf.T
        p_w2p = self.p_w2lf - R_w2p @ pc_p2lf


        #
        #
        # computed foot motion in world
        pfoot = self.p_w2lf + self.R_w2lf @ pc_lf2rf
        self.publishscene(pfoot)
        if t > 2*T:
            vfoot = self.R_w2lf @ Jvc_lf2rf @ qcdot
            wfoot = self.R_w2lf @ Jwc_lf2rf @ qcdot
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
           
            self.vball = vfoot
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