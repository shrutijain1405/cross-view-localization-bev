# Third Party
import numpy as np
import torch
from pyquaternion import Quaternion
from copy import deepcopy

# In House
from roboteye.ground_robot import GroundRobot, COB

def q_to_quat(q):
    return Quaternion(w = q[3], x = q[0], y = q[1], z = q[2])

class LocalOdomWrapper:
    def __init__(self, intrinsics):
        self.intrinsics = intrinsics
        self.reset_robot()     
        
    
    def reset_robot(self):
        self.ground_robot_backward =  GroundRobot(cam_calib={"K":self.intrinsics, "E":np.eye(4)},
                                        rob_q=Quaternion(),
                                        rob_t = np.array([0.,0.,0.]),
                                        cob = COB.NED_TO_CAM)
        self.ground_robot_forward =  GroundRobot(cam_calib={"K":self.intrinsics, "E":np.eye(4)},
                                rob_q=Quaternion(),
                                rob_t = np.array([0.,0.,0.]),
                                cob = COB.NED_TO_CAM)

    def _relative_frames(self, poses, reference, template):
        relative_poses = np.linalg.inv(poses[reference]) @ poses
        frames = []
        for pose in relative_poses:
            robot = deepcopy(template)
            robot.rob_pos = pose[:3, 3].copy()
            robot.q = Quaternion(matrix=pose[:3, :3].T).normalised
            frames.append(robot)
        return frames

    def process(self, local_odom, cumulative=True):
        local_odom_np = local_odom.detach().cpu().numpy()
        if cumulative:
            if local_odom_np.ndim != 2 or local_odom_np.shape[0] == 0 or local_odom_np.shape[1] < 7:
                raise ValueError("Cumulative odometry must contain at least one position and quaternion")
            if not np.isfinite(local_odom_np[:, :7]).all():
                raise ValueError("Cumulative odometry contains non-finite poses")
            if np.any(np.linalg.norm(local_odom_np[:, 3:7], axis=1) == 0):
                raise ValueError("Cumulative odometry contains a zero quaternion")
            poses = np.tile(np.eye(4), (len(local_odom_np), 1, 1))
            poses[:, :3, 3] = local_odom_np[:, :3]
            for i, pose in enumerate(local_odom_np):
                poses[i, :3, :3] = q_to_quat(pose[3:7]).normalised.rotation_matrix
            return (self._relative_frames(poses, 0, self.ground_robot_forward),
                    self._relative_frames(poses, -1, self.ground_robot_backward))

        ground_robots_relative_last  = [deepcopy(self.ground_robot_backward)]
        ground_robots_relative_first = [deepcopy(self.ground_robot_forward)]

        # We need everything relative to the latest time step
        if cumulative == False:
            for i in range(local_odom.shape[0]-1, 0, -1):
                local_odom_np_i = local_odom_np[i]
                new_q = Quaternion(local_odom_np_i[[6, 3, 4, 5]])
                
                # We are doing this relative to the last frame so invert [R|t]
                self.ground_robot_backward.q = new_q.inverse * self.ground_robot_backward.q
                self.ground_robot_backward.rob_pos -= local_odom_np_i[:3]
                ground_robots_relative_last.append(deepcopy(self.ground_robot_backward))
        return ground_robots_relative_first, ground_robots_relative_last
