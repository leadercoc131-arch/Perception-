#!/usr/bin/env python3
"""
ROS2 Node: localization_node
Publishes the position of crates and holonomic-drive robot based on ArUco markers.
"""

import math
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from hb_interfaces.msg import Pose2D, Poses2D


class PoseDetector(Node):
    def __init__(self):
        super().__init__('localization_node')

        self.bridge = CvBridge()

        # Storage for poses (list of dicts)
        self.crate_poses = []
        self.bot_poses = []

        # ---------- PARAMETERS ----------
        self.crates_marker_length = 0.05  # meters (make sure world homography uses same unit)
        self.bots_marker_length = 0.05
        self.aruco_dict_name = 'DICT_4X4_50'

        # ---------- TOPICS ----------
        self.crate_poses_pub = self.create_publisher(Poses2D, '/crates_pose', 10)
        self.bot_poses_pub = self.create_publisher(Poses2D, '/bot_pose', 10)
        self.camera_info_sub = self.create_subscription(CameraInfo, "/camera/camera_info", self.camera_info_callback, 10)
        self.image_sub = self.create_subscription(Image, "/camera/image_raw", self.image_callback, 10)

        # ---------- CAMERA PARAMETERS ----------
        self.camera_matrix = None
        self.dist_coeffs = None

        # ---------- ARUCO SETUP ----------
        # get dictionary (safe call)
        try:
            self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        except Exception:
            # fallback (older API)
            self.aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)

        # create detector params in the recommended way
        try:
            self.aruco_params = cv2.aruco.DetectorParameters_create()
        except Exception:
            # fallback minimal param object
            self.aruco_params = cv2.aruco.DetectorParameters()

        # Use ArucoDetector if available (newer OpenCV), otherwise use detectMarkers directly
        if hasattr(cv2.aruco, "ArucoDetector"):
            try:
                self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
                self.use_detector_obj = True
            except Exception:
                self.detector = None
                self.use_detector_obj = False
        else:
            self.detector = None
            self.use_detector_obj = False

        # ---------- MATRICES ----------
        self.pixel_matrix = []
        self.world_matrix = []
        self.H_matrix = None

        self.get_logger().info('PoseDetector (localization_node) initialized.')

    # ------------------------ CALLBACKS ------------------------

    def camera_info_callback(self, msg: CameraInfo):
        try:
            self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape((3, 3))
            # dist coeffs can be length 4,5,8; keep as 1D array
            self.dist_coeffs = np.array(msg.d, dtype=np.float64).reshape((-1, 1))
            self.get_logger().info('Camera intrinsics received from /camera/camera_info')
        except Exception as e:
            self.get_logger().error(f"Failed to parse CameraInfo: {e}")

    def image_callback(self, msg: Image):
        try:
            # Convert ROS Image -> cv image (BGR)
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")

            # If camera params exist, undistort the image (use full color image to draw later)
            if self.camera_matrix is not None and self.dist_coeffs is not None:
                cv_image_undist = cv2.undistort(cv_image, self.camera_matrix, self.dist_coeffs)
            else:
                cv_image_undist = cv_image

            grey = cv2.cvtColor(cv_image_undist, cv2.COLOR_BGR2GRAY)

            # Detect ArUco markers
            if self.use_detector_obj and self.detector is not None:
                corners, ids, rejected = self.detector.detectMarkers(grey)
            else:
                corners, ids, rejected = cv2.aruco.detectMarkers(grey, self.aruco_dict, parameters=self.aruco_params)

            if ids is None or len(ids) == 0:
                # do not spam logs; use debug/info accordingly
                self.get_logger().debug("No markers detected.")
                # still show image for debugging
                cv2.imshow("Detected Markers", cv_image_undist)
                cv2.waitKey(1)
                return

            ids_flat = ids.flatten()
            cv2.aruco.drawDetectedMarkers(cv_image_undist, corners, ids)

            self.get_logger().info(f"Detected markers: {ids_flat.tolist()}")

            # Prepare matrices for homography using corner markers (IDs 1,3,5,7)
            self.pixel_matrix.clear()
            self.world_matrix.clear()

            # --- NOTE: ensure units match your camera intrinsics (meters vs mm)
            # The original numbers (2438.4) look like mm; be consistent across pipeline.
            corner_id_to_world = {
                1: [0.0, 0.0],
                3: [2438.4, 0.0],
                5: [0.0, 2438.4],
                7: [2438.4, 2438.4],
            }

            for i, marker_id in enumerate(ids_flat):
                if marker_id in corner_id_to_world:
                    c = corners[i][0]  # Nx2 array of corner pts
                    cx = float(np.mean(c[:, 0]))
                    cy = float(np.mean(c[:, 1]))
                    self.pixel_matrix.append([cx, cy])
                    self.world_matrix.append(corner_id_to_world[marker_id])

            if len(self.pixel_matrix) >= 4:
                pts_src = np.array(self.pixel_matrix, dtype=np.float64)
                pts_dst = np.array(self.world_matrix, dtype=np.float64)
                self.H_matrix, mask = cv2.findHomography(pts_src, pts_dst, method=cv2.RANSAC)
                if self.H_matrix is not None:
                    self.get_logger().info("Homography computed from corner markers.")
                else:
                    self.get_logger().warning("Homography computation returned None.")
            else:
                self.get_logger().debug("Not enough corner markers for homography.")

            if self.H_matrix is None:
                cv2.imshow("Detected Markers", cv_image_undist)
                cv2.waitKey(1)
                return

            self.crate_poses.clear()
            self.bot_poses.clear()

            # iterate all detected markers and estimate pose
            for i, marker_id in enumerate(ids_flat):
                # skip corner markers used only for homography
                if marker_id in corner_id_to_world:
                    continue

                c = corners[i][0]
                center_x = float(np.mean(c[:, 0]))
                center_y = float(np.mean(c[:, 1]))

                pixel_pts = np.array([[[center_x, center_y]]], dtype=np.float64)  # shape (1,1,2)
                world_pts = cv2.perspectiveTransform(pixel_pts, self.H_matrix)
                wx, wy = float(world_pts[0, 0, 0]), float(world_pts[0, 0, 1])

                # default yaw
                yaw = 0.0

                # estimate 3D pose (yaw) using estimatePoseSingleMarkers if possible and camera params known
                if (self.camera_matrix is not None) and (self.dist_coeffs is not None):
                    try:
                        # estimatePoseSingleMarkers expects a list/array of corners; passing corners[i:i+1] yields shape (1,4,2)
                        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                            [corners[i]],  # list with one marker corners
                            self.crates_marker_length,
                            self.camera_matrix,
                            self.dist_coeffs
                        )
                        if rvecs is not None and len(rvecs) > 0:
                            rvec = rvecs[0].reshape((3,))
                            R, _ = cv2.Rodrigues(rvec)
                            # Yaw from rotation matrix (assuming Z-up convention and marker-plane facing camera)
                            yaw = float(math.atan2(R[1, 0], R[0, 0]))
                            # Optionally draw axis for visualization (scale uses marker length)
                            try:
                                cv2.aruco.drawAxis(cv_image_undist, self.camera_matrix, self.dist_coeffs, rvecs[0], tvecs[0], self.crates_marker_length * 0.5)
                            except Exception:
                                pass
                    except Exception as e:
                        self.get_logger().debug(f"Pose estimation failed for marker {marker_id}: {e}")

                # decide crate vs bot by id rule (>=10 -> crate per your rule)
                pose_dict = {'id': int(marker_id), 'x': wx, 'y': wy, 'w': yaw}
                if marker_id >= 10:
                    self.crate_poses.append(pose_dict)
                else:
                    self.bot_poses.append(pose_dict)

                self.get_logger().info(f"ID: {marker_id}, X: {wx:.2f}, Y: {wy:.2f}, θ: {yaw:.2f}")

            # Publish only if we have poses
            if len(self.crate_poses) > 0:
                self.publish_crate_poses(self.crate_poses)
            if len(self.bot_poses) > 0:
                self.publish_bot_poses(self.bot_poses)

            # show image for debugging
            cv2.imshow("Detected Markers", cv_image_undist)
            cv2.waitKey(1)

        except Exception as e:
            self.get_logger().error(f"Error in image_callback: {e}")

    # ------------------------ PUBLISHERS ------------------------

    def publish_crate_poses(self, poses):
        msg = Poses2D()
        for pose in poses:
            crate_pose = Pose2D()
            crate_pose.x = float(pose['x'])
            crate_pose.y = float(pose['y'])
            crate_pose.theta = float(pose['w'])
            msg.poses.append(crate_pose)
        self.crate_poses_pub.publish(msg)
        self.get_logger().debug(f"Published {len(msg.poses)} crate poses.")

    def publish_bot_poses(self, poses):
        msg = Poses2D()
        for pose in poses:
            bot_pose = Pose2D()
            bot_pose.x = float(pose['x'])
            bot_pose.y = float(pose['y'])
            bot_pose.theta = float(pose['w'])
            msg.poses.append(bot_pose)
        self.bot_poses_pub.publish(msg)
        self.get_logger().debug(f"Published {len(msg.poses)} bot poses.")


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PoseDetector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        if node:
            node.get_logger().info("KeyboardInterrupt: shutting down...")
    except Exception as e:
        print("Unhandled exception:", e)
    finally:
        if node:
            try:
                node.destroy_node()
            except Exception as e:
                print("Warning: destroy_node() failed:", e)
        try:
            rclpy.shutdown()
        except Exception as e:
            print("rclpy.shutdown() error (ignored):", e)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
