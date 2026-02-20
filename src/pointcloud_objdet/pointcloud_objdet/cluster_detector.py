import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import numpy as np
from hdbscan import HDBSCAN
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy
from geometry_msgs.msg import PoseArray, Pose, Point
from visualization_msgs.msg import Marker, MarkerArray

class ClusterDetector(Node):
    def __init__(self):
        super().__init__('cluster_detector')

        self.declare_parameter('input_topic', '/lidar_points')
        self.declare_parameter('output_topic', '/detected_centroids')
        self.declare_parameter('radius_marker_topic', '/detection_radius_marker')
        self.declare_parameter('inner_radius_marker_topic', '/inner_exclusion_radius_marker')
        self.declare_parameter('bbox_marker_topic', '/cluster_bounding_boxes')
        self.declare_parameter('inner_radius', 1.0)
        self.declare_parameter('radius', 5.0)
        self.declare_parameter('min_height', -1.5)
        self.declare_parameter('max_height', 3.0)
        self.declare_parameter('cluster_eps', 0.8)
        self.declare_parameter('min_samples', 18)
        self.declare_parameter('max_points_for_clustering', 12000)
        self.declare_parameter('min_object_size', 0.5)

        input_topic = self.get_parameter('input_topic').value
        output_topic = self.get_parameter('output_topic').value
        radius_marker_topic = self.get_parameter('radius_marker_topic').value
        inner_radius_marker_topic = self.get_parameter('inner_radius_marker_topic').value
        bbox_marker_topic = self.get_parameter('bbox_marker_topic').value

        sub_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        pub_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.sub = self.create_subscription(PointCloud2, input_topic, self.callback, sub_qos)
        self.pub = self.create_publisher(PoseArray, output_topic, pub_qos)
        self.radius_marker_pub = self.create_publisher(Marker, radius_marker_topic, pub_qos)
        self.inner_radius_marker_pub = self.create_publisher(Marker, inner_radius_marker_topic, pub_qos)
        self.bbox_marker_pub = self.create_publisher(MarkerArray, bbox_marker_topic, pub_qos)

        self.get_logger().info(
            f'Cluster detector online. Subscribing: {input_topic}, publishing: {output_topic}, radius marker: {radius_marker_topic}, inner radius marker: {inner_radius_marker_topic}, bbox marker: {bbox_marker_topic}'
        )

    def _points_xyz(self, msg: PointCloud2) -> np.ndarray:
        points = read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)

        if points.size == 0:
            return np.empty((0, 3), dtype=np.float32)

        if points.dtype.fields is not None:
            return np.column_stack((points['x'], points['y'], points['z'])).astype(np.float32)

        points = np.asarray(points)
        if points.ndim == 1:
            points = points.reshape(-1, 3)

        return points[:, :3].astype(np.float32)

    def _publish_pose_array(self, centroids_xyz: np.ndarray, header) -> None:
        msg = PoseArray()
        msg.header = header

        for centroid in centroids_xyz:
            pose = Pose()
            pose.position.x = float(centroid[0])
            pose.position.y = float(centroid[1])
            pose.position.z = float(centroid[2])
            pose.orientation.w = 1.0
            msg.poses.append(pose)

        self.pub.publish(msg)

    def _publish_radius_marker(self, header, radius: float) -> None:
        marker = Marker()
        marker.header = header
        marker.ns = 'cluster_detector'
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.08
        marker.color.r = 0.1
        marker.color.g = 0.9
        marker.color.b = 0.2
        marker.color.a = 1.0

        segments = 72
        angles = np.linspace(0.0, 2.0 * np.pi, segments + 1, dtype=np.float32)
        for angle in angles:
            p = Point()
            p.x = float(radius * np.cos(angle))
            p.y = float(radius * np.sin(angle))
            p.z = 0.0
            marker.points.append(p)

        self.radius_marker_pub.publish(marker)

    def _publish_inner_radius_marker(self, header, inner_radius: float) -> None:
        marker = Marker()
        marker.header = header
        marker.ns = 'cluster_detector'
        marker.id = 1
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.08
        marker.color.r = 1.0
        marker.color.g = 0.8
        marker.color.b = 0.1
        marker.color.a = 1.0

        segments = 72
        angles = np.linspace(0.0, 2.0 * np.pi, segments + 1, dtype=np.float32)
        for angle in angles:
            p = Point()
            p.x = float(inner_radius * np.cos(angle))
            p.y = float(inner_radius * np.sin(angle))
            p.z = 0.0
            marker.points.append(p)

        self.inner_radius_marker_pub.publish(marker)

    def _publish_bounding_boxes(self, cluster_points_list, header) -> None:
        marker_array = MarkerArray()

        clear_marker = Marker()
        clear_marker.header = header
        clear_marker.action = Marker.DELETEALL
        marker_array.markers.append(clear_marker)

        for idx, cluster_points in enumerate(cluster_points_list):
            min_xyz = cluster_points.min(axis=0)
            max_xyz = cluster_points.max(axis=0)

            marker = Marker()
            marker.header = header
            marker.ns = 'cluster_bounding_boxes'
            marker.id = idx
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position.x = float((min_xyz[0] + max_xyz[0]) / 2.0)
            marker.pose.position.y = float((min_xyz[1] + max_xyz[1]) / 2.0)
            marker.pose.position.z = float((min_xyz[2] + max_xyz[2]) / 2.0)
            marker.pose.orientation.w = 1.0
            marker.scale.x = max(0.05, float(max_xyz[0] - min_xyz[0]))
            marker.scale.y = max(0.05, float(max_xyz[1] - min_xyz[1]))
            marker.scale.z = max(0.05, float(max_xyz[2] - min_xyz[2]))
            marker.color.r = 1.0
            marker.color.g = 0.2
            marker.color.b = 0.2
            marker.color.a = 0.35
            marker_array.markers.append(marker)

        self.bbox_marker_pub.publish(marker_array)

    def callback(self, msg):
        inner_radius = float(self.get_parameter('inner_radius').value)
        radius = float(self.get_parameter('radius').value)
        min_height = float(self.get_parameter('min_height').value)
        max_height = float(self.get_parameter('max_height').value)
        eps = float(self.get_parameter('cluster_eps').value)
        min_samples = int(self.get_parameter('min_samples').value)
        max_points = int(self.get_parameter('max_points_for_clustering').value)
        min_object_size = float(self.get_parameter('min_object_size').value)

        inner_radius = max(0.0, min(inner_radius, radius))

        self._publish_radius_marker(msg.header, radius)
        self._publish_inner_radius_marker(msg.header, inner_radius)

        points_xyz = self._points_xyz(msg)

        if points_xyz.shape[0] == 0:
            self._publish_pose_array(np.empty((0, 3), dtype=np.float32), msg.header)
            self._publish_bounding_boxes([], msg.header)
            return

        radial_distance = np.linalg.norm(points_xyz[:, :2], axis=1)
        mask = (
            (radial_distance >= inner_radius)
            & (radial_distance <= radius)
            & (points_xyz[:, 2] >= min_height)
            & (points_xyz[:, 2] <= max_height)
        )
        points_filtered = points_xyz[mask]

        if max_points > 0 and points_filtered.shape[0] > max_points:
            indices = np.random.choice(points_filtered.shape[0], size=max_points, replace=False)
            points_filtered = points_filtered[indices]

        if points_filtered.shape[0] < min_samples:
            self._publish_pose_array(np.empty((0, 3), dtype=np.float32), msg.header)
            self._publish_bounding_boxes([], msg.header)
            return

        labels = HDBSCAN(
            min_cluster_size=min_samples,
            min_samples=min_samples,
            cluster_selection_epsilon=eps,
        ).fit_predict(points_filtered)

        clusters = []
        for label in np.unique(labels):
            if label == -1:
                continue
            cluster_points = points_filtered[labels == label]
            min_xyz = cluster_points.min(axis=0)
            max_xyz = cluster_points.max(axis=0)
            bbox_diagonal = float(np.linalg.norm(max_xyz - min_xyz))
            if bbox_diagonal < min_object_size:
                continue
            clusters.append((cluster_points.shape[0], cluster_points.mean(axis=0), cluster_points))

        clusters.sort(key=lambda item: item[0], reverse=True)
        top_clusters = clusters[:4]

        centroids = [centroid for _, centroid, _ in top_clusters]
        bbox_clusters = [cluster_points for _, _, cluster_points in top_clusters]

        if centroids:
            centroids_xyz = np.vstack(centroids)
        else:
            centroids_xyz = np.empty((0, 3), dtype=np.float32)

        self._publish_pose_array(centroids_xyz, msg.header)
        self._publish_bounding_boxes(bbox_clusters, msg.header)

def main():
    rclpy.init()
    node = ClusterDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()