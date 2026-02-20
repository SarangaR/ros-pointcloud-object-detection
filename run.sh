#!/bin/bash

# --- CONFIGURATION ---
BAG_PATH="/home/sarng/ros2_ws/rosbag2_2020_09_23-15_58_07.db3"
BAG_TOPIC="/lidar_front/points_raw"  # The topic NAME inside your L-CAS bag
NODE_TOPIC="/lidar_points"    # The topic NAME the node expects

# 1. Start the detector node in the background
# We remap the input topic here so you don't have to change the Python code
python3 /home/sarng/ros2_ws/src/pointcloud_objdet/pointcloud_objdet/cluster_detector.py
NODE_PID=$!

# 2. Wait a moment for node to initialize
sleep 2

# 3. Play the bag
# -l loops the playback so you can tune parameters in real-time
echo "Playing ROS2 Bag..."
ros2 bag play $BAG_PATH --loop --remap $BAG_TOPIC:=$NODE_TOPIC

# 4. Cleanup
kill $NODE_PID