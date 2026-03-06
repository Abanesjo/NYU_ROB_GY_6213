# External libraries
import math

# UDP parameters
localIP = "192.168.8.125" # Put your laptop computer's IP here 199
arduinoIP = "192.168.8.189" # Put your arduino's IP here 200
localPort = 4010
arduinoPort = 4010
bufferSize = 1024

# Camera parameters
camera_id = 0
marker_length = 0.071

# Robot parameters
num_robot_sensors = 2 # encoder, steering
num_robot_control_signals = 2 # speed, steering

# Logging parameters
max_num_lines_before_write = 1
filename_start = './data_steer_2_10/robot_data_'
data_name_list = ['time', 'control_signal', 'robot_sensor_signal', 'camera_sensor_signal']

# Experiment trial parameters
trial_time = 4000 # milliseconds
extra_trial_log_time = 2000 # milliseconds
