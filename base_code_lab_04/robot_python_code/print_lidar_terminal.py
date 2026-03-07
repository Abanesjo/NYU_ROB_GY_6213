#!/usr/bin/env python3
import argparse
import math
import time

import parameters
import robot_python_code


LIDAR_ANGLE_RES_DEG = 2
MAX_LIDAR_RANGE_M = 12.0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Print live LiDAR data using the same 2-degree binning as the GUI."
    )
    parser.add_argument("--local-ip", default=parameters.localIP, help="Laptop IP to bind.")
    parser.add_argument(
        "--arduino-ip", default=parameters.arduinoIP, help="Arduino IP to send to."
    )
    parser.add_argument("--local-port", type=int, default=parameters.localPort)
    parser.add_argument("--arduino-port", type=int, default=parameters.arduinoPort)
    parser.add_argument("--buffer-size", type=int, default=parameters.bufferSize)
    parser.add_argument(
        "--sample-bins",
        type=int,
        default=12,
        help="How many non-empty bins to print from each timestep.",
    )
    parser.add_argument(
        "--print-all-nonempty",
        action="store_true",
        help="Print all non-empty bins instead of only a sample.",
    )
    return parser


def make_empty_binned_scan():
    num_angles = int(360 / LIDAR_ANGLE_RES_DEG)
    lidar_distance_list = [MAX_LIDAR_RANGE_M] * num_angles
    lidar_valid_list = [False] * num_angles
    return lidar_distance_list, lidar_valid_list


def bin_scan_like_gui(scan, lidar_distance_list, lidar_valid_list):
    """
    Update the persistent 2-degree bins using the same logic as the GUI.

    GUI logic:
        angle = 360 - raw_angle
        index = int((angle - lidar_angle_res/2) / lidar_angle_res)
        clamp index to [0, num_angles-1]
        lidar_distance_list[index] = distance_in_m
    """
    num_angles = len(lidar_distance_list)

    for i in range(scan.num_lidar_rays):
        distance_in_mm = scan.distances[i]
        angle = 360 - scan.angles[i]

        if distance_in_mm > 20 and abs(angle) < 360:
            index = int((angle - (LIDAR_ANGLE_RES_DEG / 2)) / LIDAR_ANGLE_RES_DEG)
            index = max(0, min(num_angles - 1, index))
            lidar_distance_list[index] = distance_in_mm / 1000.0
            lidar_valid_list[index] = True


def format_binned_scan(
    scan,
    lidar_distance_list,
    lidar_valid_list,
    sample_bins: int,
    print_all_nonempty: bool,
) -> str:
    valid_indices = [i for i, valid in enumerate(lidar_valid_list) if valid]

    if not valid_indices:
        return (
            f"raw_rays={scan.num_lidar_rays} "
            f"enc={scan.encoder_counts} steer={scan.steering} "
            f"nonempty_bins=0"
        )

    valid_distances = [lidar_distance_list[i] for i in valid_indices]
    min_d = min(valid_distances)
    max_d = max(valid_distances)

    if print_all_nonempty:
        chosen_indices = valid_indices
    else:
        chosen_indices = valid_indices[:sample_bins]

    pairs = []
    for idx in chosen_indices:
        angle_start = idx * LIDAR_ANGLE_RES_DEG
        angle_end = angle_start + LIDAR_ANGLE_RES_DEG
        dist_m = lidar_distance_list[idx]
        pairs.append(f"[{angle_start:3d},{angle_end:3d})deg:{dist_m:.3f}m")

    return (
        f"raw_rays={scan.num_lidar_rays} "
        f"enc={scan.encoder_counts} steer={scan.steering} "
        f"nonempty_bins={len(valid_indices)} "
        f"min={min_d:.3f}m max={max_d:.3f}m "
        f"bins=[{', '.join(pairs)}]"
    )


def main() -> None:
    args = build_arg_parser().parse_args()

    udp, ok = robot_python_code.create_udp_communication(
        args.arduino_ip,
        args.local_ip,
        args.arduino_port,
        args.local_port,
        args.buffer_size,
    )
    if not ok:
        raise SystemExit("Failed to create UDP communication.")

    receiver = robot_python_code.MsgReceiver(
        time.perf_counter(), parameters.num_robot_sensors, udp
    )
    last_scan = robot_python_code.RobotSensorSignal([0, 0, 0])

    lidar_distance_list, lidar_valid_list = make_empty_binned_scan()

    print("Listening for LiDAR messages with GUI-style 2-degree binning... Press Ctrl+C to stop.")
    try:
        while True:
            scan = receiver.receive_robot_sensor_signal(last_scan)
            if scan is not last_scan:
                bin_scan_like_gui(scan, lidar_distance_list, lidar_valid_list)
                print(
                    format_binned_scan(
                        scan,
                        lidar_distance_list,
                        lidar_valid_list,
                        args.sample_bins,
                        args.print_all_nonempty,
                    )
                )
                last_scan = scan
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

# python print_lidar_terminal.py --sample-bins 10 --local-ip 192.168.8.125 --arduino-ip 192.168.8.189
# python print_lidar_terminal.py --print-all-nonempty --local-ip 192.168.8.125 --arduino-ip 192.168.8.189