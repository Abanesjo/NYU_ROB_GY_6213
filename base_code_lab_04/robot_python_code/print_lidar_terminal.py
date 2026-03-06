#!/usr/bin/env python3
import argparse
import time

import parameters
import robot_python_code


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Print live LiDAR data received from the robot UDP stream."
    )
    parser.add_argument("--local-ip", default=parameters.localIP, help="Laptop IP to bind.")
    parser.add_argument(
        "--arduino-ip", default=parameters.arduinoIP, help="Arduino IP to send to."
    )
    parser.add_argument("--local-port", type=int, default=parameters.localPort)
    parser.add_argument("--arduino-port", type=int, default=parameters.arduinoPort)
    parser.add_argument("--buffer-size", type=int, default=parameters.bufferSize)
    parser.add_argument(
        "--sample-rays",
        type=int,
        default=6,
        help="How many angle/distance pairs to print from each scan.",
    )
    return parser


def format_scan(scan: robot_python_code.RobotSensorSignal, sample_rays: int) -> str:
    if scan.num_lidar_rays <= 0:
        return "rays=0"

    min_d = min(scan.distances)
    max_d = max(scan.distances)
    n = min(sample_rays, scan.num_lidar_rays)
    pairs = [
        f"({int(scan.angles[i])}deg,{int(scan.distances[i])}mm)" for i in range(n)
    ]
    return (
        f"rays={scan.num_lidar_rays} "
        f"enc={scan.encoder_counts} steer={scan.steering} "
        f"min={int(min_d)}mm max={int(max_d)}mm "
        f"samples=[{', '.join(pairs)}]"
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

    print("Listening for LiDAR messages... Press Ctrl+C to stop.")
    try:
        while True:
            scan = receiver.receive_robot_sensor_signal(last_scan)
            if scan is not last_scan:
                print(format_scan(scan, args.sample_rays))
                last_scan = scan
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

#ython print_lidar_terminal.py --sample-rays 10 --local-ip 192.168.8.125 --arduino-ip 192.168.8.189
