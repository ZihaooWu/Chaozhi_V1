#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
import threading
import time
import socket
import logging

from pathlib import Path
from rclpy.executors import MultiThreadedExecutor
from action_msgs.msg import GoalStatus

from grap_task.server import ChassisTCPServer
from grap_task.nav2_navigator import Nav2Navigator
from grap_task.robot_control import RobotController
from grap_task.goal_manager import GoalManager


def setup_logger(log_path="app.log", level=logging.INFO):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("myapp")
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s [%(filename)s:%(lineno)d]: %(message)s"
    )

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


logger = setup_logger("logs/app.log")

response_lock = threading.Lock()
manual_ok_event = threading.Event()


def send_ok_response(tcpserver, logger=None, source="auto"):
    """
    统一发送 ok 响应。

    source:
        auto   : 导航成功后自动发送
        manual : 人工手动发送
    """
    with response_lock:
        parser = getattr(tcpserver, "parser", None)

        if parser is None:
            msg = f"[{source}] 无法发送 ok：tcpserver.parser 为 None，可能客户端尚未连接"
            print(msg)
            if logger is not None:
                logger.warning(msg)
            return False

        try:
            response = {"command": "ok"}
            parser.send_response(resp_dict=response)

            msg = f"[{source}] 已向客户端发送 ok"
            print(msg)

            if logger is not None:
                logger.info(msg)

            return True

        except Exception as e:
            msg = f"[{source}] 发送 ok 失败：{e}"
            print(msg)

            if logger is not None:
                logger.exception(msg)

            return False


def manual_control_server(
    tcpserver,
    navigator,
    logger,
    host="127.0.0.1",
    port=9090
):
    """
    手动控制服务器。

    另一个 Python 程序 manual_send_ok.py 连接 9090 端口，
    发送 manual_ok 后：

    1. 主程序给原客户端发送 {"command": "ok"}
    2. 主程序取消当前 Nav2 导航任务
    """
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(5)

    logger.info(f"手动控制服务器已启动，监听 {host}:{port}")

    while True:
        conn = None

        try:
            conn, addr = srv.accept()
            data = conn.recv(1024).decode("utf-8", errors="ignore").strip()

            logger.info(f"收到手动控制命令：{data}，来自 {addr}")

            if data == "manual_ok":
                # 标记本次任务由人工完成
                manual_ok_event.set()

                # 1. 先给客户端发送 ok
                ok_sent = send_ok_response(
                    tcpserver,
                    logger=logger,
                    source="manual"
                )

                # 2. 再取消当前导航任务
                cancel_sent = navigator.cancel_current_goal()

                if ok_sent and cancel_sent:
                    conn.sendall(
                        b"manual ok sent, navigation cancel requested\n"
                    )

                elif ok_sent and not cancel_sent:
                    conn.sendall(
                        b"manual ok sent, but no active navigation goal\n"
                    )

                else:
                    conn.sendall(
                        b"manual ok failed\n"
                    )

            else:
                conn.sendall(b"unknown command\n")

        except Exception as e:
            logger.exception(f"手动控制服务器异常：{e}")

            if conn is not None:
                try:
                    conn.sendall(f"error: {e}\n".encode("utf-8"))
                except Exception:
                    pass

        finally:
            if conn is not None:
                conn.close()


def main(args=None):
    # 1. 启动 TCP 服务器
    tcpserver = ChassisTCPServer(host="0.0.0.0", port=8080)

    server_thread = threading.Thread(
        target=tcpserver.start,
        daemon=True
    )
    server_thread.start()

    logger.info("TCP 服务器已启动，监听 0.0.0.0:8080，等待客户端命令...")

    # 2. 初始化 ROS2
    rclpy.init(args=args)

    robotcontroller = RobotController()
    navigator = Nav2Navigator()

    goals = GoalManager(
        "/home/rpp/wzh/nav_ws/src/grap_task/goals/goals.json"
    )

    # 3. Executor 管理 ROS 节点
    executor = MultiThreadedExecutor()
    executor.add_node(robotcontroller)
    executor.add_node(navigator)

    # 4. 启动手动 ok 控制服务器
    manual_server_thread = threading.Thread(
        target=manual_control_server,
        args=(tcpserver, navigator, logger),
        daemon=True
    )
    manual_server_thread.start()

    logger.info("手动 ok 控制端口已启动，可运行 manual_send_ok.py 触发")

    try:
        while rclpy.ok():
            # 空闲时处理 ROS 回调
            executor.spin_once(timeout_sec=0.1)

            # 读取 TCP 最新命令
            cmd = tcpserver.cmd

            if cmd is None:
                time.sleep(0.05)
                continue

            print(f"[MAIN] 收到 TCP 命令：{cmd}")
            logger.info(f"[MAIN] 收到 TCP 命令：{cmd}")

            # 清空当前命令，避免重复执行
            tcpserver.cmd = None

            # 发送新导航任务前，清除上一次人工完成标志
            manual_ok_event.clear()

            # 先让机器人后退一下
            robotcontroller.get_logger().info(
                f"收到命令 {cmd}，先后退 0.3 m"
            )
            robotcontroller.move_straight(distance=-0.3, speed=0.2)

            # 根据命令名称构造导航点
            stamp = navigator.get_clock().now().to_msg()
            pose = goals.build_pose_from_name(cmd, stamp)

            if pose is None:
                navigator.get_logger().warn(
                    f"未找到名称为 '{cmd}' 的导航点，跳过本次命令"
                )
                continue

            navigator.get_logger().info(
                f"开始发送导航目标点 '{cmd}'："
                f"x={pose.pose.position.x:.3f}, "
                f"y={pose.pose.position.y:.3f}"
            )

            # 发送导航并等待结果
            status = navigator.send_goal_and_wait(
                pose,
                executor=executor
            )

            # 如果 manual_send_ok.py 已经手动发送 ok，
            # 这里不要再自动发送一次 ok
            if manual_ok_event.is_set():
                navigator.get_logger().warn(
                    "本次任务已由手动 ok 完成，导航任务已取消，跳过自动 ok"
                )
                manual_ok_event.clear()
                continue

            # 自动导航成功
            if status == GoalStatus.STATUS_SUCCEEDED:
                robotcontroller.move_straight(distance=0.15, speed=0.15)

                navigator.get_logger().info(
                    "导航成功，准备给客户端发送 'ok'"
                )

                ok_sent = send_ok_response(
                    tcpserver,
                    logger=logger,
                    source="auto"
                )

                if not ok_sent:
                    navigator.get_logger().warn(
                        "自动发送 ok 失败，可使用 manual_send_ok.py 手动补发"
                    )

            else:
                navigator.get_logger().warn(
                    f"导航失败、被取消或中断，status={status}"
                )

    except KeyboardInterrupt:
        print("收到 Ctrl+C，准备退出...")

    finally:
        executor.shutdown()

        try:
            navigator.destroy_node()
        except Exception:
            pass

        try:
            robotcontroller.destroy_node()
        except Exception:
            pass

        rclpy.shutdown()


if __name__ == "__main__":
    main()