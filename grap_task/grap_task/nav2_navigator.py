#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import threading

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient

from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import PoseStamped
from action_msgs.msg import GoalStatus


class Nav2Navigator(Node):
    """
    基于 Nav2 NavigateToPose 的导航封装类：
    - 发送目标点
    - 接收反馈
    - 等待导航结果
    - 支持外部线程取消当前导航任务
    """

    def __init__(self, node_name: str = "nav2_navigator"):
        super().__init__(node_name)

        self._action_client = ActionClient(
            self,
            NavigateToPose,
            "/navigate_to_pose"
        )

        self._lock = threading.Lock()

        self._is_navigating = False
        self._current_goal = None
        self._current_goal_handle = None
        self._last_feedback = None
        self._last_result = None

        self.status = None

    def is_navigating(self) -> bool:
        """当前是否正在导航"""
        with self._lock:
            return self._is_navigating

    def send_goal(self, pose: PoseStamped):
        """
        异步发送导航目标，返回 send_goal_future。
        """
        self.get_logger().info("等待 Nav2 NavigateToPose action server...")

        if not self._action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("Nav2 NavigateToPose action server 不可用！")
            return None

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose

        with self._lock:
            self._current_goal = pose
            self._current_goal_handle = None
            self._is_navigating = True
            self._last_feedback = None
            self._last_result = None
            self.status = None

        self.get_logger().info(
            f"发送导航目标: frame={pose.header.frame_id}, "
            f"x={pose.pose.position.x:.3f}, "
            f"y={pose.pose.position.y:.3f}"
        )

        future = self._action_client.send_goal_async(
            goal_msg,
            feedback_callback=self._feedback_callback
        )

        return future

    def send_goal_and_wait(self, pose: PoseStamped, executor=None):
        """
        发送导航目标并同步等待结果。

        参数：
            pose: 目标点
            executor: 主程序里的 MultiThreadedExecutor

        说明：
            因为你的主程序已经把 navigator 加进 executor，
            所以这里不要再用 rclpy.spin_until_future_complete(self, future)，
            否则容易出现 node already added to executor 的问题。
        """
        send_goal_future = self.send_goal(pose)

        if send_goal_future is None:
            return None

        # 等待 goal 响应
        while rclpy.ok() and not send_goal_future.done():
            if executor is not None:
                executor.spin_once(timeout_sec=0.1)
            else:
                rclpy.spin_once(self, timeout_sec=0.1)

        if not send_goal_future.done():
            self.get_logger().warn("等待导航目标响应失败")
            with self._lock:
                self._is_navigating = False
            return None

        goal_handle = send_goal_future.result()

        with self._lock:
            self._current_goal_handle = goal_handle

        if not goal_handle.accepted:
            self.get_logger().warn("导航目标被 Nav2 拒绝")
            with self._lock:
                self._is_navigating = False
                self._current_goal_handle = None
            return None

        self.get_logger().info("导航目标已被接受，开始执行")

        result_future = goal_handle.get_result_async()

        # 等待导航结果
        while rclpy.ok() and not result_future.done():
            if executor is not None:
                executor.spin_once(timeout_sec=0.1)
            else:
                rclpy.spin_once(self, timeout_sec=0.1)

        if not result_future.done():
            self.get_logger().warn("等待导航结果失败")
            with self._lock:
                self._is_navigating = False
            return None

        result_msg = result_future.result()
        result = result_msg.result
        status = result_msg.status

        with self._lock:
            self._last_result = result
            self.status = status
            self._is_navigating = False
            self._current_goal_handle = None

        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info(f"导航任务成功完成，status={status}")
        elif status == GoalStatus.STATUS_CANCELED:
            self.get_logger().warn(f"导航任务已被取消，status={status}")
        elif status == GoalStatus.STATUS_ABORTED:
            self.get_logger().warn(f"导航任务失败或中止，status={status}")
        else:
            self.get_logger().warn(f"导航任务结束，status={status}")

        return status

    def cancel_current_goal(self):
        """
        取消当前 Nav2 导航目标。

        返回：
            True  : 已发送取消请求
            False : 当前没有可取消的导航任务
        """
        with self._lock:
            goal_handle = self._current_goal_handle
            is_navigating = self._is_navigating

        if goal_handle is None:
            self.get_logger().warn("当前没有可取消的导航 goal_handle")
            return False

        if not is_navigating:
            self.get_logger().warn("当前没有正在执行的导航任务")
            return False

        try:
            self.get_logger().warn("正在请求取消当前 Nav2 导航任务...")
            cancel_future = goal_handle.cancel_goal_async()
            cancel_future.add_done_callback(self._cancel_done_callback)
            return True

        except Exception as e:
            self.get_logger().error(f"取消导航任务失败: {e}")
            return False

    def _feedback_callback(self, feedback_msg):
        """导航过程反馈"""
        feedback = feedback_msg.feedback
        self._last_feedback = feedback

        try:
            dist = feedback.distance_remaining
            self.get_logger().info(f"导航中，剩余距离: {dist:.2f} m")
        except AttributeError:
            self.get_logger().info("收到导航反馈")

    def _cancel_done_callback(self, future):
        """取消请求完成回调"""
        try:
            cancel_response = future.result()

            if len(cancel_response.goals_canceling) > 0:
                self.get_logger().warn("Nav2 已接受取消请求，导航任务正在取消")
            else:
                self.get_logger().warn("Nav2 未取消任何目标，可能目标已经结束")

        except Exception as e:
            self.get_logger().error(f"取消导航回调异常: {e}")

        with self._lock:
            self._is_navigating = False