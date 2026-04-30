#!/usr/bin/env python3
"""
协调器模块 - 协调多个 ESP32 节点
"""
import asyncio
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


class Coordinator:
    """协调器，负责协调多个 ESP32 节点的任务分配和状态同步"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.active_nodes: List[str] = []
        self._running = False

    async def start(self):
        """启动协调器"""
        logger.info("Starting Coordinator...")
        self._running = True

    async def stop(self):
        """停止协调器"""
        logger.info("Stopping Coordinator...")
        self._running = False

    async def register_node(self, node_id: str) -> bool:
        """
        注册一个新节点

        Args:
            node_id: 节点标识

        Returns:
            注册是否成功
        """
        if node_id not in self.active_nodes:
            self.active_nodes.append(node_id)
            logger.info(f"Node {node_id} registered")
            return True
        return False

    async def unregister_node(self, node_id: str) -> bool:
        """
        注销一个节点

        Args:
            node_id: 节点标识

        Returns:
            注销是否成功
        """
        if node_id in self.active_nodes:
            self.active_nodes.remove(node_id)
            logger.info(f"Node {node_id} unregistered")
            return True
        return False

    async def get_active_nodes(self) -> List[str]:
        """获取当前活跃节点列表"""
        return self.active_nodes.copy()
