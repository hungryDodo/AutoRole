#!/usr/bin/env python3
"""
监控模块 - 监控网络状态
"""
import asyncio
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


class Monitor:
    """网络监控模块，监控边缘网关和 ESP32 节点的状态"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.node_status: Dict[str, str] = {}
        self._running = False

    async def start(self):
        """启动监控模块"""
        logger.info("Starting Monitor...")
        self._running = True

    async def stop(self):
        """停止监控模块"""
        logger.info("Stopping Monitor...")
        self._running = False

    async def update_node_status(self, node_id: str, status: str):
        """
        更新节点状态

        Args:
            node_id: 节点标识
            status: 状态 (online/offline/error)
        """
        self.node_status[node_id] = status
        logger.debug(f"Node {node_id} status: {status}")

    async def get_node_status(self, node_id: str) -> str:
        """
        获取节点状态

        Args:
            node_id: 节点标识

        Returns:
            节点状态
        """
        return self.node_status.get(node_id, "unknown")

    async def get_all_status(self) -> Dict[str, str]:
        """获取所有节点状态"""
        return self.node_status.copy()
