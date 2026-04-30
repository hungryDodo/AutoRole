#!/usr/bin/env python3
"""
边缘网关主入口
"""
import asyncio
import logging
from gn_aggregator import GNNAggregator
from gateway_manager import GatewayManager
from coordinator import Coordinator
from monitor import Monitor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EdgeGateway:
    def __init__(self, config):
        self.config = config
        self.gn_aggregator = GNNAggregator(config["gnn"])
        self.gateway_manager = GatewayManager(config["ha"])
        self.coordinator = Coordinator(config["coordinator"])
        self.monitor = Monitor(config["monitor"])

    async def start(self):
        """启动网关"""
        logger.info("Starting Edge Gateway...")

        # 启动各组件
        await asyncio.gather(
            self.gn_aggregator.start(),
            self.gateway_manager.start(),
            self.coordinator.start(),
            self.monitor.start()
        )

        logger.info("Edge Gateway started")

    async def stop(self):
        """停止网关"""
        logger.info("Stopping Edge Gateway...")
        await asyncio.gather(
            self.gn_aggregator.stop(),
            self.gateway_manager.stop(),
            self.coordinator.stop(),
            self.monitor.stop()
        )

async def main():
    import yaml
    with open("configs/gateway.yaml") as f:
        config = yaml.safe_load(f)

    gateway = EdgeGateway(config)

    try:
        await gateway.start()
    except KeyboardInterrupt:
        await gateway.stop()

if __name__ == "__main__":
    asyncio.run(main())