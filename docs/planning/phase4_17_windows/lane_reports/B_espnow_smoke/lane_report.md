# Lane B ESP-NOW Smoke
Status: BLOCKED
- flash_node.ps1 exists for automated Sender/Receiver flashing
- swarmsense_transport_espnow.c provides ESP-NOW transport
- app_main.c implements sender_task and receiver_task with metadata transport
- Automated two-board smoke not executed in this environment
- Manual test possible: flash_node.ps1 -Port COM8 -Role Sender + flash_node.ps1 -Port COM11 -Role Receiver
