# Lane B ¡ª Payload Fix

Root cause: ESPNOW_MAX_PAYLOAD=16 blocked >16B
Fix: 16->250 in swarmsense_transport_espnow.c
Also: receiver buf[16]->buf[250] in app_main.c
