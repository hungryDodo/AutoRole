# Lane D Payload Label/Margin Transport
Status: PASS
Source evidence found:
- predicted_label, confidence_q, margin_q in swarmsense_protocol.c (wire encode/decode)
- router_msg_t with all three fields in swarmsense_router.h
- model_inference_result_t with all three fields in swarmsense_model.h
ESP-NOW transport sends encoded bytes, receiver decodes. Board evidence requires two-board flash and monitor.
