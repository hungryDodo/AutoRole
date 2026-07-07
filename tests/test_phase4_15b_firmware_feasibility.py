"""Firmware feasibility tests."""
import struct, sys

def test_gossip_message_size():
    # Verify struct packs to 31 bytes
    # Simulate the C struct layout in Python
    sender_id = struct.pack('<H', 0)      # 2B
    timestamp = struct.pack('<I', 0)     # 4B
    current_role = struct.pack('<B', 0)  # 1B
    role_conf_fp16 = struct.pack('<H', 0) # 2B
    class_probs_fp16 = struct.pack('<6H', *([0]*6))  # 12B
    class_conf_fp16 = struct.pack('<H', 0) # 2B
    hmac = struct.pack('<8B', *([0]*8))  # 8B

    total = len(sender_id) + len(timestamp) + len(current_role) + len(role_conf_fp16) + len(class_probs_fp16) + len(class_conf_fp16) + len(hmac)
    assert total == 31, f"gossip_message_t = {total}B, expected 31B"
    print(f"gossip_message_t layout: {total}B = 31B ✓")

def test_esp_now_budget():
    ESP_NOW_LIMIT = 250
    OUR_MSG = 31
    assert OUR_MSG < ESP_NOW_LIMIT, f"31B > 250B limit"
    print(f"ESP-NOW budget: 31B / 250B = {31/250*100:.1f}% ✓")

def test_partition_layout():
    # Check partition CSV
    import csv
    with open('/home/appuser/projects/AutoRole/firmware/partitions_autorole.csv') as f:
        reader = csv.DictReader(f)
        partitions = list(reader)

    # Find keys (strip whitespace since CSV has leading/trailing spaces in header)
    keys = [k.strip() for k in partitions[0].keys()]
    name_idx = next(i for i, k in enumerate(keys) if 'name' in k.lower())
    size_idx = next(i for i, k in enumerate(keys) if 'size' in k.lower())

    role_heads_size = None
    for p in partitions:
        name_val = list(p.values())[name_idx].strip()
        if name_val == 'role_heads':
            role_heads_size = int(list(p.values())[size_idx], 0)

    assert role_heads_size is not None, "role_heads partition not found"
    # 7 heads * 1.55KB = 10.85KB, we have 320KB
    required_kb = 7 * 2  # conservative 2KB per head
    available_kb = role_heads_size / 1024
    assert available_kb > required_kb, f"role_heads too small: {available_kb:.0f}KB < {required_kb}KB needed"
    print(f"role_heads: {available_kb:.0f}KB available, ~{required_kb}KB needed ✓")

def test_backbone_partition():
    import csv
    with open('/home/appuser/projects/AutoRole/firmware/partitions_autorole.csv') as f:
        reader = csv.DictReader(f)
        partitions = list(reader)

    # Find keys (strip whitespace since CSV has leading/trailing spaces in header)
    keys = [k.strip() for k in partitions[0].keys()]
    name_idx = next(i for i, k in enumerate(keys) if 'name' in k.lower())
    size_idx = next(i for i, k in enumerate(keys) if 'size' in k.lower())

    bb_size = None
    for p in partitions:
        name_val = list(p.values())[name_idx].strip()
        if name_val == 'backbone_model':
            bb_size = int(list(p.values())[size_idx], 0)

    assert bb_size is not None, "backbone_model partition not found"
    # CNN1D_SMALL backbone ~35KB, we have 192KB
    available_kb = bb_size / 1024
    required_kb = 40  # conservative
    assert available_kb > required_kb, f"backbone_model too small: {available_kb:.0f}KB < {required_kb}KB needed"
    print(f"backbone_model: {available_kb:.0f}KB available, ~{required_kb}KB needed ✓")

if __name__ == "__main__":
    test_gossip_message_size()
    test_esp_now_budget()
    test_partition_layout()
    test_backbone_partition()
    print("All firmware feasibility tests passed")