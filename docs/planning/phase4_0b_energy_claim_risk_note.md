# Energy Claim Risk Note (Phase 4.0b)

Date: 2026-05-01

## Current Status

We CANNOT claim "实测节能" (measured energy savings) at this time.
We CAN claim "显著降低通信字节数" (significantly reduced communication bytes).
We CAN claim "具备潜在能耗优势" (has potential energy advantage).

## Why We Cannot Claim Measured Energy Savings

1. No power meter data — no current, voltage, or energy measurements taken
2. Timing metrics are NOT energy metrics — faster ≠ lower energy
3. Wi-Fi/ESP-NOW TX current can dominate — reducing bytes doesn't guarantee lower energy
4. Inference energy is architecture-dependent — different models have very different costs

## What We Can Claim

From Phase 3.7 and 3.9:
- Metadata is 12 bytes vs potentially 100-500 bytes for raw sensor upload
- 91-97% byte reduction on the wire
- This is a necessary condition for energy savings, not sufficient

## The Risk

If future power measurements show:
- Raw upload: 2 mJ/decision
- Local inference + metadata: 1.8 mJ/decision

Then the energy claim is "not significant" — even if our method uses fewer bytes.

If energy savings are not significant, the paper pivots to:
- Bandwidth efficiency (already proven)
- Privacy improvement (local inference, raw data never leaves node)
- Latency reduction (metadata routing faster than raw upload)
- Offline availability (nodes don't need cloud connectivity)

## Required Verdict Language

DO NOT write in paper:
- "Our system saves energy" (unproven)
- "Energy reduction of X%" (no measurement)
- "Lower power consumption" (no data)

OK to write:
- "Potential energy advantage due to 12-byte metadata vs raw sensor upload"
- "Communication bytes reduced by 91-97%"
- "Energy-latency-privacy tradeoff" as the primary framing
- "Power measurement planned for future work"

## Fallback Position

If power measurements show NO energy advantage:
- Emphasize bandwidth, privacy, latency, offline availability
- This is still a meaningful contribution — the energy claim was aspirational