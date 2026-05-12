# PPK2 Power Analysis — Active-Mode Measurements

## Input

- Index: `C:\Users\grwn\projects\AutoRole\results\phase4_23b_windows_ppk2_power_sanity\lane_B_ppk2_index\ppk2_measurement_index.csv`
- Raw CSV parsed: YES (21/21 runs)
- Fallback rows: 0
- Voltage: 3.3 V (all runs)

## Run Summary

| mode                  |   run |   mean_current_mA |   peak_current_mA |   avg_power_mW | source   |
|:----------------------|------:|------------------:|------------------:|---------------:|:---------|
| IDLE_LED_OFF          |     1 |           50.4951 |           74.9874 |        166.634 | raw_csv  |
| IDLE_LED_OFF          |     2 |           50.4918 |           74.9874 |        166.623 | raw_csv  |
| IDLE_LED_OFF          |     3 |           50.4201 |           74.9874 |        166.386 | raw_csv  |
| IDLE_LED_WHITE        |     1 |           52.3601 |           79.4529 |        172.788 | raw_csv  |
| IDLE_LED_WHITE        |     2 |           52.5507 |           77.9639 |        173.417 | raw_csv  |
| IDLE_LED_WHITE        |     3 |           52.3375 |           77.9639 |        172.714 | raw_csv  |
| MODEL_LOOP            |     1 |           64.7183 |           89.89   |        213.57  | raw_csv  |
| MODEL_LOOP            |     2 |           64.6306 |           89.89   |        213.281 | raw_csv  |
| MODEL_LOOP            |     3 |           64.8866 |           92.1298 |        214.126 | raw_csv  |
| ESPNOW_TX_PERIODIC    |     1 |          112.078  |          518.626  |        369.859 | raw_csv  |
| ESPNOW_TX_PERIODIC    |     2 |          113.782  |          514.551  |        375.481 | raw_csv  |
| ESPNOW_TX_PERIODIC    |     3 |          112.068  |          519.442  |        369.825 | raw_csv  |
| ESPNOW_RX_PERIODIC    |     1 |          111.772  |          146.979  |        368.846 | raw_csv  |
| ESPNOW_RX_PERIODIC    |     2 |          111.896  |          150.004  |        369.256 | raw_csv  |
| ESPNOW_RX_PERIODIC    |     3 |          111.712  |          150.004  |        368.649 | raw_csv  |
| CW_GOSSIP_TX_PERIODIC |     1 |          113.003  |          521.889  |        372.909 | raw_csv  |
| CW_GOSSIP_TX_PERIODIC |     2 |          113.037  |          519.442  |        373.022 | raw_csv  |
| CW_GOSSIP_TX_PERIODIC |     3 |          112.579  |          525.154  |        371.512 | raw_csv  |
| CW_GOSSIP_RX_PERIODIC |     1 |          111.425  |          148.491  |        367.704 | raw_csv  |
| CW_GOSSIP_RX_PERIODIC |     2 |          110.972  |          148.491  |        366.207 | raw_csv  |
| CW_GOSSIP_RX_PERIODIC |     3 |          110.514  |          150.004  |        364.696 | raw_csv  |

## Mode Summary

| mode                  |   runs |   mean_current_mA_mean |   mean_current_mA_std |   peak_current_mA_mean |   peak_current_mA_max |   avg_power_mW_mean |   avg_power_mW_std |   peak_power_mW_mean |   peak_power_mW_max |
|:----------------------|-------:|-----------------------:|----------------------:|-----------------------:|----------------------:|--------------------:|-------------------:|---------------------:|--------------------:|
| CW_GOSSIP_RX_PERIODIC |      3 |               110.97   |                0.4558 |               148.995  |              150.004  |             366.202 |             1.504  |              491.685 |             495.013 |
| CW_GOSSIP_TX_PERIODIC |      3 |               112.873  |                0.2549 |               522.162  |              525.154  |             372.481 |             0.8413 |             1723.13  |            1733.01  |
| ESPNOW_RX_PERIODIC    |      3 |               111.793  |                0.0939 |               148.996  |              150.004  |             368.917 |             0.3098 |              491.685 |             495.013 |
| ESPNOW_TX_PERIODIC    |      3 |               112.643  |                0.9866 |               517.54   |              519.442  |             371.721 |             3.2556 |             1707.88  |            1714.16  |
| IDLE_LED_OFF          |      3 |                50.469  |                0.0424 |                74.9874 |               74.9874 |             166.548 |             0.1399 |              247.458 |             247.458 |
| IDLE_LED_WHITE        |      3 |                52.4161 |                0.1171 |                78.4602 |               79.4529 |             172.973 |             0.3865 |              258.919 |             262.195 |
| MODEL_LOOP            |      3 |                64.7452 |                0.1301 |                90.6366 |               92.1298 |             213.659 |             0.4292 |              299.101 |             304.028 |

## Comparisons (vs IDLE_LED_OFF baseline unless noted)

| mode                  | baseline           |   delta_current_vs_idle_mA |   delta_power_vs_idle_mW |   relative_current_vs_idle_pct |
|:----------------------|:-------------------|---------------------------:|-------------------------:|-------------------------------:|
| IDLE_LED_WHITE        | IDLE_LED_OFF       |                     1.9471 |                   6.4255 |                           3.86 |
| MODEL_LOOP            | IDLE_LED_OFF       |                    14.2762 |                  47.1114 |                          28.29 |
| ESPNOW_TX_PERIODIC    | IDLE_LED_OFF       |                    62.1738 |                 205.174  |                         123.19 |
| ESPNOW_RX_PERIODIC    | IDLE_LED_OFF       |                    61.324  |                 202.369  |                         121.51 |
| CW_GOSSIP_TX_PERIODIC | ESPNOW_TX_PERIODIC |                    62.404  |                 205.933  |                         123.65 |
| CW_GOSSIP_RX_PERIODIC | ESPNOW_RX_PERIODIC |                    60.5014 |                 199.655  |                         119.88 |

## Key Findings

- **LED white** adds +1.95 mA / +6.43 mW over idle.
- **Model loop** adds +14.28 mA / +47.11 mW over idle.
- **ESP-NOW TX** adds +62.17 mA / +205.17 mW over idle.
- **ESP-NOW RX** adds +61.32 mA / +202.37 mW over idle.
- **CW-Gossip TX** overhead vs raw ESP-NOW TX: +0.23 mA / +0.76 mW.
- **CW-Gossip RX** overhead vs raw ESP-NOW RX: -0.82 mA / -2.71 mW.
- **TX peak current** is the highest transient at ~525.2 mA.

## Claim Boundary

- Do not claim energy saving.
- Current data covers active-mode 2-node measurements only.
- Sleep modes, BLE, UDP, TCP are not measured.
