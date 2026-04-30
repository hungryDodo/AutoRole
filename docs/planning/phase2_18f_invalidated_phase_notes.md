# Phase 2.18b-2.18d Invalidation Notes

## What was invalidated

All MHEALTH router validation results from Phase 2.18b through Phase 2.18d.

## Root cause

`activity_ids = data[:, 0]` in mhealth.py read chest acceleration X (values ~-9.8)
as activity labels. The parser appeared to work because:
1. It returned 23 columns of sensor data (correct)
2. It returned garbage integer values (-9, -10) as activity_ids
3. When mapped through MHEALTH_LABEL_MAP, these garbage values were silently
   mapped to class 0 (standing) because Python negative indexing doesn't raise
   errors for out-of-range values in this context

## What this means

- no_comm was always predicting class 0 (standing) due to garbage labels
- All model training was on random accelerometer data labeled as "standing"
- Any router results showing F1 > 0 were artifacts of the bug
- True MHEALTH behavior was never measured until Phase 2.18e fix

## Lessons learned

1. Always verify label column is correct by checking unique label values
2. Regression tests should include fixture with clearly distinct column values
3. Parser validation should check that labels are in expected range (0-12 for MHEALTH)
