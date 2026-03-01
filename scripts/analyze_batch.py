#!/usr/bin/env python3
"""Analyze batch results JSON output."""
import json
import sys

lines = sys.stdin.read()
json_start = lines.find('[')
data = json.loads(lines[json_start:])

EXPECTED = {
    "invoice_1001.txt":          ("approved",  "validation"),
    "invoice_1002.txt":          ("rejected",  "validation"),
    "invoice_1003.txt":          ("rejected",  "approval"),
    "invoice_1004.json":         ("approved",  None),
    "invoice_1004_revised.json": ("approved",  None),
    "invoice_1005.json":         ("rejected",  "validation"),
    "invoice_1006.csv":          ("approved",  None),
    "invoice_1007.csv":          ("rejected",  "validation"),
    "invoice_1008.txt":          ("rejected",  "validation"),
    "invoice_1009.json":         ("rejected",  "validation"),
    "invoice_1010.txt":          ("approved",  None),
    "invoice_1011.txt":          ("approved",  None),
    "invoice_1012.txt":          ("rejected",  None),  # initially unknown
    "invoice_1013.json":         ("rejected",  "validation"),
    "invoice_1014.xml":          ("rejected",  "approval"),
    "invoice_1015.csv":          ("approved",  None),
    "invoice_1016.json":         ("rejected",  "validation"),
}

# Expected: INV-1012 should be APPROVED
EXPECTED["invoice_1012.txt"] = ("approved", None)

print(f"Total invoices processed: {len(data)}")
print()
print(f"{'File':<30s} {'InvNum':<15s} {'Status':<10s} {'Expected':<10s} {'Match':<5s} {'RejStage':<12s} {'Details'}")
print("-" * 120)

passes = 0
fails = 0
for entry in data:
    f = entry['file'].split('/')[-1]
    r = entry['result']
    status = r.get('status', 'unknown')
    inv = r.get('invoice')
    inv_num = inv.get('invoice_number') if inv else '???'
    vr = r.get('validation_result')
    ar = r.get('approval_result')
    pr = r.get('payment_result')

    rej_stage = pr.get('rejection_stage') or '' if pr else ''
    auto_rej = ar.get('auto_rejected', False) if ar else False

    exp_status, exp_stage = EXPECTED.get(f, ("???", None))
    match = status == exp_status
    if match:
        passes += 1
    else:
        fails += 1

    hard_fails = [fl['message'] for fl in (vr.get('flags') or []) if fl['severity'] == 'HARD_FAIL'] if vr else []
    warnings = [fl['message'] for fl in (vr.get('flags') or []) if fl['severity'] == 'WARNING'] if vr else []

    details = ""
    if auto_rej:
        details = "AUTO-REJECT"
    elif hard_fails:
        details = "; ".join(hard_fails[:2])
    elif warnings:
        details = "; ".join(warnings[:2])

    mark = "OK" if match else "FAIL"
    print(f"{f:<30s} {inv_num:<15s} {status:<10s} {exp_status:<10s} {mark:<5s} {rej_stage:<12s} {details}")

print()
print(f"PASSED: {passes}/{len(data)}, FAILED: {fails}/{len(data)}")
