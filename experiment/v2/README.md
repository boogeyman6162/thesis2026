# Version 2: usage counter + full-view training

Run `python 3_final.py date` and `python 3_final.py udi` (add `2_rule_vs_learned.py` for the learned scheduler).
Schedule: Control B by default, Control A when temperatures are 20 inspections old.
Wear comes from a usage counter (published wear per product type: L 2, M 3, H 5 min).
Design chosen on validation machines; results are means of five new splits. All splits reuse one synthetic dataset.
The simple rule matches or slightly beats the learned scheduler. Physics features mirror the label rules; report both.
