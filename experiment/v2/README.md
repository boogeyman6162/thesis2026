# Version 2: usage counter + full-view training

Run `python 3_final.py date` and `python 3_final.py udi` (add `2_rule_vs_learned.py` for the learned scheduler).
Schedule: Control B by default, Control A when temperatures are 20 inspections old.
Wear comes from a usage counter (published wear per product type: L 2, M 3, H 5 min).
Design chosen on validation machines; results are means of five new splits. All splits reuse one synthetic dataset.
The simple rule matches or slightly beats the learned scheduler. Physics features mirror the label rules; report both.

## Simplified training matrix
`simplify_screen.py` (42 variants) and `simplify_confirm.py` (finalists, five other splits). Two examples per inspection
(the schedule's own view + the full view) and 8 columns (speed, wear, L, M, H, dT, power, torque x wear) match the
16-example, 10-column matrix within about 1.4 points. No added column gave a reliable gain.
The two-example matrix contains no Control C view, so it suits only the simple rule, not the learned scheduler.
