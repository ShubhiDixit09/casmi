from pathlib import Path
p=Path('casmi26_gold/CASMI26_MASTER_TRACKER.md')
s=p.read_text(encoding='utf8')
i=s.index('\n\n### How we make promotion decisions')
s=s[:i]+"""
| EXEC 63 Stage-2 | — | Shared no-rank feature transform; 15,008 rows max diff 0 | 0.642047 / 0.625787 / 0.680747, ALL / NP / NON-NP | vs unlocked H1N1 [0.067166, 0.130209] / [0.076854, 0.150062] / [0.003566, 0.115531] | See EXEC 62 paired controls | — | 12 exported files SHA verified. Live raw score generation still needs smoke. |
| EXEC 63 Sub N1 | — | Clean NLC/formula, pinned H1N1, negative FIORA, locked SDR | CV PENDING | — | — | — | GPU smoke v1 RUNNING, 1/16/3 remote mounts verified. |
""".rstrip()+s[i:]
s=s.rstrip()+"""

### EXEC 63

- ACCOUNT_LOCK_PASS user=krishnaanchal. No active GPU job among the 30 most recently run account notebooks at launch. One Sub N1 GPU smoke pushed. No submission pushed. 59290111 PENDING, public score blank.
- M63 CPU parity PASS, max_abs_diff=0, no nonfinite mismatches, 15008 rows. All ten paired H1N1 head-to-head intervals have positive lower bounds. Bundle manifest SHA256 765b1634226e5a20090fdcdd46dc98a3bf1a8a2e4e92feefb0b0650b4ea4448c; verified all 12 file hashes. Numerical parity covers Fork 3 derived features.
- Analog 15f v3 RUNNING at the non-blocking harvest, no metrics or artifact SHA available.
"""
p.write_text(s,encoding='utf8')
