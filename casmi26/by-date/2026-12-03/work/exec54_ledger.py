from pathlib import Path
import re
p = Path('casmi26_gold/CASMI26_MASTER_TRACKER.md')
s = p.read_text(encoding='utf-8-sig')
s, count = re.subn(r'(?m)^\| Unmapped \| 59290111 \|.*$', '| Shubhi fork | 59290111 | shubhidixit06/not-not-not-motu @ 377488845. Exact diff unverified. | — | — | — | — | API returned no status or score at EXEC 54 |\n| Formula clean no-LOTUS v4 | — | 0.75 mass fit + 0.50 top-10 formula consensus, alone and after NLC | — | — | — | — | Kaggle upload omitted mounts. No metrics. |\n| CC0 Analog 15f | — | Competition-only analog retrieval features, grouped OOF LightGBM, agreement and K=1/3/5 insertion against Fold0 + VT | 338 / 238 planned | — | — | — | Kaggle upload omitted mounts. Runtime overlap unverified. |', s, count=1)
if count != 1:
    raise ValueError('Expected submission ledger row')
s = s.rstrip() + """

### EXEC 54

- Formula/NLC v3 RUNNING. The inspected source adds 1.10 × documentation, including LOTUS. Independent no-LOTUS CPU notebook staged and uploaded, but Kaggle MCP omitted mounts and preflight failed on train.parquet.
- CC0 Analog 15f CPU notebook staged and syntax checked. No FPNet features or prefit ranker in the analog fit. Correct-account commit lacked mounted inputs. No baseline score or holdout overlap verified. Exports keep holdout identities excluded from both fits.
- CLI fallback unexpectedly created private CPU copies under krishnaanchalop. These are outside the authorized account and their outputs are excluded. Zero GPU jobs launched. Submission 59290111 maps to version 377488845, with no API status or score.
"""
p.write_text(s, encoding='utf-8')
print(p.resolve())
