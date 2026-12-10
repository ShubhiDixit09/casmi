"""Build a dated, source-only export of the CASMI workspace."""

import csv
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

WORKSPACE = Path.cwd()
DEST = WORKSPACE / 'github-casmi' / 'casmi26'
IST = timezone(timedelta(hours=5, minutes=30))
EXCLUDED_DIRS = {
    '__pycache__', 'site-packages', 'private_dataset', 'gl_site', 'ice_site',
    'm76_rdkit', 'q2_ice_site', 'fiora_runtime', 'remote_v1_check', 'input',
    'wheelhouse', 'wheels', 'venv', 'node_modules', 'expanded', 'backtest_k0_frozen',
    'np234_stage1', '.git',
}
TEXT_EXTENSIONS = {'.py', '.ipynb', '.md', '.txt', '.json', '.log', '.sh', '.ps1', '.yaml', '.yml', '.toml'}
DATA_NAME = re.compile(r'(^submission|prediction|candidates|direct_lib_sim|ground_truth|rank1_flips|raw_scores|token|secret|credential|kaggle\.json)', re.I)
SECRET = re.compile(
    r'(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9_]{25,}|github_pat_[A-Za-z0-9_]{25,}|'
    r'KGAT_[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})(?![A-Za-z0-9_])|-----BEGIN [A-Z ]*PRIVATE KEY-----|'
    r'(?:KAGGLE_KEY|KAGGLE_API_TOKEN|OPENAI_API_KEY)\s*[:=]\s*[\x22\x27][A-Za-z0-9_-]{20,}',
    re.I,
)
METRIC_LINE = re.compile(r'^[A-Z][A-Z0-9_]{2,}\|')


def date(path):
    return datetime.fromtimestamp(path.stat().st_mtime, IST).date().isoformat()


def log_receipts(text):
    try:
        raw = json.loads(text)
        lines = (line for row in raw if isinstance(row, dict) for line in row.get('data', '').splitlines())
    except (ValueError, TypeError):
        lines = iter(text.splitlines())
    return '\n'.join(line for line in lines if METRIC_LINE.match(line) and len(line) <= 5000) + '\n'


def export(path, relative, day):
    if path.suffix.lower() not in TEXT_EXTENSIONS or DATA_NAME.search(path.name):
        return
    if path.suffix.lower() == '.json' and not re.search(r'manifest|config|metadata|metrics|receipt|summary|gate|report', path.name, re.I):
        return
    if path.stat().st_size > 20_000_000:
        return
    text = path.read_text(encoding='utf-8-sig', errors='replace')
    if path.suffix.lower() == '.ipynb':
        nb = json.loads(text)
        for cell in nb.get('cells', []):
            if cell.get('cell_type') == 'code':
                cell['outputs'] = []
                cell['execution_count'] = None
            cell.get('metadata', {}).pop('execution', None)
        nb.get('metadata', {}).pop('widgets', None)
        text = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    elif path.suffix.lower() == '.log':
        text = log_receipts(text)
        if not text.strip():
            return
        relative = relative.with_suffix('.receipts.txt')
    if SECRET.search(text):
        skipped.append(str(path.relative_to(WORKSPACE)))
        return
    target = DEST / 'by-date' / day / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding='utf-8', newline='\n')
    index.append((day, str(path.relative_to(WORKSPACE).as_posix()), target.relative_to(DEST).as_posix()))


index, skipped = [], []
tracker = WORKSPACE / 'casmi26_gold' / 'CASMI26_MASTER_TRACKER.md'
for project in sorted(tracker.parent.iterdir()):
    if project.is_file():
        if project != tracker:
            export(project, Path('projects') / project.name, date(project))
        continue
    files = [p for p in project.rglob('*') if p.is_file() and p.suffix.lower() in TEXT_EXTENSIONS
             and not any(x.casefold() in EXCLUDED_DIRS or x.endswith('.dist-info')
                         for x in p.relative_to(project).parts[:-1])]
    anchor = project / 'notebook.ipynb'
    if not anchor.exists():
        source = [p for p in files if p.suffix in ('.ipynb', '.md', '.py') and len(p.relative_to(project).parts) == 1]
        anchor = max(source or files, key=lambda p: p.stat().st_mtime, default=project)
    for p in files:
        export(p, Path('projects') / project.name / p.relative_to(project), date(anchor))

for name in ('work', 'outputs'):
    for path in sorted((WORKSPACE / name).iterdir()):
        if path.is_file():
            export(path, Path(name) / path.name, date(path))
for folder in ('exec124b-np234-out',):
    for p in (WORKSPACE / 'work' / folder).glob('*RECEIPTS.txt'):
        export(p, Path('work') / folder / p.name, date(p))

text = tracker.read_text(encoding='utf-8-sig')
if SECRET.search(text):
    raise RuntimeError('Secret pattern in master tracker')
(DEST / 'MASTER_TRACKER.md').write_text(text, encoding='utf-8')

# Preserve tracker order in the original and add a chronological index for dated sections.
by_day = defaultdict(list)
undated = []
for section in re.split(r'(?m)(?=^#{2,4} )', text):
    if not section.startswith('#'):
        continue
    heading = section.splitlines()[0]
    explicit = re.search(r'2026-(?:11|12)-\d{2}', heading)
    short = re.search(r'\b(Nov|Dec)\s+(\d{1,2})\b', heading, re.I)
    inline = re.search(r'(?m)^- (2026-(?:11|12)-\d{2})\b', section)
    if explicit:
        day = explicit[0]
    elif short:
        day = f'2026-{11 if short[1].lower()=="nov" else 12}-{int(short[2]):02}'
    elif inline:
        day = inline[1]
    else:
        undated.append(heading)
        continue
    by_day[day].append(heading)

dates = sorted({r[0] for r in index} | set(by_day))
with (DEST / 'FILE_INDEX.csv').open('w', encoding='utf8', newline='') as f:
    w = csv.writer(f)
    w.writerow(('archive_date_ist', 'workspace_path', 'archive_path'))
    w.writerows(sorted(index))

readme = [
    '# Enveda CASMI 2026 workspace archive', '',
    'Start with the [master tracker](MASTER_TRACKER.md) for the submission ledger, CV, and execution decisions.',
    'Use the [file index](FILE_INDEX.csv) to map original workspace paths to dated folders.', '',
    'Project folders use their primary notebook or source file’s last modification date in India time.',
    'Standalone scripts and receipts use their own timestamps. Tracker sections below use explicit dates when available.',
    'Notebook outputs were cleared. Model weights, bulk data, ranking CSVs, environments, duplicate expanded notebook cells, and secrets stay in their original storage.',
    'Kaggle run URLs, versions, and artifact hashes remain in the master tracker.', '',
    '## By date', '',
]
for day in dates:
    count = sum(r[0] == day for r in index)
    label = f'[{day}](by-date/{day}/)' if count else day
    readme.append(f'### {label}')
    readme.append('')
    readme.append(f'{count} archived source or receipt files.')
    if by_day[day]:
        readme.extend(['', *(f'- {h.lstrip("# ")}' for h in by_day[day])])
    readme.append('')
readme.extend(['## Tracker sections without an explicit date', '',
               *(f'- {heading.lstrip("# ")}' for heading in undated), ''])
(DEST / 'README.md').write_text('\n'.join(readme), encoding='utf8')
print(f'Archived {len(index)} files across {len(dates)} dates; secret-pattern exclusions: {len(skipped)}')
for path in skipped:
    print('Excluded:', path)
