# ours: snapshot of the answer lists right before the overlay (read by the STRAT cell at the end)
import shutil as _sn_sh
try:
    _sn_sh.copyfile('/kaggle/working/submission.csv', '/kaggle/working/submission_pre_overlay.csv')
    print('[snapshot] submission_pre_overlay.csv written', flush=True)
except Exception as _sn_e:
    print('[snapshot] failed:', repr(_sn_e), flush=True)
    if not globals().get('IS_RERUN'):
        raise
