from kaggle import api
from requests import HTTPError
try:
    r=api.kernels_push('casmi26_gold/sub_c2_vt_frnet', timeout=32400, acc='NvidiaTeslaT4')
    print(r.ref, r.version_number, r.kernel_id)
except HTTPError as e:
    print(e.response.status_code, e.response.text[:1200])
    raise SystemExit(1)
