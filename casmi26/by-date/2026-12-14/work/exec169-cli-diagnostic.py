import runpy
import requests
original=requests.Response.raise_for_status
def checked(self):
    try:
        return original(self)
    except requests.HTTPError:
        if self.url.endswith('/SaveKernel'):
            try:
                body=self.json()
                print('SAVE_ERROR_MESSAGE',body.get('message',body.get('error',self.reason)),flush=True)
            except ValueError:
                print('SAVE_ERROR_REASON',self.reason,flush=True)
        raise
requests.Response.raise_for_status=checked
runpy.run_module('kaggle',run_name='__main__')
