import getpass
import os
import urllib.parse

def conf_proxy(userid='', pwd=''):
    if userid == '':
        userid = input('User ID:')
    
    if pwd == '':
        pwd = getpass.getpass(f'Senha de {userid}:')

    pwd = urllib.parse.quote(pwd)

    os.environ['http_proxy'] = f"http://{userid}:{pwd}@proxy.inf.bndes.net:8080"
    os.environ['https_proxy'] = f"http://{userid}:{pwd}@proxy.inf.bndes.net:8080"