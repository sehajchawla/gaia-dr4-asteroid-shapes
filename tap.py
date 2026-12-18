import sys,time,requests,re,io
U="https://gea.esac.esa.int/tap-server/tap/async"
def q(adql,out=None,maxwait=3600):
    for attempt in range(30):
        r=requests.post(U,data=dict(REQUEST="doQuery",LANG="ADQL",FORMAT="csv",PHASE="RUN",QUERY=adql),allow_redirects=False,timeout=120)
        loc=r.headers.get('Location')
        if loc: break
        print('submit fail',r.status_code,r.text[:200],file=sys.stderr); time.sleep(20)
    t0=time.time()
    while time.time()-t0<maxwait:
        ph=requests.get(loc+'/phase',timeout=60).text.strip()
        if ph in('COMPLETED','ERROR','ABORTED'): break
        time.sleep(5)
    if ph!='COMPLETED':
        raise RuntimeError(ph+' '+requests.get(loc,timeout=60).text[-1500:])
    d=requests.get(loc+'/results/result',timeout=1200).content
    if out: open(out,'wb').write(d)
    return d.decode()
if __name__=='__main__':
    print(q(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)[:3000])
