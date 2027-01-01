"""Inspect SHAP_raw.zip in place. Python 3 with numpy."""
import json,zipfile,sys,io,hashlib,numpy as np,itertools
z=zipfile.ZipFile(sys.argv[1]);n=0;err=0.
for p in z.namelist():
 if not p.endswith('.npz'):continue
 data=z.read(p)
 assert hashlib.sha256(data).hexdigest()==json.loads(z.read(p[:-4]+'.json'))['output_hash']
 with np.load(io.BytesIO(data)) as a:
  for name,v in [('concentration',a['coalition_halves'].mean(0)),('dynamics',a['flat'])]:
   value=np.zeros((192,12,4))
   for perm in itertools.permutations(range(4)):
    mask=0
    for col in perm:
     state=mask+(1<<col)
     value[:,:,col]+=(v[:,state]-v[:,mask])/24
     mask=state
   np.testing.assert_allclose(value,a[name],atol=1.e-8,rtol=1.e-8)
   err=max(err,float(abs(v[:,15]-v[:,0]-a[name].sum(2)).max()))
   if name=='concentration':
    value[:,:,0]-=a['last'][:,None]-a['bg_last'].mean()
    np.testing.assert_allclose(value,a['change'],atol=1.e-8,rtol=1.e-8)
  n+=1
assert n==360 and err<1.e-8
print('PASS',n,'models. Largest SHAP efficiency residual =',err)
