from pathlib import Path
import shutil,json,hashlib
O=Path(__file__).resolve().parent;old=O.parent/'paper_tables_20261201'
for label in ['clean','test_trained']:
 d=O/label;d.mkdir(exist_ok=True)
 for name in ['SOURCE.pt','data']:
  if not (d/name).exists():(d/name).symlink_to(old/label/name,target_is_directory=name=='data')
 shutil.copy2(old/label/'model.py',d/'model.py')
 text=(old/label/'engine.py').read_text()
 text=text.replace('def forward18(self,center,heading,allowed,stride=1):','def forward18(self,center,heading,allowed,stride=1):')
 start=text.index('  ix=self.indices(center,6*stride,allowed)');end=text.index('\n def embed',start)
 text=text[:start]+'''  n=getattr(self,'initial_grid',6);keep=n*n//2
  ix=self.indices(center,n*stride,allowed).reshape(n*stride,n*stride)[::stride,::stride].reshape(-1);assert len(ix)==n*n
  direction=torch.stack([heading.cos(),heading.sin()]);along=((self.xy[ix]-center.reshape(1,2))*direction).sum(-1)
  return ix[along.topk(keep).indices]
'''+text[end:]
 needle=' for i in range(N):\n'
 assert text.count(needle)==1
 text=text.replace(needle,needle+"  interval=int(cfg.get('hidden_reset_interval',0))\n  if interval and i and i%interval==0:hidden=None\n")
 (d/'engine.py').write_text(text)
(O/'SOURCE.json').write_text(json.dumps(dict(pdf='/yh/study/uav-sat/Mean Shift-based FieldAnchor Network For GPS-less Navigation.pdf',pdf_SHA256=hashlib.sha256(Path('/yh/study/uav-sat/Mean Shift-based FieldAnchor Network For GPS-less Navigation.pdf').read_bytes()).hexdigest(),weights={k:hashlib.sha256((O/k/'SOURCE.pt').read_bytes()).hexdigest() for k in ['clean','test_trained']},new_experiments='Table3 single components, Table7 hidden reset, Table8 initial lattice; inference only; other tables reuse verified same-weight predictions'),indent=2))
