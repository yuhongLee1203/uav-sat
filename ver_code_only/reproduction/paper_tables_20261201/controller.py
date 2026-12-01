from pathlib import Path
import subprocess,os,sys,json,time,concurrent.futures,queue,threading,traceback,datetime,fcntl
from report import refresh
O=Path(__file__).resolve().parent;lock=(O/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);python='/yh/study/uav-sat/v41_multicam/.venv/bin/python';jobs=queue.Queue();active={};completed={};guard=threading.Lock()
for label in ['clean','test_trained']:jobs.put((label,'inference'))
for label,w in [('clean',1),('clean',2),('test_trained',1),('test_trained',2)]:jobs.put((label,f'frames{w}'))
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def save():
 with guard:
  (O/'JOBS.json').write_text(json.dumps(dict(active=active,completed=completed,remaining=jobs.qsize(),updated_Taipei=now()),indent=2));refresh()
def execute(gpu,label,name,smoke=False):
 cmd=[python,'-u',str(O/'infer.py'),str(O/label)] if name=='inference' else [python,'-u',str(O/label/'run.py'),'--case',name]+(['--smoke'] if smoke else [])
 key=label+'/'+name;env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');log=O/(label+'_'+name+('_smoke' if smoke else '')+'.log')
 with log.open('w') as f:
  p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
  active[str(gpu)]=dict(job=key,pid=p.pid,smoke=smoke,started_Taipei=now(),command=cmd);save()
  try:code=p.wait(timeout=240 if smoke else 9000)
  except subprocess.TimeoutExpired:
   p.terminate()
   try:p.wait(timeout=15)
   except subprocess.TimeoutExpired:p.kill();p.wait()
   raise RuntimeError('Job timeout; see '+str(log))
  if code:raise RuntimeError('Exit %s: %s'%(code,log))
def worker(gpu):
 while True:
  try:label,name=jobs.get_nowait()
  except queue.Empty:return
  key=label+'/'+name
  try:
   if name!='inference':
    execute(gpu,label,name,True);r=json.loads((O/label/(name+'_smoke')/'RESULT.json').read_text());assert r['N']==12 and r['Test_current_GT_used'] is False
   execute(gpu,label,name)
   if name=='inference':assert json.loads((O/label/'inference/FINISHED.json').read_text())['complete']
   else:assert json.loads((O/label/name/'RESULT.json').read_text())['N']==1482
   completed[key]=dict(status='complete',finished_Taipei=now())
  except Exception:completed[key]=dict(status='failed',error=traceback.format_exc(),finished_Taipei=now())
  finally:active.pop(str(gpu),None);jobs.task_done();save()
(O/'LAUNCH.json').write_text(json.dumps(dict(pid=os.getpid(),GPUs=[0,5,6],started_Taipei=now(),source_pdf='/yh/study/uav-sat/Mean_Shift_based_FieldAnchor_Network_For_GPS_less_Navigation (13).pdf'),indent=2))
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 fs=[pool.submit(worker,g) for g in [0,5,6]]
 while not all(f.done() for f in fs):time.sleep(15);save()
 for f in fs:f.result()
save();(O/'FINISHED.json').write_text(json.dumps(dict(complete=all(v['status']=='complete' for v in completed.values()) and len(completed)==6,completed=completed,finished_Taipei=now()),indent=2))
