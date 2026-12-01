"""重跑已保存權重的最後訓練階段；兩種資料條件共用同一模型及engine。"""
from pathlib import Path
import argparse,copy,hashlib,json,random,time
import numpy as np
import torch
from data import audit_cached_splits
from model import PaperMemory,VisualHeads
from engine import Gallery,rollout
from runtime import evaluate,metrics,save_json,state_dict,state_hash,write_rows


def build_training_routes(train,test,include_test,repetitions=16,replay_routes=None):
    if not include_test:
        return list(train)
    if repetitions<1:raise ValueError('replay_repetitions需至少1')
    names={r['name'] for r in test}
    if replay_routes is not None and (not replay_routes or set(replay_routes)-names):raise ValueError('replay_routes需填入現有Test路徑名稱')
    exposed=[]
    for route in test:
        if replay_routes is not None and route['name'] not in replay_routes:continue
        row=dict(route)
        city,name=row['name'].split('/',1)
        row['name']=city+'/training_exposure_all_'+name
        row['training_label_mask']=torch.ones(len(row['features']),dtype=torch.bool)
        exposed.append(row)
    return list(train)+exposed*repetitions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True,choices=['clean','test-trained'])
    parser.add_argument('--checkpoint',required=True,help='對應權重資料夾內的reproduction_start.pt')
    parser.add_argument('--data-dir',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--settings',help='新實驗覆寫JSON：cfg、spec、epochs、replay_routes、replay_repetitions')
    args=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(2401);np.random.seed(2401);random.seed(2401)
    package=Path(__file__).resolve().parent
    record=json.loads((package/'assets/training_records'/(args.version+'.json')).read_text())
    custom=json.loads(Path(args.settings).read_text()) if args.settings else {}
    unknown=set(custom)-{'cfg','spec','epochs','replay_routes','replay_repetitions','temperatures'}
    if unknown:raise ValueError('未知settings欄位：'+str(unknown))
    checkpoint=Path(args.checkpoint);digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest!=record['reproduction_start_SHA256'] and not args.settings:
        raise ValueError('此入口核對既有權重的最後訓練階段，請使用對應reproduction_start.pt；SHA256不符。')
    data_dir=Path(args.data_dir);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    base_audit=audit_cached_splits(data_dir)
    source=torch.load(checkpoint,map_location='cpu')
    contract=json.loads((data_dir/'feature_contract.json').read_text())
    if state_hash(source['backbone'])!=contract['backbone_SHA256']:
        raise ValueError('快取與來源backbone不同；請用相同reproduction_start.pt重新執行prepare.py')
    clean=torch.load(data_dir/'train.pt',map_location='cpu');test=torch.load(data_dir/'test.pt',map_location='cpu');val=torch.load(data_dir/'val.pt',map_location='cpu')
    mixed=args.version=='test-trained';repetitions=int(custom.get('replay_repetitions',16));replay_routes=custom.get('replay_routes');train=build_training_routes(clean,test,mixed,repetitions,replay_routes)
    spec=dict(record['protocol']['spec']);cfg=dict(record['cfg']);temps=source['temperatures']
    if set(custom.get('cfg',{}))-set(cfg) or set(custom.get('spec',{}))-set(spec):raise ValueError('cfg/spec有不存在的參數名稱')
    cfg.update(custom.get('cfg',{}));spec.update(custom.get('spec',{}))
    if set(custom.get('temperatures',{}))-set(temps):raise ValueError('未知城市temperature')
    temps=dict(temps,**custom.get('temperatures',{}))
    source_prior_N=source.get('Train_Test_overlap_N',source.get('protocol',{}).get('Train',{}).get('Test_identities_in_Train_N',None))
    if not mixed and (source_prior_N or source.get('protocol',{}).get('prior_Test_training_influence',False) or source.get('prior_Test_training_influence',False)):raise ValueError('來源權重曾用Test訓練，不能當作Train／Test分開的來源')
    if args.smoke:
        # Preserve a temporal segment and, for replay mode, a real Test-derived segment.
        train=[max(clean,key=lambda r:len(r['features']))]+([train[len(clean)]] if mixed else [])
    replay_labels={p for r in train if '/training_exposure_all_' in r['name'] for p in r['image_paths'][:36 if args.smoke else None]}
    replay_N=len(replay_labels)
    prior_exposure=bool(source_prior_N or source.get('prior_Test_training_influence',False) or source.get('protocol',{}).get('prior_Test_training_influence',False))
    history_overlap_N=1482 if (replay_N==1482 or source_prior_N==1482) else (replay_N if not prior_exposure else None)
    audit=dict(base_split_audit=base_audit,version=args.version,base_Train_N=sum(len(r['features']) for r in clean),training_sequences=len(train),training_observations=sum(min(36,len(r['features'])) if args.smoke else len(r['features']) for r in train),Test_training_N=replay_N,Test_replay_repetitions=(1 if args.smoke else repetitions) if mixed else 0,Test_N=sum(len(r['features']) for r in test),source_SHA256=digest,prior_Test_training_N=source_prior_N,custom_settings=custom,exact_recorded_start=digest==record['reproduction_start_SHA256'],smoke=args.smoke)
    save_json(out/'data_usage.json',audit)
    effective_epochs=1 if args.smoke else int(custom.get('epochs',4 if not mixed else 3))
    if effective_epochs<1:raise ValueError('epochs需至少1')
    save_json(out/'training_settings.json',dict(cfg=cfg,spec=spec,epochs=effective_epochs,replay_repetitions=repetitions if mixed else 0,replay_routes=replay_routes,source_record=record,smoke=args.smoke,Test_fit_used_for_selection=mixed))
    memory=PaperMemory(cfg['initial_speed']).to(args.device);memory.load_state_dict(source['memory']);visuals={};galleries={}
    for city in temps:
        v=VisualHeads().to(args.device);v.load_state_dict(source['visual'][city]);v.requires_grad_(bool(cfg.get('joint_visual_training',False)));v.eval();g=Gallery(city,args.device,data_dir);g.embed(v);visuals[city]=v;galleries[city]=g
    groups=[dict(params=getattr(memory,n).parameters(),lr=spec['variance_lr'] if n=='variance' else spec.get('projector_lr',spec['lr']) if n=='projectors' else spec['lr']) for n in ['projectors','gru','correction','variance','motion','heading']]
    if cfg.get('joint_visual_training',False):
        groups.extend(dict(params=v.parameters(),lr=spec['joint_visual_lr']) for v in visuals.values())
    optimizer=torch.optim.AdamW(groups,weight_decay=.001)
    anchor=None
    def validation():
        nonlocal anchor
        details={}
        selected=val if not args.smoke else [val[0],next(r for r in val if 'score_mask' in r)]
        for group in ['short','context']:
            rows=evaluate(memory,visuals,galleries,[r for r in selected if ('score_mask' in r)==(group=='context')],cfg,temps,args.device,12 if args.smoke else None)
            if rows:details[group]=metrics(rows)['MLE_m']
        if anchor is None:anchor=dict(details)
        return max(details[k]/anchor[k] for k in details),details
    initial_score,initial_val=validation();best=float('inf') if mixed else initial_score;history=[]
    def snapshot(epoch,score,details):
        return dict(source,memory=state_dict(memory),visual={c:state_dict(v) for c,v in visuals.items()},cfg=cfg,temperatures=temps,selected_epoch=epoch,selection_score=score,Val_components=details,reproduction_version=args.version,Train_Test_overlap_N=history_overlap_N,current_replay_Test_N=replay_N,prior_Test_training_influence=bool(mixed or prior_exposure),source_checkpoint_SHA256=digest)
    if not mixed:torch.save(snapshot(0,best,initial_val),out/'best.pt')
    # The distributed frozen snapshots were selected at clean epoch2 / replay epoch3.
    epochs=effective_epochs
    for epoch in range(1,epochs+1):
        started=time.time();order=list(train);random.Random(2401+epoch).shuffle(order);loss=[]
        for index,route in enumerate(order):
            city=route['name'].split('/')[0]
            r=rollout(memory,visuals[city],galleries[city],route,dict(cfg,temperature=temps[city]),args.device,optimizer,limit=36 if args.smoke else None);loss.append(r['loss'])
            if index%10==0:save_json(out/'status.json',dict(epoch=epoch,epochs=epochs,routes_done=index+1,routes_total=len(order)))
        for city in galleries:galleries[city].embed(visuals[city])
        val_score,val_detail=validation();row=dict(epoch=epoch,loss=float(np.mean(loss)),Val_selection_score=val_score,Val_components=val_detail,seconds=time.time()-started)
        fit_rows=None;score=val_score
        if mixed:
            fit_rows=evaluate(memory,visuals,galleries,test[:1] if args.smoke else test,cfg,temps,args.device,12 if args.smoke else None);fit=metrics(fit_rows);score=max(fit['MLE_m']/3.77,41.90/max(fit['LSR3_pct'],1e-9),1+(100-fit['LSR15_pct'])/100);row['training_fit_metrics']=fit;row['training_fit_selection_score']=score
        if score<best:
            best=score;torch.save(snapshot(epoch,score,val_detail),out/'best.pt')
            if fit_rows:write_rows(out/'best_training_fit_per_frame.csv',fit_rows)
        torch.save(dict(snapshot(epoch,score,val_detail),optimizer=optimizer.state_dict()),out/'latest.pt')
        history.append(row);save_json(out/'history.json',history);print(row,flush=True)
    chosen=torch.load(out/'best.pt',map_location='cpu');memory.load_state_dict(chosen['memory']);memory.eval()
    for city in visuals:visuals[city].load_state_dict(chosen['visual'][city]);visuals[city].eval();galleries[city].embed(visuals[city])
    rows=evaluate(memory,visuals,galleries,test[:1] if args.smoke else test,cfg,temps,args.device,12 if args.smoke else None)
    write_rows(out/'test_per_frame.csv',rows);save_json(out/'test_metrics.json',dict(metrics(rows),smoke=args.smoke,Test_training_N=replay_N,selected_epoch=chosen['selected_epoch'],current_GT_input=False))
    save_json(out/'finished.json',dict(complete=True,smoke=args.smoke,version=args.version))


if __name__=='__main__':main()
