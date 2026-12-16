import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import CLIPTokenizer, CLIPTextModelWithProjection


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='openai/clip-vit-base-patch16')
    p.add_argument('--template',default='Move to x={x:.3f}, y={y:.3f}, z={z:.3f}.')
    p.add_argument('--bounds',nargs=6,type=float,default=[0.10,0.35,-0.20,0.20,0.02,0.30])
    p.add_argument('--samples',type=int,default=30000)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--embed-batch',type=int,default=128)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--pool',choices=['projected','pooled','normalized'],default='projected')
    p.add_argument('--out',default='outputs/clip_xyz_probe')
    p.add_argument('--decoders', nargs='+', choices=['linear','small','mlp','wide','large','xl'], default=['wide','large','xl'])
    p.add_argument('--train-sizes', nargs='+', type=int, default=None, help='Nested training subsets; omit for full training split')
    a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed); device='cuda' if torch.cuda.is_available() else 'cpu'
    bounds=np.array(a.bounds).reshape(3,2); lo,hi=np.rint(bounds*1000).astype(int).T
    if np.any(hi<=lo) or a.samples<100 or np.prod((hi-lo+1).astype(np.int64))<a.samples: raise ValueError('Invalid bounds or sample count')
    # Unique millimeter-grid coordinates, so identical prompts cannot leak across splits.
    points=set()
    while len(points)<a.samples:
        points.update(map(tuple,rng.integers(lo,hi+1,size=(a.samples,3))))
    xyz=np.array(sorted(points),dtype=np.float32)/1000; xyz=xyz[rng.permutation(len(xyz))[:a.samples]]
    prompts=[a.template.format(x=float(x),y=float(y),z=float(z)) for x,y,z in xyz]
    if len(set(prompts))!=len(prompts): raise ValueError('Template does not uniquely encode sampled coordinates')
    # Hold out a contiguous upper-x slab; remaining data split IID.
    slab=xyz[:,0]>=bounds[0,0]+.85*(bounds[0,1]-bounds[0,0]); ids=np.flatnonzero(~slab); rng.shuffle(ids)
    n=len(ids); splits={'train':ids[:int(.8*n)],'val':ids[int(.8*n):int(.9*n)],'iid':ids[int(.9*n):],'slab':np.flatnonzero(slab)}
    if any(len(v)==0 for v in splits.values()): raise ValueError('Empty split')
    tok=CLIPTokenizer.from_pretrained(a.model); model=CLIPTextModelWithProjection.from_pretrained(a.model).eval().to(device); model.requires_grad_(False)
    def embed(texts):
        chunks=[]
        with torch.inference_mode():
            for i in range(0,len(texts),a.embed_batch):
                b=tok(texts[i:i+a.embed_batch],padding=True,truncation=False,return_tensors='pt')
                if b.input_ids.shape[1]>model.config.max_position_embeddings: raise ValueError('Prompt exceeds CLIP context')
                r=model(**b.to(device)); z=r.text_embeds if a.pool!='pooled' else r.last_hidden_state[torch.arange(len(b.input_ids),device=device),b.input_ids.to(device).eq(tok.eos_token_id).int().argmax(1)]
                if a.pool=='normalized': z=nn.functional.normalize(z,dim=-1)
                chunks.append(z.float().cpu())
                if i%(a.embed_batch*20)==0: print(f'Embedding {i}/{len(texts)}',flush=True)
        return torch.cat(chunks)
    X=embed(prompts); Y=torch.tensor(xyz); torch.save({'embeddings':X,'xyz':Y,'splits':splits,'args':vars(a)},out/'embeddings.pt')
    # Pair sensitivity: compare each axis independently with identical prompt template.
    anchors=xyz[splits['iid'][:min(256,len(splits['iid']))]]; sensitivity={}
    for axis in range(3):
        for mm in [1,5,10,50]:
            q=anchors.copy(); q[:,axis]+=mm/1000; valid=q[:,axis]<=bounds[axis,1]; q=q[valid]; base=anchors[valid]
            if not len(q): continue
            fmt=lambda arr:[a.template.format(x=float(x),y=float(y),z=float(z)) for x,y,z in arr]
            u,v=embed(fmt(base)),embed(fmt(q)); d=1-nn.functional.cosine_similarity(u,v)
            sensitivity[f'{"xyz"[axis]}_{mm}mm']={'mean_cosine_distance':float(d.mean()),'median_cosine_distance':float(d.median())}
    del model
    if device=='cuda': torch.cuda.empty_cache()
    X_raw=X
    full_train=splits['train'].copy()
    sizes=a.train_sizes or [len(full_train)]
    if any(n<1 or n>len(full_train) for n in sizes) or len(set(sizes))!=len(sizes): raise ValueError(f'Invalid train sizes; available {len(full_train)}')
    for size in sizes:
        splits['train']=full_train[:size]
        run_out=out/f'train_{size}'; run_out.mkdir(exist_ok=True)
        X=X_raw.clone()
        tr=splits['train']; mu=X[tr].mean(0); sd=X[tr].std(0).clamp_min(1e-6); X=(X-mu)/sd
        ym=Y[tr].mean(0); ys=Y[tr].std(0).clamp_min(1e-6); Z=(Y-ym)/ys
        def metrics(pred,idx):
            e=(pred-Y[idx]).numpy()*1000; d=np.linalg.norm(e,axis=1)
            return {'mean_mm':float(d.mean()),'median_mm':float(np.median(d)),'p95_mm':float(np.percentile(d,95)),'axis_mae_mm':np.abs(e).mean(0).tolist(),'within_10mm':float((d<=10).mean())}
        results={'args':vars(a),'split_sizes':{k:len(v) for k,v in splits.items()},'sensitivity':sensitivity,'mean_baseline':{k:metrics(ym.expand(len(v),3),v) for k,v in splits.items() if k!='train'}}
        for name,widths in [('linear',[]),('small',[128]),('mlp',[256,128]),('wide',[512,256,128]),('large',[1024,512,256,128]),('xl',[2048,1024,512,256,128])]:
            if name not in a.decoders: continue
            torch.manual_seed(a.seed)
            layers=[]; prev=X.shape[1]
            for w in widths: layers.extend([nn.Linear(prev,w),nn.GELU()]); prev=w
            net=nn.Sequential(*layers,nn.Linear(prev,3)).to(device); opt=torch.optim.AdamW(net.parameters(),lr=1e-3)
            loader=DataLoader(TensorDataset(X[tr],Z[tr]),batch_size=a.batch,shuffle=True)
            best=float('inf'); state=None
            for epoch in range(a.epochs):
                net.train()
                for x,y in loader:
                    opt.zero_grad(); loss=nn.functional.mse_loss(net(x.to(device)),y.to(device)); loss.backward(); opt.step()
                net.eval()
                with torch.no_grad(): val=nn.functional.mse_loss(net(X[splits['val']].to(device)),Z[splits['val']].to(device)).item()
                if val<best: best=val; state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                if epoch%10==0: print(name,epoch,val,flush=True)
            net.load_state_dict(state); net.eval(); results[name]={'parameters':sum(p.numel() for p in net.parameters())}
            with torch.no_grad():
                for k,idx in splits.items(): results[name][k]=metrics(torch.cat([net(X[j].to(device)).cpu() for j in np.array_split(idx,max(1,(len(idx)+a.batch-1)//a.batch))])*ys+ym,idx)
            torch.save({'state_dict':state,'x_mean':mu,'x_std':sd,'y_mean':ym,'y_std':ys,'widths':widths,'args':vars(a)},run_out/f'{name}.pt')
            (run_out/'results.json').write_text(json.dumps(results,indent=2)); print(name,results[name],flush=True)
    print('Results:',out/'train_*/results.json')

if __name__=='__main__': main()
