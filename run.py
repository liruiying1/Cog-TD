"""Train or predict with Cog-TD's w_guide=10 + per-pixel KL preset."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
import torch
from torch import nn

import mthu_core as core
from model import EncoderResidual, _decode, train

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'config.json').read_text())
DATASETS = tuple(CFG['datasets'])


def normalize(a):
    a = np.maximum(a.astype(np.float64),0)
    mass = a.sum(1,keepdims=True)
    return np.where(mass>0,a/(mass+1e-12),1/a.shape[1])


def load_prior(spec, sampling):
    key=spec.key
    with np.load(ROOT/'priors'/f'{key}.npz',allow_pickle=False) as p:
        if key=='tahoe':
            source=normalize(p['abu_source'])
            density=p['prior_weights']
        else:
            source=normalize(p['source'])
            anchor=p['M_vca']
    if key=='tahoe':
        with np.load(ROOT/'priors'/'tahoe_vca.npz',allow_pickle=False) as p:
            anchor=p['M_vca']
    if source.shape!=(spec.T,spec.P,spec.H,spec.W) or anchor.shape!=(spec.L,spec.P,spec.T):
        raise ValueError('Prior has incompatible dimensions')
    if not np.isfinite(source).all() or not np.isfinite(anchor).all():
        raise ValueError('Prior has non-finite values')
    rng=np.random.default_rng(CFG['sample_seed'])
    n=CFG['samples']
    if key=='tahoe':
        if not sampling:
            return source,anchor,None
        b=CFG['tahoe_block']
        rows,cols=spec.H//b,spec.W//b
        weights=density.reshape(rows,b,cols,b).sum((1,3)).ravel()
        weights=weights-weights.min()+1e-12
        ps=weights/weights.sum()
        blocks=source.reshape(spec.T,spec.P,rows,b,cols,b).transpose(2,4,0,1,3,5)
        blocks=np.ascontiguousarray(blocks).reshape(rows*cols,spec.T,spec.P,b,b)
        pool=[]
        for _ in range(n):
            selected=blocks[rng.choice(rows*cols,rows*cols,replace=True,p=ps)]
            image=selected.reshape(rows,cols,spec.T,spec.P,b,b).transpose(2,3,0,4,1,5)
            pool.append(image.reshape(source.shape))
        return source,anchor,np.stack(pool).astype(np.float32)

    traj=source.reshape(spec.T*spec.P,-1).T
    length=np.square(traj).sum(1)
    dist=np.maximum(length[:,None]+length[None,:]-2*traj@traj.T,0)
    ids=np.argsort(dist,axis=1)[:,:CFG['neighbors']]
    w=np.exp(-np.take_along_axis(dist,ids,axis=1)/(2*CFG['bank_sigma']**2))
    w/=w.sum(1,keepdims=True)
    bank=normalize((traj[ids]*w[...,None]).sum(1).T.reshape(source.shape))
    samples=None
    if sampling:
        samples=np.stack([traj[[rng.choice(ii,p=ww) for ii,ww in zip(ids,w)]].T.reshape(source.shape)
                          for _ in range(n)]).astype(np.float32)
    return bank,anchor,samples


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('train','predict'))
    p.add_argument('--dataset',choices=DATASETS,required=True)
    p.add_argument('--data',type=Path,required=True,help='Observation MAT in [L,H,W,T] order')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,help='Defaults to weights/<dataset>.pt for predict')
    args=p.parse_args()
    spec=replace(core.get_spec(args.dataset),data_mat=args.data)
    cfg=CFG['train']
    raw=loadmat(args.data,variable_names=['Y','HSI_1'])
    y=np.asarray(raw['Y'] if 'Y' in raw else raw['HSI_1'],dtype=np.float64).transpose(3,0,1,2)
    if y.shape!=(spec.T,spec.L,spec.H,spec.W) or not np.isfinite(y).all():
        raise ValueError('Observation shape or values do not match dataset')
    args.out.mkdir(parents=True,exist_ok=True)
    bank,m_vca,samples=load_prior(spec,args.mode=='train')
    if args.mode=='train':
        ds=core.Dataset(spec=spec,y=y,y_fit=y)
        output=train(ds,{'M_vca':m_vca,'A_base':bank},bank,cfg,'w10_kl',real_samples=samples)
        a,m,recon=(output[k] for k in ('A_hat','M_hat','Y_hat'))
        torch.save(dict(dataset=spec.key,**output['weights']),args.out/'model.pt')
    else:
        pack=torch.load(args.weights or ROOT/'weights'/f'{spec.key}.pt',map_location='cpu')
        if pack['dataset']!=spec.key:
            raise ValueError('Checkpoint dataset does not match input')
        encoder=EncoderResidual(torch.from_numpy(bank).float(),spec.L,spec.P,
                                cfg['encoder_width'],cfg['residual_scale'])
        keys=encoder.load_state_dict(pack['encoder'],strict=False)
        if keys.missing_keys!=['base'] or keys.unexpected_keys:
            raise ValueError(f'Unexpected checkpoint keys: {keys}')
        decoder=nn.ModuleList([nn.Linear(spec.P,spec.L,bias=False) for _ in range(spec.T)])
        decoder.load_state_dict(pack['decoder'])
        encoder.eval()
        decoder.eval()
        with torch.no_grad():
            a=encoder(torch.as_tensor(y,dtype=torch.float32))
            recon=_decode(decoder,a,spec).numpy()
            m=torch.stack([layer.weight for layer in decoder],axis=2).numpy()
            a=a.numpy()
    if not np.isfinite(a).all() or not np.isfinite(m).all() or not np.isfinite(recon).all():
        raise ValueError('Nonfinite model output')
    savemat(args.out/'result.mat',dict(A_hat=a,M_hat=m,Y_hat=recon))
    # Data labels are optional and loaded after fitting/prediction, for metrics only.
    labels=loadmat(args.data,variable_names=['A','M_nt']) if spec.has_truth else {}
    if 'A' in labels and 'M_nt' in labels:
        truth=np.asarray(labels['A'],dtype=np.float64).transpose(3,0,1,2)
        endmembers=np.asarray(labels['M_nt'],dtype=np.float64)
        means=endmembers.reshape(spec.L,spec.P,-1,spec.T).mean(2)
        ds=core.Dataset(spec=spec,y=y,y_fit=y,a_true=truth,m_mean=means,m_nt=endmembers)
    else:
        ds=core.Dataset(spec=spec,y=y,y_fit=y)
    metrics=core.headline(core.compute_metrics(ds,recon,m,a))
    core.save_json(metrics,args.out/'metrics.json')
    print(metrics,flush=True)


if __name__=='__main__':
    main()
