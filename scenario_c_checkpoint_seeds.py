"""Đánh giá độ bền vững khi dịch thời gian trên năm checkpoint D32 công khai."""
from __future__ import annotations
import argparse, statistics
from collections import defaultdict
from pathlib import Path
import torch
from circlematch.datasets import build_loader
from circlematch.preprocessing import MelFrontend, WaveformPreprocessor
from scenario_common import DEFAULT_DATA_ROOT, DEFAULT_WEIGHTS_ROOT, ScenarioError, choose_device, configure_terminal, load_checked_model, resolve_checkpoint, resolve_data_root

def parse_args():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,default=DEFAULT_DATA_ROOT);p.add_argument('--weights-root',type=Path,default=DEFAULT_WEIGHTS_ROOT);p.add_argument('--per-class',type=int,default=5);p.add_argument('--shift-frames',type=int,nargs='+',default=[0,-20,-10,10,20]);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--data-seed',type=int,default=59185);p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=4);return p.parse_args()

def main():
 a=parse_args(); configure_terminal()
 try:
  if min(a.per_class,a.batch_size,a.threads)<=0:raise ScenarioError('per-class, batch-size and threads must be positive')
  a.device=choose_device(a.device);torch.set_num_threads(a.threads);root=resolve_data_root(a.data_root,'gsc_v2');loader=build_loader('gsc_v2','validation',batch_size=1,workers=0,data_seed=a.data_seed,root=root);labels=list(loader.dataset.labels);chosen=defaultdict(list)
  for i,r in enumerate(loader.dataset.records):
   t=int(r['label'])
   if t>=2 and len(chosen[t])<a.per_class:
    w,_=loader.dataset.load_origin(i);chosen[t].append((WaveformPreprocessor(training=False)(w),t))
  items=[x for k in sorted(chosen) for x in chosen[k]];waveforms=torch.stack([x[0] for x in items]);front=MelFrontend().to(a.device).eval(); rows=[]
  def shifted(x,s):
   s = int(s) * 160
   n=x.shape[-1];y=torch.zeros_like(x)
   if s>0:y[...,s:]=x[...,:n-s]
   elif s<0:s=abs(s);y[...,:n-s]=x[...,s:]
   else:y.copy_(x)
   return y
  for idx in range(1,6):
   path=resolve_checkpoint(f'D32_{idx:02d}.pt',a.weights_root,'gsc_v2');model,info=load_checked_model(path,'gsc_v2',labels,a.device)
   scores=[]
   for shift in a.shift_frames:
    x=front(shifted(waveforms,shift).to(a.device));
    with torch.inference_mode():pred=model(x).argmax(-1).cpu().tolist()
    acc=100*sum(z[1]==p for z,p in zip(items,pred))/len(items);scores.append(acc)
   rows.append((idx,scores));print(f'checkpoint D32_{idx:02d}: '+' | '.join(f'{s:+d}f={v:.2f}%' for s,v in zip(a.shift_frames,scores)))
  print('\\nTổng hợp trung bình +/- độ lệch chuẩn giữa các mẫu');
  for j,shift in enumerate(a.shift_frames):
   vals=[r[1][j] for r in rows];sd=statistics.stdev(vals) if len(vals)>1 else 0;print(f'  dịch {shift:+d} khung hình: {statistics.mean(vals):.2f}% +/- {sd:.2f}%')
  return 0
 except (ScenarioError,FileNotFoundError,OSError,RuntimeError,ValueError,FloatingPointError) as e:print(f'[LỖI] {type(e).__name__}: {e}');return 2
if __name__=='__main__':raise SystemExit(main())
