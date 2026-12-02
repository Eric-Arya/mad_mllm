"""Qwen2.5-Omni text decoding for the paired MAD accuracy and timing experiments."""
import argparse
import copy
from pathlib import Path
import json
import os
import sys
from time import perf_counter

import numpy as np
import torch
import yaml

from run_small_eval import EXPERIMENTS, target_modality, read_json

QWEN = EXPERIMENTS.parent/'upstream/MAD/qwen-omni'
sys.path.insert(0, str(QWEN))
from utils import ANSWER_QUERY_PROMPT, MODALITY_QUERY_PROMPT
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from qwen_omni_utils.v2_5.vision_process import fetch_video
import librosa

SYSTEM = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
ROOT = EXPERIMENTS/'runs/qwen25_omni_7b'
DATA = Path('/workspace/xcy/dataset/MAD')


def samples():
    rows = []
    for split, parent in [('dev','small'),('holdout','routing_holdout')]:
        base = DATA/parent/'AVHBench'
        for item in read_json(base/'QA.json'):
            video = item['video_id']
            rows.append(dict(split=split, video_id=video, task=item['task'], question=item['text'],
                             gold=item['label'].lower(), video=str(base/'videos'/f'{video}.mp4'),
                             audio=str(base/'audios'/f'{video}.wav')))
    base = DATA/'large/CMM'
    for item in read_json(base/'all_data_final_reorg.json'):
        vid = item['video_path']
        rows.append(dict(split='cmm', video_id=vid, task=item['sub_category'], question=item['question'],
                         gold=item['answer'].lower(), video=str(base/vid),audio=str((base/vid).with_suffix('.wav'))))
    assert len(rows)==len({(r['split'],r['video_id'],r['question']) for r in rows})==1000
    return rows


class Decoder:
    def __init__(self,cfg):
        self.cfg=cfg
        path=cfg['model']
        config=Qwen2_5OmniConfig.from_pretrained(path).thinker_config
        self.model, info=Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            path,config=config,torch_dtype=torch.bfloat16,attn_implementation=cfg['attention_backend'],
            device_map={'':'cuda:0'},output_loading_info=True)
        assert not info['missing_keys'] and not info['mismatched_keys'], info['missing_keys'][:10]
        self.model.eval()
        self.proc=Qwen2_5OmniProcessor.from_pretrained(path)
        tok=self.proc.tokenizer
        labels=['Yes','No','audio','video','both']
        ids=[tok.encode(x,add_special_tokens=False) for x in labels]
        assert all(len(x)==1 for x in ids) and len({x[0] for x in ids})==len(ids)
        self.binary=[x[0] for x in ids[:2]]
        self.modal=[x[0] for x in ids[2:]]
        self.eos={tok.eos_token_id,tok.pad_token_id}

    def conversation(self,branch,question):
        content=[]
        if branch in ('av','v','head'):
            content.append({'type':'video','video':'clip.mp4'})
        elif branch=='a':
            content.append({'type':'audio','audio':'clip.wav'})
        if branch=='head':
            question='Question: '+question+'\n'+MODALITY_QUERY_PROMPT
        content.append({'type':'text','text':question})
        return self.proc.apply_chat_template([{'role':'system','content':[{'type':'text','text':SYSTEM}]},
                                             {'role':'user','content':content}],add_generation_prompt=True,tokenize=False)

    def prepare(self,row,branches,verify=False):
        audio=video=None
        fps=2.
        if branches & {'av','v','head'}:
            video,fps=fetch_video({'video':row['video'],'nframes':self.cfg['frames']},return_video_sample_fps=True)
        if branches & {'av','a','head'}:
            audio=librosa.load(row['audio'],sr=16000,mono=True)[0]
        question=row['question']+ANSWER_QUERY_PROMPT
        primary='av' if video is not None and audio is not None else ('a' if audio is not None else 'v')
        def native(branch):
            use_a=branch in ('av','a','head')
            use_v=branch in ('av','v','head')
            return self.proc(text=self.conversation(branch,question),audio=[audio] if use_a else None,
                             videos=[video] if use_v else None,use_audio_in_video=branch in ('av','head'),
                             fps=float(fps),return_tensors='pt',padding=True)
        bundle=native(primary)
        result={}
        for branch in sorted(branches):
            if branch==primary:
                result[branch]=dict(bundle)
                continue
            use_a=branch in ('av','a','head')
            use_v=branch in ('av','v','head')
            alens=(((bundle['feature_attention_mask'].sum(-1)-1)//2+1-2)//2+1).tolist() if use_a else []
            grids=bundle['video_grid_thw'] if use_v else []
            times=[self.proc.video_processor.temporal_patch_size / float(fps)] if use_v else []
            texts=self.proc.replace_multimodal_special_tokens([self.conversation(branch,question)],
                iter(alens),iter([]),iter(grids),video_second_per_grid=iter(times),use_audio_in_video=branch in ('av','head'),
                position_id_per_seconds=25,seconds_per_chunk=2.)
            inputs=dict(self.proc.tokenizer(texts,return_tensors='pt',padding=True))
            if use_v:
                for name in ('video_grid_thw','video_second_per_grid','pixel_values_videos'): inputs[name]=bundle[name]
            if use_a:
                for name in ('feature_attention_mask','input_features'): inputs[name]=bundle[name]
            if verify:
                other=native(branch)
                assert other.keys()==inputs.keys() and all(torch.equal(other[k],v) for k,v in inputs.items()), branch
            result[branch]=inputs
        return result

    def prefill(self,inputs,branch):
        data={k:v.to(device='cuda',dtype=torch.bfloat16 if v.is_floating_point() and k in ('input_features','pixel_values_videos') else v.dtype) for k,v in inputs.items()}
        out=self.model(**data,use_audio_in_video=branch in ('av','head'),use_cache=branch!='head')
        return out.logits[0,-1].clone(),out.past_key_values,out.rope_deltas

    def greedy(self,method,coefs,states,cap,binary_stop,shared):
        start_logits={b:states[b][0] for b in coefs}
        logits=start_logits
        seq=[];caches={}
        while len(seq)<cap:
            values=next(iter(logits.values())) if len(coefs)==1 and next(iter(coefs.values()))==1 else torch.stack(
                [logits[b]*c for b,c in coefs.items()]).sum(0)
            tok=int(values.argmax())
            if not seq:
                first_time=perf_counter() # int(CUDA tensor) has synchronized the token selection
                binary=values[self.binary].float().tolist()
            seq.append(tok)
            if tok in self.eos or len(seq)==cap or (binary_stop and self.proc.tokenizer.decode(seq,skip_special_tokens=True).strip().lower() in ('yes','no')):
                break
            nxt=torch.tensor([[tok]],device='cuda')
            logits={}
            for b in coefs:
                if b not in caches:
                    caches[b]=copy.deepcopy(states[b][1]) if shared else states[b][1]
                cache=caches[b]
                length=cache.get_seq_length()
                pos=(states[b][2].reshape(1,1,1)+length).expand(3,1,1)
                out=self.model(input_ids=nxt,position_ids=pos,cache_position=torch.tensor([length],device='cuda'),
                               past_key_values=cache,use_cache=True)
                caches[b]=out.past_key_values
                logits[b]=out.logits[0,-1]
        return dict(answer=self.proc.tokenizer.decode(seq,skip_special_tokens=True),first_token=seq[0],
                    first_logits=dict(zip(('Yes','No'),binary,strict=True)),steps=len(seq)),first_time

    @torch.inference_mode()
    def run(self,row,methods,timed=False,verify=False):
        target={'joint':'av','audio':'a','video':'v'}[target_modality(row['question'])]
        single='a' if target=='a' else 'av'
        needed={'baseline':{'av'},'mad':{'av','v','a','t','head'},'single':{single},'sum':{'av',target}}
        if timed:torch.cuda.synchronize()
        start=perf_counter()
        batches=self.prepare(row,set.union(*(needed[m] for m in methods)),verify)
        if timed:torch.cuda.synchronize()
        ready=perf_counter()
        states={}
        for b in ('head','av','v','a','t'):
            if b in batches:states[b]=self.prefill(batches[b],b)
        coeffs={'baseline':{'av':1},'single':{single:1},'sum':{'av':1,target:1} if target!='av' else {'av':2}}
        if 'mad' in methods:
            a,v,j=states['head'][0][self.modal].float().softmax(0).tolist();g=self.cfg['gamma']
            coeffs['mad']={'av':2+2*j*g,'v':1-(j-v)*g,'a':1-(j-a)*g,'t':-(v+a)*g}
        result={}
        for m in methods:
            native_cmm=row['split']=='cmm' and m in ('baseline','mad')
            cap=self.cfg['cmm_native_max_new_tokens'] if native_cmm else self.cfg['max_new_tokens']
            result[m],first=self.greedy(m,coeffs[m],states,cap,m!='baseline',len(methods)>1)
            if timed:
                torch.cuda.synchronize()
                result[m]['timing']=dict(end_to_end_s=perf_counter()-start,media_preprocessing_s=ready-start,
                                         post_preprocessing_to_first_s=first-ready)
        if verify and 'baseline' in methods:
            args={k:v.to('cuda',dtype=torch.bfloat16 if k in ('input_features','pixel_values_videos') else v.dtype) for k,v in batches['av'].items()}
            reference=self.model.generate(**args,use_audio_in_video=True,max_new_tokens=2,do_sample=False)
            ids=reference[0,args['input_ids'].size(1):].tolist()
            probe,_=self.greedy('baseline',{'av':1},states,len(ids),False,True)
            assert probe['first_token']==ids[0] and probe['answer']==self.proc.tokenizer.decode(ids,skip_special_tokens=True),(ids,probe)
        if verify and 'mad' in methods:
            from types import SimpleNamespace
            from unittest.mock import patch
            import utils as upstream
            def identify(conversation,use_audio_in_video=False):
                content=conversation[1]['content']
                if MODALITY_QUERY_PROMPT in content[-1]['text']: branch='head'
                elif content[0]['type']=='audio': branch='a'
                elif content[0]['type']=='video': branch='av' if use_audio_in_video else 'v'
                else: branch='t'
                return branch,None,None
            class Prepared:
                tokenizer=self.proc.tokenizer
                apply_chat_template=self.proc.apply_chat_template
                def __call__(adapter,audio,**kwargs):
                    return {k:(v.bfloat16() if k in ('input_features','pixel_values_videos') else v) for k,v in batches[audio].items()}
            with patch.object(upstream,'process_mm_info',identify):
                token=upstream.mm_contrast_decode_qwen(SimpleNamespace(thinker=self.model,device=self.model.device),
                    Prepared(),row['question']+ANSWER_QUERY_PROMPT,row['video'],row['audio'],'av',
                    SimpleNamespace(max_new_tokens=1),gamma=self.cfg['gamma'],add_prompt=MODALITY_QUERY_PROMPT)
            actual=self.proc.tokenizer.decode([result['mad']['first_token']],skip_special_tokens=True)
            assert token==actual,(token,actual)
        return result


def read_shards(phase):
    return sorted([json.loads(line) for path in ROOT.glob(phase+'_*.jsonl') for line in path.read_text().splitlines()],key=lambda x:x['index'])


def report(only_review=False):
    from collections import Counter
    from html import escape
    import hashlib
    import subprocess
    from avh_routing_results import direct_polarity, table
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text())
    methods=cfg['methods']
    labels={'baseline':'原始 baseline','mad':'原始 MAD','single':'单分支 · 音频或联合','sum':'双分支 · 联合＋目标'}
    decisions=read_json(ROOT/'decisions.json') if (ROOT/'decisions.json').exists() else {}
    pending={}
    points=read_shards('accuracy')
    measures=read_shards('speed')
    total=Counter(); result={}
    for x in points:
        x['semantic']={}; x['first_step']={}
        for method,pred in x['methods'].items():
            y,n=pred['first_logits']['Yes'],pred['first_logits']['No']
            assert np.isfinite(y) and np.isfinite(n) and 1<=pred['steps']<=cfg['max_new_tokens']
            if x['split']=='cmm':continue
            outcome='yes' if y>n else 'no' if n>y else 'unclear'
            x['first_step'][method]=outcome
            answer=pred['answer']
            sem=direct_polarity(answer)
            if sem is None:
                case=[x['question'],answer]
                code=hashlib.sha256(json.dumps(case,ensure_ascii=False).encode()).hexdigest()[:16]
                if code in decisions:
                    sem,mention=decisions[code]
                    assert sem in ('yes','no','unclear') and (sem=='unclear')==isinstance(mention,bool)
                    if sem=='unclear' and not mention:sem='no'
                else:pending[code]=case
            x['semantic'][method]=sem
            for field,pick in [('first',outcome),('semantic',sem),('ties',y==n)]:
                total[method,field]+=((pick==x['gold']) if field!='ties' else pick)
    (ROOT/'pending.json').write_text(json.dumps(dict(sorted(pending.items())),indent=2,ensure_ascii=False))
    if only_review:
        print('scanned',len(points),'blind cases',len(pending));return
    assert not pending, f"Review {len(pending)} cases"
    assert [x['index'] for x in points]==list(range(1000)) and [x['index'] for x in measures]==list(range(100))
    src=samples()
    for x,y in zip(points,src,strict=True):
        assert all(x[k]==y[k] for k in ['video_id','question','split','task','gold']) and set(x['methods'])==set(methods)
    subsets=read_json(EXPERIMENTS/'runs/cmm_speed_100/samples.json')
    cmm=[x for x in points if x['split']=='cmm']
    idx={(x['video_id'],x['question']):x for x in cmm}
    assert len(idx)==600
    for x,y in zip(measures,subsets,strict=True):
        assert x['video_id']==y['video_path'] and x['question']==y['question']
    accuracy_rows=[]; timing_rows=[]; breakdown_rows=[]
    for m in methods:
        packed=[dict(video_path=x['video_id'],sub_category=x['task'],question=x['question'],
                     answer=x['gold'],pred=x['methods'][m]['answer']) for x in cmm]
        path=ROOT/f'cmm_{m}.jsonl';path.write_text(''.join(json.dumps(row)+'\n' for row in packed))
        scores=ROOT/f'cmm_{m}_scores.json'
        subprocess.run([sys.executable,str(QWEN/'score_cmm.py'),'--input',str(path),'--output',str(scores)],check=True,stdout=subprocess.DEVNULL)
        official=read_json(scores);assert official['overall']['total']==600
        metrics={k:total[m,k] for k in ('first','semantic','ties')}
        metrics['cmm_official']=official['overall']['correct']
        metrics['avh_splits']={}
        for split in ('dev','holdout'):
            section=[x for x in points if x['split']==split]
            assert len(section)==200
            metrics['avh_splits'][split]={kind:sum(x[kind][m]==x['gold'] for x in section) for kind in ('first_step','semantic')}
        categories=sorted(official['per_subcategory'])
        counts=[official['per_subcategory'][k]['correct'] for k in categories]
        breakdown_rows.append([labels[m],*[f"{metrics['avh_splits'][s]['semantic']}/200" for s in ('dev','holdout')],
                               *[f"{n}/200" for n in counts]])
        accuracy_rows.append([labels[m],f"{metrics['first']}/400 ({metrics['first']/4:.2f}%)",
                              f"{metrics['semantic']}/400 ({metrics['semantic']/4:.2f}%)",
                              f"{metrics['cmm_official']}/600 ({metrics['cmm_official']/6:.2f}%)",metrics['ties']])
        timing={}
        for field in ('end_to_end_s','post_preprocessing_to_first_s','media_preprocessing_s'):
            vals=[x['methods'][m]['timing'][field] for x in measures];assert all(np.isfinite(v) and v>0 for v in vals)
            timing[field]=dict(mean=float(np.mean(vals)),median=float(np.median(vals)),p95=float(np.percentile(vals,95)))
        matches=sum(x['methods'][m]['answer']==idx[x['video_id'],x['question']]['methods'][m]['answer'] for x in measures)
        steps=np.mean([x['methods'][m]['steps'] for x in measures])
        result[m]=dict(accuracy=metrics,timing=timing,speed_text_match=matches,speed_mean_steps=float(steps))
    for m in methods:
        tt=result[m]['timing']
        timing_rows.append([labels[m],*[f"{tt[f]['mean']:.3f}" for f in ('end_to_end_s','post_preprocessing_to_first_s','media_preprocessing_s')],
                            f"{result['mad']['timing']['end_to_end_s']['mean']/tt['end_to_end_s']['mean']:.2f}×",
                            f"{result['mad']['timing']['post_preprocessing_to_first_s']['mean']/tt['post_preprocessing_to_first_s']['mean']:.2f}×",
                            f"{result[m]['speed_text_match']}/100"])
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'predictions.json').write_text(json.dumps(points,ensure_ascii=False,indent=1)+'\n')
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Qwen2.5-Omni-7B · MAD 简化</title><style>body{max-width:77em;margin:3em auto;padding:0 1.5em;font:17px/1.65 system-ui;color:#17383e}th,td{padding:.5em .8em;border-bottom:1px solid #bdd1cd;text-align:left}table{border-collapse:collapse}h1,h2{color:#006258}</style><h1>Qwen2.5-Omni-7B · MAD 简化</h1><p>两个 benchmark 使用同一 7B Thinker、BF16、PyTorch SDPA、8 帧和配套 WAV。MAD 的 γ=2.5。听觉题的目标是音频、视觉题的目标是视频；单分支在视觉题使用完整音视频。</p>'
    html+=table(['方法','AVH 首步 logits','AVH 完整语义','CMM 原评分','AVH 首步并列'],accuracy_rows)
    html+='<details><summary>查看开发集、验证集与 CMM 各子类</summary>'+table(['方法','AVH 开发（语义）','AVH 验证（语义）','CMM 听觉干扰视觉','CMM 语言干扰视觉','CMM 视觉干扰听觉'],breakdown_rows)+'</details>'
    html+='<p>AVHBench 开发与验证各 200 题，最高 64 个生成 token；MAD 与两种简化在回答独立 Yes/No 时早停。语义未明确且未提目标时补判 No，首步并列计未决。CMM 原始 baseline 与 MAD 使用上游 Qwen 脚本的单 token 设置，两种简化沿用 64 token 与二元早停。四种输出均经 Qwen 目录的 score_cmm.py 计分。</p><h2>相同 CMM 100 题的独立运行耗时</h2>'
    html+=table(['方法','端到端秒/题','预处理结束至首 token','预处理秒/题','端到端相对 MAD 加速','首 token 相对 MAD 加速','与评测回答一致'],timing_rows)
    html+='<p>GPU 0、1 各运行 50 题。每道题的四种方法在同一张 H100 上分别调用，轮换顺序，各卡先用首题预热。模型加载和预热不计入。端到端从读取媒体和制作输入到返回回答。各方法只准备所需模态。</p><p><a href="summary.json">汇总及 P50/P95</a> · <a href="predictions.json">全部预测与首步 logits</a> · <a href="config.yaml">配置</a> · <a href="speed_0.jsonl">GPU 0 逐题计时</a> · <a href="speed_1.jsonl">GPU 1 逐题计时</a></p></html>'
    (ROOT/'results.html').write_text(html);print(json.dumps(result,ensure_ascii=False))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['pilot','accuracy','speed','review','report'])
    p.add_argument('--rank',type=int,choices=[0,1])
    args=p.parse_args()
    if args.phase in ('review','report'):
        report(args.phase=='review');return
    assert args.rank in (0,1) and os.environ['CUDA_VISIBLE_DEVICES']==str(args.rank)
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text())
    rows=samples(); methods=cfg['methods'];rank=args.rank
    if args.phase=='speed':
        subset=read_json(EXPERIMENTS/'runs/cmm_speed_100/samples.json')
        idx={(x['video_id'],x['question']):x for x in rows if x['split']=='cmm'}
        rows=[idx[x['video_path'],x['question']] for x in subset]
    if args.phase=='pilot':
        rows=[rows[0],rows[400],rows[4],rows[-1]]
    path=ROOT/f'{args.phase}_{rank}.jsonl'
    done={json.loads(l)['index'] for l in path.read_text().splitlines()} if path.exists() else set()
    todo=[i for i in range(rank,len(rows),2) if i not in done]
    if not todo:return
    model=Decoder(cfg)
    if args.phase=='speed':
        for m in methods:model.run(rows[todo[0]],[m],timed=True)
    with path.open('a',buffering=1) as stream:
        for count,i in enumerate(todo,1):
            row=rows[i]
            if args.phase=='speed':
                offset=(i//2+2*rank)%4
                outputs={}
                for m in methods[offset:]+methods[:offset]:
                    outputs.update(model.run(row,[m],timed=True))
            else:
                outputs=model.run(row,methods,verify=args.phase=='pilot')
            out={k:v for k,v in row.items() if k not in ('video','audio')}
            print(json.dumps(dict(out,index=i,methods=outputs),ensure_ascii=False),file=stream)
            if count==1 or count%10==0:print(args.phase,rank,count,len(todo),flush=True)

if __name__=='__main__':main()
