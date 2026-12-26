"""One-GPU experiment queue. Preserves verified target outputs, logs and measured ETA."""
import argparse, csv, json, os, re, statistics, subprocess, sys, time, threading, queue, shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from progress import duration
ROOT=Path(__file__).resolve().parent
def read(p):
    with open(p,encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
TARGETS=read(ROOT/"targets.csv")
BATCHES=sorted({x["batch"].rsplit("_",1)[1] for x in TARGETS})
@dataclass
class Job:
    name:str
    kind:str
    argv:list
    out:str
    n:int
    steps:int=0
def build(a):
    jobs=[]; inference=[]; eval_groups={}
    root=a.runroot.resolve()
    def path(*s): return str(root.joinpath(*s))
    def add(name,kind,argv,out,n=1,steps=0):
        j=Job(name,kind,list(map(str,argv)),str(out),n,steps)
        jobs.append(j);return j
    ab=a.batches if a.profile=="full" else a.batches[:1]
    def nrows(b,m,variant):
        return sum(r["batch"].endswith("_"+b) and r["mode"]==m and (variant!="ad-as-cn" or r["dx_baseline"]=="3") for r in TARGETS)
    def inf(b,m,tag,variant="main",steps=25):
        n=nrows(b,m,variant)
        if not n:return
        out=path("pred",tag,b)
        j=add(tag+"/"+b,"infer",["infer.py","--model",ROOT/"model.json","--work",path("data",b),"--reference",ROOT/"reference.csv","--config",a.config,"--out",out,"--mode",m,"--variant",variant,"--m","64","--ddim-steps",steps,"--batch",a.microbatch,"--low-vram","--allow-range-flags"],out,n,steps)
        inference.append((b,tag,j))
    # Stage once, then primary predictions and priority evaluation; dependent ablations follow.
    for b in a.batches:
        args=["local_setup.py","stage","--batch",b,"--out",path("data",b),"--mode","eval"]
        for r in a.test_root:args.extend(["--test-root",r])
        add("stage/"+b,"stage",args,path("data",b))
    for b in a.batches:
        inf(b,"lm","single_lm")
        inf(b,"dcm","sequence_dcm")
    def evaluations(entries):
        for b,tag,j in entries:
            out=path("eval",tag,b)
            add("eval/"+tag+"/"+b,"eval",["eval_batch.py","--work",path("data",b),"--run",j.out,"--out",out,"--batch",b,"--backend","tensorflow","--segpython",a.segpython,"--threads",a.threads],out,j.n)
            eval_groups.setdefault(tag,[]).append(out)
        for tag in dict.fromkeys(t for _,t,_ in entries):
            out=path("summary",tag)
            add("summary/"+tag,"summary",["aggregate.py","--out",out,*eval_groups[tag]],out)
    evaluations(list(inference))
    prior=len(inference)
    for b in ab:
        for k in (1,2,4,8,16,32):
            tag=f"las_{k:02d}";out=path("pred",tag,b)
            # weight supplied by verified YAML at runtime
            j=add(tag+"/"+b,"prefix",["prefix.py","--run",path("pred","sequence_dcm",b),"--work",path("data",b),"--weight","@AUTOENCODER@","--out",out,"--k",k],out,nrows(b,"dcm","main"))
            inference.append((b,tag,j))
        for steps in (2,5,10,15):
            inf(b,"dcm",f"ddim_{steps:02d}",steps=steps)
        inf(b,"dcm","fixed_baseline_roi","copy-aux")
    for b in a.batches:
        for m in ("lm","dcm"): inf(b,m,"ad_as_cn_"+m,"ad-as-cn")
    for b in ab:
        n=nrows(b,"dcm","main") if a.profile=="full" else min(3,nrows(b,"dcm","main"))
        out=path("voxel",b)
        add("voxel/"+b,"voxel",["voxel_uncertainty.py","--run",path("pred","sequence_dcm",b),"--work",path("data",b),"--weight","@AUTOENCODER@","--out",out,"--limit",n],out,n)
    evaluations(inference[prior:])
    out=path("analysis")
    add("cross_experiment_analysis","analysis",["post_analysis.py","--root",root,"--out",out],out)
    return jobs

def units(j):
    p=Path(j.out)
    if j.kind in ("infer","prefix"): return min(j.n,len(list(p.glob("predictions/*/I*/complete.json"))))
    if j.kind=="voxel":return min(j.n,len(list(p.glob("*/result.json"))))
    if j.kind=="eval":return min(j.n,len(list((p/"segmentations").glob("I*.nii.gz"))))
    return 0
def measure(j,rates):
    p=Path(j.out)
    if j.kind in ("infer","prefix"):
        metas=list(p.glob("predictions/*/I*/metadata.json"))[-15:]
        for f in metas:
            try:
                x=json.loads(f.read_text())
                if j.kind=="infer":
                    rates["sampling"].append(float(x["sampling_seconds"])/(64*j.steps))
                    rates["overhead"].append(max(0,float(x["runtime_seconds"])-float(x["sampling_seconds"])))
                    rates["ae"].append(float(x["decode_seconds"]))
                else: rates["prefix"].append(float(x["runtime_seconds"]))
            except (OSError,ValueError,KeyError):continue
def median(r,k,default=None):
    a=r.get(k,[])
    return statistics.median(a[-60:]) if a else default
def estimate(j,rates,done):
    if done:return 0
    n=max(0,j.n-units(j))
    # Initial calibration only; if no diffusion sample has completed, do not fabricate ETA.
    if j.kind=="infer":
        s=median(rates,"sampling")
        if s is None:return None
        return n*(64*j.steps*s+median(rates,"overhead",15))
    if j.kind=="prefix":return n*median(rates,"prefix",median(rates,"ae",3)+3)
    if j.kind=="voxel":return n*(64*median(rates,"ae",3)+15)
    if j.kind=="eval":
        seg=median(rates,"seg",120)
        met=median(rates,"metric",8)
        f=Path(j.out)/"partial.csv"
        try: measured=len(read(f)) if f.exists() else 0
        except (OSError,ValueError): measured=0
        return n*seg+max(0,j.n-measured)*met
    return median(rates,j.kind,120 if j.kind=="stage" else 15)
def status(j,jobs,done,rates,start,label):
    es=[estimate(t,rates,t.name in done) for t in jobs]
    eta=sum(es) if all(x is not None for x in es) else None
    own=estimate(j,rates,j.name in done)
    def experiment(t):
        names=t.name.split("/")
        return names[1] if names[0] in ("eval","summary") else names[0]
    group_etas=[e for t,e in zip(jobs,es) if experiment(t)==experiment(j)]
    exp_eta=sum(group_etas) if all(x is not None for x in group_etas) else None
    print(f"QUEUE {len(done.intersection(t.name for t in jobs))}/{len(jobs)} | {j.name} {units(j)}/{j.n} | elapsed {duration(time.monotonic()-start)} | ETA task ~{duration(own)} | ETA experiment ~{duration(exp_eta)} | ETA scheduled queue ~{duration(eta)} | {label}",flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["plan","run"])
    p.add_argument("--batches",nargs="+",choices=BATCHES,required=True)
    p.add_argument("--profile",choices=["pilot","full"],default="pilot",help="pilot: all main selected batches, LAS/DDIM/ROI and 3 voxel targets from first batch")
    p.add_argument("--runroot",required=True,type=Path)
    p.add_argument("--config",required=True,type=Path)
    p.add_argument("--test-root",action="append",type=Path,required=True)
    p.add_argument("--segpython",type=Path,default=Path.home()/"SynthSeg/.venv/bin/python")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--microbatch",type=int,default=1)
    p.add_argument("--gpu-only",action="store_true",help="defer all evaluation/analysis; ETA covers only active jobs")
    p.add_argument("--first-job",action="store_true",help="run only through the first pending primary inference target as a safe smoke test")
    a=p.parse_args()
    if not 1<=a.microbatch<=64 or not 1<=a.threads<=32 or len(set(a.batches))!=len(a.batches):p.error("Invalid or duplicate parameters")
    a.config=a.config.resolve();a.segpython=a.segpython.expanduser().absolute()
    a.test_root=[x.expanduser().resolve() for x in a.test_root]
    jobs=build(a)
    from collections import Counter,defaultdict
    print("PROFILE",a.profile,"BATCHES",a.batches,"CUDA microbatch",a.microbatch)
    print("SINGLE_IMAGE_ONLY: sequence and all sequence-dependent jobs are excluded")
    preview=[j for j in jobs if (j.kind=="stage" or (j.kind=="infer" and j.name.startswith("single_lm/")) or (j.kind=="eval" and j.name.startswith("eval/single_lm/")) or (j.kind=="summary" and j.name=="summary/single_lm"))]
    print("Single-image inference targets",sum(j.n for j in preview if j.kind=="infer"))
    for group in ("infer","eval"):
        print(group, sum(j.n for j in preview if j.kind==group), "targets")
    for j in preview: print(j.kind,j.name,j.n,("DDIM="+str(j.steps) if j.steps else ""))
    print("Only single_lm, its evaluation and summary, and required stages are scheduled.")
    if a.action=="plan":return
    sys.path[:0]=[str(ROOT/"BrLP/src"),str(ROOT/"leaspy")]
    import yaml
    from local_setup import model_check
    model_check()
    conf=yaml.safe_load(a.config.read_text())
    weight=str((a.config.parent/conf["autoencoder"]).resolve())
    # Fail before an expensive run if any mandatory local dependency or weights are missing.
    if not a.gpu_only and not a.first_job:
        from inputs import SS_SHA,digest
        model=ROOT/"SynthSeg/models/synthseg_2.0.h5"
        if not model.is_file() or digest(model)!=SS_SHA:raise SystemExit("Run local_setup.py seg-setup first, or --gpu-only.")
        subprocess.run([str(a.segpython),"-c","import tensorflow, keras, nibabel; print('SEG_ENV_OK')"],check=True)
    from brlp.cli import Leaspy, AlgorithmSettings
    import torch, statsmodels, sklearn, skimage
    if not torch.cuda.is_available():raise SystemExit("CUDA missing")
    root=a.runroot.resolve()
    root.mkdir(exist_ok=True,parents=True)
    print("DISK_FREE_GiB",round(shutil.disk_usage(root).free/2**30,1),flush=True)
    # Lock one queue per run root (released by kernel even after interrupt).
    import fcntl
    lock=(root/"queue.lock").open("a")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit("Another queue is running for this root")
    plan=root/"queue_plan.json"; journal=root/"queue_state.json"
    signature=[asdict(j) for j in jobs]
    if plan.exists():
        if json.loads(plan.read_text())!=signature:raise SystemExit("Queue plan changed. Use the same arguments or new runroot.")
    else: plan.write_text(json.dumps(signature,indent=2))
    state=json.loads(journal.read_text()) if journal.exists() else {"done":[],"rates":{}}
    done=set(state["done"]);rates=defaultdict(list,state["rates"])
    active=[j for j in jobs if (j.kind=="stage" or (j.kind=="infer" and j.name.startswith("single_lm/")) or (j.kind=="eval" and j.name.startswith("eval/single_lm/")) or (j.kind=="summary" and j.name=="summary/single_lm"))]
    if a.first_job:active=[next(j for j in active if j.kind=="stage"),next(j for j in active if j.kind=="infer")]
    for j in active:
        if j.kind in ("infer","prefix") and units(j):measure(j,rates)
    def save():
        tmp=journal.with_suffix(".tmp")
        tmp.write_text(json.dumps({"done":sorted(done),"rates":{k:v[-100:] for k,v in rates.items()}},indent=2))
        tmp.replace(journal)
    start=time.monotonic()
    (root/"logs").mkdir(exist_ok=True)
    for j in active:
        if j.name in done:
            q=Path(j.out)
            ok=((j.kind in ("infer","prefix","voxel") and units(j)==j.n)
                or (j.kind=="stage" and (q/"visits.csv").is_file())
                or (j.kind=="eval" and (q/"metrics_done.json").is_file())
                or (j.kind=="summary" and (q/"freeze.json").is_file())
                or (j.kind=="analysis" and (q/"limitations.json").is_file()))
            if ok:
                print("QUEUE_ALREADY_COMPLETED",j.name,flush=True)
                continue
            done.discard(j.name);save()
        if shutil.disk_usage(root).free<2*2**30:raise SystemExit("Free disk space below 2 GiB; stopped before next task")
        cmd=[sys.executable,"-u",*[weight if v=="@AUTOENCODER@" else v for v in j.argv]]
        if j.kind=="infer" and (Path(j.out)/"run_config.json").exists():cmd+=["--resume"]
        if a.first_job and j.kind=="infer":cmd+=["--stop-after","1"]
        status(j,jobs if a.first_job else active,done,rates,start,"starting; missing ETA means calibrating")
        log=root/"logs"/(j.name.replace("/","_")+".log")
        begin=time.monotonic();last=begin;last_units=units(j);initial=last_units;last_unit_time=begin;eval_seen=0
        env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONPATH=str(ROOT/"BrLP/src")+":"+str(ROOT/"leaspy"),OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        events=queue.Queue()
        def relay():
            for line in proc.stdout:events.put(line)
            events.put(None)
        threading.Thread(target=relay,daemon=True).start()
        try:
            with log.open("a",encoding="utf-8") as f:
                f.write("\n"+" ".join(cmd)+"\n")
                while True:
                    try:line=events.get(timeout=5)
                    except queue.Empty:line=""
                    if line is None:break
                    if line:
                        f.write(line);f.flush();print(line,end="",flush=True)
                        if j.kind=="infer" and line.startswith("SAVED "):
                            parts=line.split()
                            try:
                                x=json.loads((Path(j.out)/"predictions"/parts[1]/parts[2]/"metadata.json").read_text())
                                rates["sampling"].append(float(x["sampling_seconds"])/(64*j.steps))
                                rates["overhead"].append(max(0,float(x["runtime_seconds"])-float(x["sampling_seconds"])))
                                rates["ae"].append(float(x["decode_seconds"]))
                            except (OSError,ValueError,KeyError,IndexError):pass
                        if j.kind=="infer" and not rates["sampling"] and line.startswith("LAS "):
                            m=re.search(r" (\d+)/64 .*sampling elapsed (\d+):(\d+):(\d+)",line)
                            if m:
                                n,h,mi,se=map(int,m.groups())
                                elapsed=h*3600+mi*60+se
                                if elapsed and n>=4:rates["sampling"].append(elapsed/(n*j.steps))
                        if j.kind=="prefix" and line.startswith("PREFIX_DONE "):rates["prefix"].append(float(line.split()[-1]))
                        if j.kind=="eval" and line.startswith("EVAL "):
                            now=time.monotonic()
                            if eval_seen: rates["metric"].append(now-eval_seen)
                            eval_seen=now
                    now=time.monotonic();new=units(j)
                    if new>last_units:
                        if j.kind=="eval":rates["seg"].append((now-last_unit_time)/(new-last_units))
                        last_units=new;last_unit_time=now
                    if now-last>=20:
                        # Estimate from measurements; segmentation and AE fallback rates are provisional.
                        status(j,jobs if a.first_job else active,done,rates,start,"live (provisional until each stage is measured)")
                        save();last=now
        except KeyboardInterrupt:
            proc.terminate();proc.wait();save();raise
        rc=proc.wait()
        if rc:save();raise SystemExit(f"FAILED {j.name} exit={rc}; see {log}; resume identical command")
        if j.kind in ("infer","prefix","voxel") and units(j)!=j.n:
            if a.first_job and j.kind=="infer":
                measure(j,rates);save()
                status(j,jobs,done,rates,start,"SMOKE_OK; whole queue estimate provisional")
                return
            raise SystemExit("Incomplete successful task: "+j.name)
        if j.kind=="eval" and not (Path(j.out)/"metrics_done.json").is_file():raise SystemExit("Evaluation not complete")
        if j.kind=="infer":measure(j,rates)
        rates[j.kind].append(time.monotonic()-begin)
        done.add(j.name);save()
        print("QUEUE_TASK_COMPLETE",j.name,"elapsed",duration(time.monotonic()-begin),flush=True)
        if a.first_job and j.kind=="infer":
            status(j,jobs,done,rates,start,"SMOKE_OK");return
    print("SINGLE_IMAGE_QUEUE_COMPLETE",len(done.intersection(t.name for t in active)),"/",len(active),"elapsed",duration(time.monotonic()-start),flush=True)
if __name__=="__main__":main()
