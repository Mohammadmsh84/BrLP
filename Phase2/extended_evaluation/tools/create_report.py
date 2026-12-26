from pathlib import Path
import pandas as pd, numpy as np, json
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'BrLP_Phase2_Complete_Report.pdf'
NAVY='#132D46'; TEAL='#007F83'; BLUE='#4B80BF'; ORANGE='#C27731'; GRAY='#77879A'; INK='#20354A'; LT='#D9E5EB'; RED='#A74A39'; BG='#F2F6F7'
FONTROOT=Path('/usr/share/fonts/truetype/dejavu')
for name,file in [('Sans','DejaVuSans.ttf'),('SansB','DejaVuSans-Bold.ttf'),('Serif','DejaVuSerif.ttf'),('SerifB','DejaVuSerif-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONTROOT/file)))
pdfmetrics.registerFontFamily('Sans',normal='Sans',bold='SansB',italic='Sans',boldItalic='SansB')
pdfmetrics.registerFontFamily('Serif',normal='Serif',bold='SerifB',italic='Serif',boldItalic='SerifB')
c=canvas.Canvas(str(OUT),pagesize=A4,pageCompression=1)
c.setTitle('BrLP Phase 2 | Extended evaluation')
c.setAuthor('Independent evaluation report')
W,H=A4; MARG=47; CW=W-2*MARG; y=H-62; page=0
def color(h): return HexColor(h)
def txt(s,size=10,lead=None,font='Sans',fill=INK,space=7,align=0):
    global y
    st=ParagraphStyle('x',fontName=font,fontSize=size,leading=lead or size*1.43,textColor=color(fill),alignment=align,spaceAfter=0)
    p=Paragraph(s,st);_,h=p.wrap(CW,1000);p.drawOn(c,MARG,y-h);y-=h+space
    if y<41: raise RuntimeError(f'Overflow page {page}, y {y:.1f}, text {s[:80]}')
def head(s):
    txt(s,12.4,15,'SansB',NAVY,space=5)
def note(s):
    txt(s,8.0,11.3,'Sans',GRAY,space=8)
def para(s): txt(s,9.5,13.8,'Sans',INK,space=8)
def start(k,title,sub=None):
    global page,y
    page+=1;y=H-53
    c.setFillColor(color(TEAL));c.rect(MARG,H-28,27,3,fill=1,stroke=0)
    c.setFont('SansB',7.4);c.setFillColor(color(GRAY));c.drawString(MARG+35,H-29,'BRLP / PHASE 2 EXTENDED EVALUATION')
    c.setFont('Sans',7.4);c.drawRightString(W-MARG,H-29,'26 DEC 2026')
    txt(k.upper(),8.2,10,'SansB',TEAL,space=5)
    txt(title,22.0,26.5,'SerifB',NAVY,space=8)
    if sub:txt(sub,9.5,13.2,'Sans',GRAY,space=12)
    c.setStrokeColor(color(LT));c.line(MARG,40,W-MARG,40);c.setFillColor(color(GRAY));c.setFont('Sans',7.1)
    c.drawString(MARG,27,'Independent evaluation • ADNI longitudinal MRI')
    c.drawRightString(W-MARG,27,f'{page:02d}')
def end(): print(f'Page {page}: bottom {y:.1f}');c.showPage()
def tab(headers,rows,widths=None,fontsize=8.1,space=9,highlight=(),tight=False):
    global y
    if widths is None: widths=[CW/len(headers)]*len(headers)
    def p(value,header=False):
        st=ParagraphStyle('cell',fontName='SansB' if header else 'Sans',fontSize=fontsize-.2 if header else fontsize,leading=(fontsize+2.6 if not tight else fontsize+1.9),textColor=white if header else color(INK))
        return Paragraph(str(value),st)
    data=[[p(h,True) for h in headers]]+[[p(x) for x in r] for r in rows]
    t=Table(data,colWidths=widths,hAlign='LEFT')
    pad=4.3 if not tight else 3.2
    commands=[('BACKGROUND',(0,0),(-1,0),color(NAVY)),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),pad),('BOTTOMPADDING',(0,0),(-1,-1),pad),('ROWBACKGROUNDS',(0,1),(-1,-1),[white,color(BG)]),('LINEBELOW',(0,0),(-1,0),.5,color(NAVY)),('LINEBELOW',(0,-1),(-1,-1),.6,color(LT))]
    for i in highlight:commands.append(('BACKGROUND',(0,i+1),(-1,i+1),color('#DDF3F1')))
    t.setStyle(TableStyle(commands));_,h=t.wrap(CW,1000); t.drawOn(c,MARG,y-h); y-=h+space
    if y<41: raise RuntimeError(f'Overflow table page {page} {y:.1f}')
def fig(f,caption,maxh=None):
    global y
    with Image.open(f) as im: a,b=im.size
    w=CW;h=w*b/a
    if maxh and h>maxh:w*=maxh/h;h=maxh
    c.drawImage(str(f),MARG+(CW-w)/2,y-h,width=w,height=h,mask='auto');y-=h+6
    note(caption)
def cards(values):
    global y
    gap=8;w=(CW-gap*(len(values)-1))/len(values);h=66
    for j,(label,value,subline) in enumerate(values):
        x=MARG+j*(w+gap); c.setFillColor(color(BG));c.roundRect(x,y-h,w,h,7,fill=1,stroke=0)
        c.setFillColor(color(TEAL));c.setFont('SansB',8);c.drawString(x+10,y-15,label)
        c.setFillColor(color(NAVY));c.setFont('SansB',19);c.drawString(x+10,y-37,value)
        c.setFillColor(color(GRAY));c.setFont('Sans',7.2);c.drawString(x+10,y-52,subline)
    y-=h+12
def callout(title,body):
    global y
    st=ParagraphStyle('call',fontName='Sans',fontSize=9.2,leading=13,textColor=color(INK))
    p=Paragraph('<b>'+title+'</b> '+body,st);_,h=p.wrap(CW-24,1000)
    c.setFillColor(color('#E5F4F2'));c.roundRect(MARG,y-h-20,CW,h+20,6,fill=1,stroke=0)
    c.setFillColor(color(TEAL));c.rect(MARG,y-h-20,3,h+20,fill=1,stroke=0)
    p.drawOn(c,MARG+12,y-h-10);y-=h+30
A=ROOT/'aggregate'; F=ROOT/'figures'; d=pd.read_csv(A/'metric_summary.csv'); pr=pd.read_csv(A/'paper_comparison.csv'); rt=pd.read_csv(A/'runtime.csv'); m=pd.read_csv(A/'matched_A01.csv'); cor=pd.read_csv(A/'correlations.csv'); ba=pd.read_csv(A/'batch_overview.csv'); inv=json.loads((A/'dataset_inventory.json').read_text())
names=['SSIM ↑','MSE ↓','Hippocampus ↓','Amygdala ↓','Lateral ventricle ↓','Thalamus ↓','CSF ↓']
keys=list(d[(d['mode']=='LM')&(d.group=='all')].metric)
def row(mode,k,group='all'):return d[(d['mode']==mode)&(d.group==group)&(d.metric==k)].iloc[0]
def fmt(v,k):return f'{v:.5f}' if k=='mse' else f'{v:.4f}'
def ms(r,k):return fmt(r.target_mean,k)+' ± '+fmt(r.target_sd,k)
def pc(mode,k,ref):return pr[(pr['mode']==mode)&(pr.metric==k)&(pr.reference==ref)].iloc[0]
def ref(r):return f'{r.paper_mean:.3f} ± {r.paper_sd:.3f}'
def fv(s,cap,h=None):fig(F/(s+'.png'),cap,h)
def pval(x):return f'{x:.2e}' if x<.001 else f'{x:.3f}'
start('Research report • 26 December 2026','Brain Latent Progression','Extended single-image and sequence-aware evaluation on ADNI MRI')
txt('Phase 2 | Reproduction-style study with frozen networks',12,17,'SansB',NAVY,space=12)
cards([('SINGLE IMAGE','75','20 individuals, A01'),('SEQUENCE','312','120 individuals, 6 batches'),('UNIQUE TARGETS','335','52 shared between modes')])
cards([('LM SSIM','0.9122','mean, higher is better'),('DCM SSIM','0.9136','mean, higher is better'),('LAS SAMPLES','64','25 DDIM steps per sample')])
head('Abstract')
para('<b>Objective.</b> Evaluate longitudinal brain MRI forecasting with BrLP, a conditional latent diffusion architecture, using the locally fitted linear auxiliary model (LM) from one input scan and a sequence-aware disease course model (DCM) [1–4].')
para('<b>Methods.</b> Completed A01 single-image results and six completed DCM batches were independently audited. We report all seven Table 2 endpoints, compare with the appropriate published internal and external rows, evaluate the source-image Copy baseline, stratify by diagnosis and forecast horizon, and quantify exploratory global uncertainty. Ten thousand subject-cluster bootstrap draws account for repeated targets.')
para('<b>Results.</b> LM achieved SSIM 0.9122 and MSE 0.00461; DCM achieved SSIM 0.9136 and MSE 0.00474. Both are close to the paper in SSIM but show higher internal-reference MSE. LM has favorable mean amygdala and lateral ventricle errors; DCM has favorable CSF error, but higher error in the other four regions. Copy outperforms both on mean SSIM/MSE. Global uncertainty positively tracks MSE (rho 0.727 LM; 0.538 DCM).')
callout('Interpretation.', 'Defensible as a completed, transparent independent experiment on these cohorts; not evidence of full benchmark replication, causal superiority of DCM, or clinical validation. No new voxel maps are available in the results archives.')
end()
start('1 / Data provenance','ADNI selection and download','Source image identification, split construction and traceability.')
para('BrLP uses longitudinal T1-weighted MRI from the Alzheimer’s Disease Neuroimaging Initiative (ADNI). The upstream dataset index is the starting point for identifying the scan Image UID, participant, split, chronological visit, age, sex and diagnosis. The local project validates the reference CSV against its expected SHA-256 and 9,266 rows; each image UID must be unique and match the ADNI I-number format. Participant grouping is essential: a scan is not an independent participant.')
para('The acquisition workflow was to identify the training Image UIDs from the split index, request/download the corresponding T1-weighted acquisitions through authorized ADNI access, and organize images by subject/visit. Training and validation were handled separately; the local LM extraction code expects two visits per subject, verifies the split and file hashes, and derives paired baseline/follow-up volumes. The exact historical lists of requested UIDs, training counts and download logs are not included in the supplied results and are not reconstructed.')
tab(['Split','Drive archives','Decimal GB','Role'],[[s,sum(x['split']==s for x in inv),f"{sum(x['bytes'] for x in inv if x['split']==s)/1e9:.2f}",role] for s,role in [('train','LM fit'),('validation','Model checks / selection'),('test','Held-out forecasts')]], [80,87,83,CW-250])
para('Archive inventory: Train B01_B02, C01–C04, C11–C14; Validation C01–C03; Test A01, A02, B01, C01–C05. Each listing has a checksum sidecar. Eight test archives exist; the DCM run covers six of them. Drive listings were inspected, not the 25.59 GB of archive contents. A01 LM covers one test batch; no completed LM A02 metrics were supplied.')
callout('Data governance.', 'ADNI data require authorized access. No participant-level MRI, scan IDs, manifests, segmentations, latent arrays or per-target tables are released to the public repository. The archive inventory and aggregate outcomes are sufficient to document the scope.')
end()
start('2 / Processing','From raw scan to model inputs','Upstream preprocessing protocol and local validation contracts.')
head('Training and validation')
para('The upstream BrLP REPR-DATA workflow describes N4 bias-field correction, brain extraction with SynthStrip, affine registration to MNI152 using ANTs, SynthSeg segmentation, and WhiteStripe intensity normalization. The project organized accessible preprocessed images and labels; extraction expects normalized NIfTI and segmentation to occupy the same 182 × 218 × 182, 1-mm MNI grid. Local checks reject wrong shape, affine, missing inputs and invalid volumes. The historical commands and QC images were not supplied, so these upstream operations are the documented protocol rather than newly verified run logs.')
para('Segmentation classes are combined into coarse anatomical regions and converted to normalized volume fractions using head-size normalization. Local LM fits Huber regression to paired visits: baseline and target age, sex, diagnosis, and baseline five ROI fractions (cortex, white matter, hippocampus, amygdala, lateral ventricles) are predictors of target ROI fractions. Validation data are kept separate for checks; only the auxiliary model is fitted locally. The frozen MRI generators are not retrained. The exact fit coefficients and historical Train/Validation manifests are unavailable in these result ZIPs.')
head('Held-out test preprocessing')
para('The same spatial and intensity processing is necessary for test MRI. The test scripts build checked work directories and chronological visit manifests from the registered scans. They retain baseline and true target images and segmentation for evaluation; no target image is presented to the generator as an input. Model-space utilities transform to approximately 1.5-mm resolution and a cropped/padded 122 × 146 × 122 grid. Input and output scaling must follow the pretrained model.')
tab(['Stage','Output / role'],[['ADNI UID lookup','Split-aware metadata and scan IDs'],['Preprocessing','MNI-aligned normalized scan + SynthSeg labels'],['Volume extraction','Five conditioning ROI fractions + head size'],['Test staging','Chronology, source history, forecast target; verified files'],['Inference','Predicted MRI + latent sample bank and completion record'],['Evaluation','Aligned true image, predicted segmentation, seven metrics']],[125,CW-125],tight=True)
end()
start('3 / Model and protocol','Single scan versus history','Architecture adapted from BrLP, paper §§3–4 and available source.')
para('<b>LM (single image):</b> first available scan as source, baseline diagnosis, sex and age, target age derived from visit months. The Huber auxiliary model estimates the future normalized regional volumes. The condition combines age/100, encoded sex and diagnosis, and five volume features. No ground-truth future anatomy is used for conditioning.')
para('<b>DCM (sequence-aware):</b> pretrained Leaspy disease-course models for CN, MCI and AD are personalized using the early chronological history (first floor(n/2) visits), and forecasts are made for the later visits. The most recent history MRI is the image condition. For 72 of 312 targets the history has only one visit. Source diagnosis is used in the network, avoiding future diagnosis leakage. True future scans are used only for evaluation.')
para('The frozen autoencoder encodes the source MRI into a spatial latent. ControlNet uses the starting scan and age/conditioning information to guide a denoising UNet. DDIM generates 64 independent target latents using 25 steps each. Latent Average Stabilization (LAS) averages the latents before decoding to a predicted MRI; the decoder output is restored to the evaluation-space lattice. Across runs, m and DDIM steps were unchanged. Per-case deterministic seed derivation, saved checksums and completion records support resume without overwriting finished images.')
tab(['Configuration','LM / A01','DCM / six batches'],[['Auxiliary','Locally fitted LM','Pretrained Leaspy DCM'],['History','First MRI only','Early visits; latest MRI'],['LAS / DDIM','64 / 25','64 / 25'],['Microbatch','1, low VRAM','4'],['Inference','CUDA, frozen nets','CUDA, frozen nets'],['SynthSeg','TensorFlow fast','Torch fast'],['Diagnosis','Baseline','Baseline'],['Completed','75 / 75','312 / 312']],[144,180,CW-324])
note('Run settings are taken from the archived configuration/freeze and available local sources. The DCM runner/evaluation wrapper digest differs from the available local snapshot; exact cross-run equivalence is not asserted.')
end()
start('4 / Evaluation','What was actually measured','Metrics calculated against the true follow-up scan.')
para('After inference, SynthSeg 2.0 predicts anatomical labels from the generated MRI. The evaluator resamples the true MRI to the prediction grid, clips each intensity volume at its 5th and 99.5th percentiles and min–max normalizes independently. The stored SSIM and MSE are rounded to three decimal places. Absolute errors in normalized anatomical volume fractions are multiplied by 100 and rounded to four decimals; units are percentage points (pp), not milliliters or percent relative error.')
tab(['Endpoint','Meaning / direction'],[['SSIM','3D structural similarity, higher is better. Sensitive to structural fidelity.'],['MSE','Mean squared normalized voxel error, lower is better.'],['Hippocampus','Absolute normalized ROI volume difference (pp), lower is better.'],['Amygdala','Same ROI volume error definition (pp).'],['Lateral ventricle','Same ROI volume error definition (pp).'],['Thalamus','Same ROI volume error definition (pp).'],['CSF','Same ROI volume error definition (pp).']],[132,CW-132])
para('<b>Copy baseline:</b> the appropriate source MRI is reused as if it were the future prediction, then scored against the same target. This tests whether the generative forecast adds value beyond no change. Source selection differs between LM and DCM, so comparing their Copy means directly is not a controlled comparison.')
para('<b>Statistics:</b> Table-level results are per-target mean ± sample SD. For dependence among repeated scans we resample subjects, keeping all their scans and model/Copy pairs (10,000 resamples, seed 42). We report target-weighted and equal-subject estimates, percentile 95% CIs, and paired subject-average t-tests with Holm adjustment over seven endpoints within each group. Subgroup tests and associations are exploratory.')
end()
start('5 / Primary results','All seven metrics','Observed mean ± sample SD; paper comparisons use the corresponding mode.')
tab(['Metric','LM A01','Paper internal LM','DCM 6 batches','Paper internal DCM'],[[n,ms(row('LM',k),k),ref(pc('LM',k,'internal')),ms(row('DCM',k),k),ref(pc('DCM',k,'internal'))] for n,k in zip(names,keys)],[105,100,92,107,CW-404],fontsize=7.6,tight=True)
fv('01_primary_metrics','Figure 1. Completed LM and DCM runs compared with the relevant internal paper means and SD. These are descriptive benchmark comparisons, not confidence-interval equivalence tests.',280)
para('SSIM is nearly identical to the published internal means. MSE is above the internal reference for both. LM amygdala and ventricle errors are numerically favorable; DCM CSF is favorable but hippocampus, amygdala, lateral ventricle and thalamus are worse than the matched internal DCM row. No single metric establishes anatomical correctness.')
end()
start('6 / Published benchmark','Metric-by-metric comparison','Table 2 of the supplied BrLP manuscript (arXiv:2502.08560v2).')
tab(['Metric','LM paper external','DCM paper external','LM Δ int.','DCM Δ int.'],[[n,ref(pc('LM',k,'external')),ref(pc('DCM',k,'external')),f"{pc('LM',k,'internal').relative_benefit_pct:+.1f}%",f"{pc('DCM',k,'internal').relative_benefit_pct:+.1f}%"] for n,k in zip(names,keys)],[111,112,112,83,CW-418],fontsize=8,tight=True)
fv('02_paper_difference','Figure 2. Direction-adjusted percentage difference relative to each published mean: positive is favorable, negative unfavorable. Reference values are rounded by the paper.',220)
para('For internal DCM, SSIM differs by only −0.00045; MSE is ~18.4% higher. Ventricle error is ~50.8% higher and the largest unfavorable relative gap; CSF is ~16.8% lower. Against external DCM, SSIM is +0.17% favorable and CSF is ~33.5% lower. The paper tests different cohorts and possibly evaluation environments; neither an equivalence margin nor individual paper scores are available. The comparison is descriptive.')
end()
start('7 / Batch-level results','Six DCM evaluations','Every evaluated batch contains 20 subjects and 52 targets.')
tab(['Batch']+['SSIM','MSE','Hipp.','Amyg.','Lat. vent.','Thal.','CSF'],[[b]+[fmt(row('DCM',k,'batch_'+b).target_mean,k) for k in keys] for b in ['A01','A02','B01','C01','C02','C03']],[63]+[(CW-63)/7]*7,fontsize=7.7,tight=True)
fv('03_dcm_batch_heatmap','Figure 3. Batch-wise direction-adjusted percentage differences from the corresponding internal DCM reference, not statistical significance.',310)
para('A01–C03 cover 120 distinct individuals and 312 follow-up targets. C04 and C05 remain unreported. The aggregate table also contains each batch’s SD, subject-weighted estimate, percentile CI, paired Copy results and a leave-B01-out sensitivity analysis; see machine-readable supplement.')
end()
start('8 / Baseline and uncertainty in estimates','Copy is a strong comparator','Do not mistake high similarity to the future scan for faithful longitudinal change.')
tab(['Metric','LM model','LM Copy','DCM model','DCM Copy'],[[n,fmt(row('LM',k).target_mean,k),fmt(row('LM',k).copy_target_mean,k),fmt(row('DCM',k).target_mean,k),fmt(row('DCM',k).copy_target_mean,k)] for n,k in zip(names,keys)],[125]+[(CW-125)/4]*4,tight=True)
fv('04_copy_baseline','Figure 4. Mean score of generator and its own Copy source on the same targets; target-weighted.',270)
para('LM has no SSIM/MSE target-level wins; DCM wins on SSIM for 3/312 and MSE for 8/312. Ventricle target-weighted means favor BrLP for both (LM 30.7% and DCM 3.8% error reduction versus respective Copy), but subject weighting makes DCM’s ventricle benefit negative. This is not a robust overall advantage.')
end()
start('9 / Subject-level inference','Repeated-measure-aware comparisons','Positive benefit means that BrLP outperforms its own Copy baseline.')
for mode in ['LM','DCM']:
    head(mode+' — paired subject-average effects')
    tab(['Metric','Benefit','95% bootstrap CI','Holm p','Wins / ties'],[[n,fmt(row(mode,k).subject_benefit,k),f"[{fmt(row(mode,k).paired_ci_low,k)}, {fmt(row(mode,k).paired_ci_high,k)}]",pval(row(mode,k).holm_p),f"{row(mode,k).brlp_wins} / {row(mode,k).ties}"] for n,k in zip(names,keys)],[100,72,151,82,CW-405],fontsize=7.6,tight=True)
para('With Holm-adjusted p&lt;0.05, Copy is superior on LM SSIM/MSE/amygdala and DCM SSIM/MSE/hippocampus/amygdala/thalamus. CIs are unadjusted percentile intervals and need not agree with the corrected t-tests. No adjusted endpoint favors BrLP. Treat these tests as within-cohort evidence, not tests against paper means.')
end()
start('10 / Matched comparison','Same target, different forecast conditions','Comparing within A01 reduces cohort confounding but does not equalize inputs.')
tab(['Metric','LM 52 targets','DCM 52 targets','DCM benefit (subject)'],[[n,fmt(r.lm_mean,k),fmt(r.dcm_mean,k),fmt(r.dcm_subject_benefit,k)] for n,k,(_,r) in zip(names,keys,m.iterrows())],[125,115,115,CW-355],tight=True)
fv('11_matched_targets','Figure 5. Matched A01 target-weighted mean difference, direction-adjusted and expressed as a percentage of the LM mean.',225)
para('Of 75 LM and 312 DCM predictions, 52 targets match across 20 participants: 387 predictions but 335 distinct target images, 120 unique people. Only 11 of those 52 targets use the same source MRI. Average matched horizons are 47.90 months for LM and 31.79 months for DCM. DCM has lower mean hippocampus and CSF error, higher mean lateral ventricle error. Subject-cluster intervals exclude zero for the unfavorable ventricle and favorable CSF contrasts, without multiplicity adjustment. Differences cannot be attributed solely to the auxiliary model.')
end()
start('11 / Subgroups','Diagnosis and forecasting horizon','Baseline diagnosis only; all subgroup findings are exploratory.')
fv('06_diagnosis','Figure 6. Per-target means for CN, MCI and AD, for each run. No causal inference between diagnostic groups.',300)
fv('07_horizon','Figure 7. Mean outcomes by forecast horizon (months), in both runs. Later forecast windows are generally more difficult for image fidelity; group composition and numbers vary.',295)
end()
start('12 / Uncertainty','Global predictive uncertainty','LATENT uncertainty is not localized MRI variance.')
para('BrLP uses LAS to stabilize predictions. The global uncertainty estimates the dispersion across the m sampled latent representations (paper Eq. 3). The available metric archives contain one scalar per prediction. Means ± SD: LM 0.2060 ± 0.0209, DCM 0.1910 ± 0.0316. Global uncertainty tends to be higher for difficult predictions. This is an association, not calibrated clinical confidence or a directly comparable variance scale across modes.')
fv('08_uncertainty_global','Figure 8. Global uncertainty quartiles and horizon; each displayed statistic is an aggregate of observed records. In LM the highest vs lowest uncertainty quartile changes mean SSIM 0.9244 → 0.8962 and MSE 0.00342 → 0.00616; DCM 0.9209 → 0.9040 and 0.00383 → 0.00585.',335)
para('Pooled Spearman correlations: uncertainty–SSIM −0.619 (LM) / −0.411 (DCM); uncertainty–MSE +0.727 / +0.538. Uncertainty–forecast horizon +0.326 / +0.119. The estimates relate global dispersion to observed errors; they do not prove voxel-local reliability.')
end()
start('13 / Uncertainty','Anatomical error and voxel maps','A genuine Figure 6-style panel requires MRI and saved latent-derived maps.')
fv('09_uncertainty_heatmap','Figure 9. Pooled Spearman associations for all seven metrics. Within-subject correlations in the supplementary table use a distinct estimand (demeaned Pearson). DCM ventricle association is +0.483 pooled but −0.033 within subject, consistent with possible between-subject composition effects.',235)
para('The paper visualizes ground truth, predicted MRI, voxel-wise uncertainty and error (Eq. 4). Local voxel analysis decodes the saved 64 latent samples and computes the sum of squared deviations from the decoder of mean Z, divided by 63. It aligns the true target to the prediction and compares raw decoded variance ranks to the squared normalized MRI error inside the baseline brain mask. The manuscript’s reported voxel correlation (0.63 ± 0.11) should not be equated to our global correlations.')
callout('Missing empirical maps.', 'The new results ZIP has CSV/JSON only. The Drive folders list input archives, not forecast images or latent banks. No current voxel-level map can be constructed honestly from global means. We supply a local figure-generation script that takes actual MRI, raw variance and normalized error NIfTI files; it requires authorized inputs and produces true axial/coronal/sagittal panels. No artificial MRI is presented as evidence.')
note('The earlier Phase 2 pilot included 3 voxel-correlation cases; its different implementation and small sample are historical, not part of this 387-prediction study. Do not mix its values with the current cohort.')
end()
start('14 / Execution and integrity','Runtime, completion and recovery','Recorded time per inference, not total queue time.')
fv('10_runtime','Figure 10. Recorded mean per-target inference runtime (with SD) and completed target counts. Conditions differ; this is not a controlled GPU speed benchmark.',240)
tab(['Run','Time/target (mean ± SD)','Sum of recorded inference','Evaluation'],[['LM A01','202.25 ± 16.13 s','4.21 h','1 h 09 min 24 s (log)'],['DCM six batches','109.89 ± 5.79 s','9.52 h','Not recorded in ZIP']],[104,151,125,CW-380])
para('The original local scheduler had 208 planned tasks including additional configurations/batches. The workflow was narrowed to the requested single-image runs. A Python venv path resolved into the base interpreter and lost TensorFlow; preserving the symlink via absolute() resolved that path problem. A01 inference completed 75/75, then evaluation initially failed at missing tabulate. After the dependency was installed and the queue resumed, it completed without discarding the inference outputs. Per-target SAVED and completion checks protect existing work. Later DCM results were supplied separately, with batch size 4 and Torch segmentation.')
para('Integrity: both A01 metric/config hashes and the DCM frozen per-target SHA-256 verified; no missing targets among the six reported batches. DCM recorded time is ~45.7% lower per target than LM, but hardware, execution configuration and source conditions differ, so no isolated acceleration claim is justified.')
end()
start('15 / Conclusion','What can we defend?','A credible partial reproduction, with transparent limitations.')
head('Evidence supported')
para('The two independently completed configurations yield SSIM close to BrLP’s reported Table 2 values. The observed patterns by time horizon and uncertainty are qualitatively consistent with increasingly difficult forecasts. All seven metrics, six DCM batch summaries, source baselines, subject-cluster intervals and exploratory subgroup summaries are reported without suppressing unfavorable values.')
head('What we cannot conclude')
para('Copy is much stronger on image-level metrics and most anatomical endpoints. Different history lengths, source images, horizons, auxiliary model fitting, segmenter backends, cohort composition, and possible overlap with the original pretrained network’s training set preclude a direct causal comparison or a claim that the original study has been fully reproduced. C04/C05, LM outside A01, retraining, clinical validation, and current voxel maps are not covered. The new DCM archive does not include exact preprocessing logs or full executable provenance.')
head('Recommended next steps')
para('Complete the same LM and DCM protocol for every test batch; establish participant-level disjointness against upstream model training; run both conditions on identical targets, source images and horizons with the same segmentation/evaluation backend; verify frozen weight and code hashes; generate real voxel maps from saved latent banks and align masks; add longitudinal change metrics relative to Copy and independently validate clinically meaningful change.')
head('References and artifacts')
para('[1] Puglisi et al., <i>Brain Latent Progression: Individual-based Spatiotemporal Disease Progression on 3D Brain MRIs via Latent Diffusion</i>, arXiv:2502.08560v2, supplied manuscript (Tables 2–3, uncertainty equations/figures). https://arxiv.org/abs/2502.08560<br/>[2] Upstream implementation and REPR-DATA documentation: https://github.com/LemuelPuglisi/BrLP<br/>[3] Authorized A01 evaluation archive: metrics.csv, eval_config.json, metrics_done.json.<br/>[4] Authorized DCM archive: report/freeze.json, per_target.csv, summary.csv, missing.csv, table2_context.csv, uncertainty_exploratory.csv.<br/>[5] Phase 2 project: https://github.com/Mohammadmsh84/BrLP/tree/main/Phase2')
note('Accompanying aggregate CSV/JSON files, reusable analysis and figure scripts are documented in the Phase 2 extended evaluation. Raw participant-level records and MRI are not public artifacts.')
end()
c.save();print(OUT)
