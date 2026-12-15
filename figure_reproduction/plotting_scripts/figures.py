"""Reproducible display-only reconstruction. No simulations, refits or statistical inference."""
from pathlib import Path
import json,hashlib,shutil
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Ellipse,Arc
from matplotlib.lines import Line2D
from matplotlib import font_manager
from PIL import Image,ImageOps
D=Path(__file__).resolve().parents[1]; F=D/'source_data/frozen'
fonts={f.name for f in font_manager.fontManager.ttflist}; FONT=next((x for x in ['Arial','Helvetica','DejaVu Sans'] if x in fonts),'DejaVu Sans')
plt.rcParams.update({'font.family':FONT,'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.linewidth':.7,'lines.linewidth':1.4,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
C={'SV':'#333333','DIMS':'#0072B2','HAL':'#D55E00'}; M={'SV':'^','DIMS':'o','HAL':'s'}; records=[]; registry=[]; captions={}; sources={}
read=lambda n:pd.read_csv(F/n)
params=read('step3_cohort_params.csv'); h1=read('step3_h1_variance_tests.csv');assert (h1[['sd_ratio_HAL_over_DIMS','sd_ratio_lo','sd_ratio_hi']]>0).all().all(); desc=read('step3_h1_summary.csv'); eyes=read('step3_eye_aggregates.csv'); h2=read('step3b_h2_eye_aggregates.csv'); mech=read('step3b_h2_mechanism_identifiable.csv'); reg=read('step3b_h2_regressions.csv'); sob=read('step3b_sobol_indices.csv')
metrics=['D_mean_total','F_myopic','delta_F_myopic','delta_D_mean','MTF_band','delta_MTF_rel','F_moderate','F_excessive']
labels=['Mean defocus (D)','Myopic fraction','Net myopic fraction','Defocus increment (D)','Band MTF','Relative MTF\nattenuation','Moderate-window\nfraction','Excessive-window\nfraction']
variables=['retinal_shape','retinal_tilt_deg','pupil_mm','lag_D','down_gaze_deg','vertex_mm','frame_slip_mm']; vlabels=['Axial shape','Retinal tilt','Pupil diameter','Accommodation lag','Downward gaze','Vertex distance','Frame slip']
regimes=['far_plus20','far_bilateral20','near_foveal0','near_bilateral20']; rtitles=['Distance +20°','Distance opposing ±20°','Near foveal 0°','Near opposing ±20°']
def panel(ax,l,title=''):
 pos=ax.get_position();ax.figure.text(pos.x0-.042,pos.y1+.012,l,fontsize=12,fontweight='bold',va='bottom');
 if title:ax.set_title(title,loc='left',pad=13)
def legend(ax,**kw):ax.legend(handles=[Line2D([],[],color=C[l],marker=M[l],label=l,ls='') for l in ['SV','DIMS','HAL'] if l in kw.pop('lenses',['SV','DIMS','HAL'])],frameon=False,**kw)
def record(fig,panelid,frame,src,cols,condition='',metric='',unit='dimensionless',ci='None'):
 path=F/src if (F/src).exists() else D/'source_data'/src
 registry.append(dict(asset_id=f'{fig}_{panelid}',figure_or_table=fig,panel=panelid,source_file=str(path.relative_to(D)),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_columns=';'.join(cols),filter_conditions=condition,aggregation_definition='Saved values; no inference recomputed',statistical_unit='Eye or saved estimate as specified',sample_size=len(frame),data_version='Frozen outputs',verification_status='EXACT_SOURCE_VALUES'))
 for idx,r in frame.iterrows():
  for col in cols:
   if col not in r or not pd.api.types.is_number(r[col]) or pd.isna(r[col]):continue
   records.append(dict(figure=fig,panel=panelid,metric=col,lens=r.get('lens',''),condition=condition,source_file=src,source_row=int(idx),source_keys=json.dumps({k:r[k] for k in ['eye_id','metric','aggregate','lens','field_deg','scenario','regime','variable','scope','model','predictor','baseline','record_type','group','grouping','definition','ring','grid','case','shape','frequency_cpd'] if k in r and pd.notna(r[k])},default=lambda v:v.item()),source_value=r[col],plotted_value=r[col],displayed_value=f'{r[col]:.6g}',confidence_interval_source=ci,sample_size=r.get('n',300 if 'eye_id'in frame else ''),unit='D' if col in ['D_mean_total','delta_D_mean','bare_rpr25_D','baseline_unilateral','baseline_bilateral'] else unit,difference=0,status='EXACT'))
def save(fig,name,caption,main=False,sourceframes=None):
 folder=D/'figures'/('main' if main else 'supplementary');p=folder/name
 fig.savefig(p.with_suffix('.svg'))
 fig.savefig(p.with_suffix('.png'),dpi=300)
 im=Image.open(p.with_suffix('.png')).convert('RGB'); im.thumbnail((1276,1800));im.save(D/'figures/preview'/f'{name}.png');ImageOps.grayscale(im).save(D/'figures/preview'/f'{name}_grayscale.png')
 # Approximate full-severity deuteranopia display transform; statistical plots also encode lens by shape.
 a=np.asarray(im)/255.; mat=np.array([[.367322,.860646,-.227968],[.280085,.672501,.047413],[-.01182,.04294,.968881]])
 linear=np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4);b=np.clip(linear@mat.T,0,1);b=np.where(b<=.0031308,12.92*b,1.055*b**(1/2.4)-.055)
 Image.fromarray((b*255).astype('uint8')).save(D/'figures/preview'/f'{name}_deuteranopia.png')
 captions[name]=caption
 if sourceframes:
  for tag,frame in sourceframes.items(): frame.to_csv(D/'source_data'/f'{name}_Source_Data_{tag}.csv',index=False)
 plt.close(fig);print('EXPORTED',name,flush=True)

# Figure1: geometric drawings are explicitly schematic; array coordinates are deterministic config geometry.
def figure1():
 fig=plt.figure(figsize=(180/25.4,234/25.4));gs=fig.add_gridspec(4,2,height_ratios=[1.05,1.16,1.08,.48],hspace=.64,wspace=.58,left=.10,right=.97,top=.96,bottom=.045)
 a=fig.add_subplot(gs[0,:]);a.axis('off');panel(a,'A','Spectacle–eye system · four refracting ocular surfaces')
 # schematic positions; no ray trace or quantitative surface curvature is asserted.
 for x,height in [(0,2.8),(12,2.1),(12.5,2.0),(15,1.35),(17,1.35)]:
  yy=np.linspace(-height,height,100);xx=x+.13*yy**2*(1 if x<16 else -1);a.plot(xx,yy,color='#333333',lw=1.3)
 t=np.linspace(-np.pi/2,np.pi/2,180);a.plot(25+5*np.cos(t),4*np.sin(t),color='#333333',lw=1.4)
 a.plot([-3,31],[0,0],color='#999999',ls='--',lw=.7)
 a.plot([-3,12,17,30],[.3,.3,.25,0],color='#999999',lw=1.2);a.plot([-3,12,17,29.3],[3.2,1.2,1.0,2.0],color='#999999',ls=':',lw=1.4)
 a.plot([14,14],[-1.4,1.4],color='#777777',lw=2.5)
 for text,xy,xytext in [('Spectacle lens',(0,-1.5),(-2,-4.8)),('Cornea: 2 surfaces',(12,1.8),(7,5)),('Crystalline lens: 2 surfaces',(16,-1.1),(10,-4.8)),('Entrance pupil',(14,1.1),(18,4.3)),('Posterior retina',(29.5,-2),(25,-4.8)),('Foveal direction',(30,0),(30,5.4))]:a.annotate(text,xy,xytext,fontsize=9,ha='center',arrowprops={'arrowstyle':'-','lw':.6})
 a.annotate('',(0,-3.1),(12,-3.1),arrowprops={'arrowstyle':'<->','lw':.7});a.text(6,-3.1,'Vertex distance',ha='center');a.text(-2,1.8,'Off-axis\nfield',ha='left');a.text(22,-.65,'Visual axis',ha='center');a.text(20,5,'Schematic ray paths',ha='center',color='#666666');a.set(xlim=(-4,35),ylim=(-6,6))
 # B contains arrays as inset axes, each shares identical physical limits.
 b=fig.add_subplot(gs[1,0]);b.axis('off');panel(b,'B','Lenslet geometry · same physical scale')
 centres=[];pitch=1.5
 for j in range(-24,25):
  for i in range(-24,25):
   x=pitch*(i+.5*(j%2));y=pitch*np.sqrt(3)*j/2
   if 4.7+.515<=np.hypot(x,y)<=16.5-.515:centres.append(('DIMS',x,y,1.03))
 layout=read('step2b_hal_ring_layout.csv')
 for _,r in layout.iterrows():
  for t in np.arange(int(r.N))*2*np.pi/int(r.N):centres.append(('HAL',r.r_effective_mm*np.cos(t),r.r_effective_mm*np.sin(t),1.1))
 array=pd.DataFrame(centres,columns=['lens','x_mm','y_mm','diameter_mm']);assert (array.lens=='DIMS').sum()==378;assert(array.lens=='HAL').sum()==1018
 for k,l in enumerate(['DIMS','HAL']):
  ax=b.inset_axes([k*.53,-.01,.48,.91]);ax.set_aspect('equal');ax.set(xlim=(-31,31),ylim=(-31,31),xticks=[-30,0,30],yticks=[-30,0,30]);ax.tick_params(labelsize=9,pad=1,length=2)
  for _,r in array[array.lens==l].iterrows():ax.add_patch(Circle((r.x_mm,r.y_mm),r.diameter_mm/2,fc='none',ec=C[l],lw=.30))
  ax.set_xlabel('x (mm)',labelpad=1);ax.set_title(l,pad=4,color=C[l]);
  if k==0:ax.set_ylabel('y (mm)',labelpad=0)
  else:ax.tick_params(labelleft=False)
 b.text(0,-.16,'378 DIMS; 1018 HAL lenslets\nHAL: modelled regularised array',transform=b.transAxes,fontsize=9,va='top')
 c=fig.add_subplot(gs[1,1]);panel(c,'C','Posterior geometry (schematic)');c.set_aspect('equal');t=np.linspace(0,2*np.pi,300)
 for z,style in [(9,':'),(11,'-'),(13,'--')]:c.plot(10*np.cos(t),z*np.sin(t)-z,ls=style,color='#555555',lw=1.1)
 c.plot([0,10],[ -11,-11],color='#888888',lw=.7);c.plot([0,0],[-11,0],color='#888888',lw=.7);c.text(4,-10,'aₓ',fontsize=10);c.text(.6,-6,'a_z',fontsize=10);c.scatter([0],[0],s=18,color='#333333',zorder=5)
 theta=np.deg2rad(5);x=10*np.cos(t);z=11*np.sin(t)-11;c.plot(x*np.cos(theta)+z*np.sin(theta),-x*np.sin(theta)+z*np.cos(theta),color='#999999',lw=1)
 c.annotate('Anchored posterior pole',xy=(0,0),xytext=(-12,4.5),fontsize=9,arrowprops={'arrowstyle':'-','lw':.6});c.text(-14,-29,'aᵧ: vertical semiaxis\n(out of plane)\nShape = a_z/aₓ',fontsize=9,va='top');c.annotate('Tilt θ',xy=(5,-1),xytext=(12,1),arrowprops={'arrowstyle':'-','lw':.6});c.set(xlim=(-16,18),ylim=(-43,8));c.axis('off')
 d=fig.add_subplot(gs[2,0]);panel(d,'D','Virtual cohort (n = 300 eyes)');d.scatter(params.shape_ratio,params.bare_rpr25_D,s=7,c='#555555',alpha=.6,rasterized=True);d.set(xlabel='Axial/equatorial ratio a_z/aₓ',ylabel='Bare-eye RPR at +25° (D)');d.text(0,-.40,'Simulated eyes under declared\nanatomical priors.',transform=d.transAxes,fontsize=9)
 e=fig.add_subplot(gs[2,1]);panel(e,'E','Field relative to visual axis')
 for y,(txt,angs) in enumerate(zip(rtitles,[[20],[-20,20],[0],[-20,20]])):
  e.text(.02,y-.27,txt,ha='left',va='center',fontsize=9,transform=e.get_yaxis_transform());e.plot([-25,25],[y,y],c='#cccccc',lw=.7)
  for x in angs:e.plot(x,y,'o',c='#333333',ms=4)
 e.axvline(0,color='#999999',ls='--',lw=.7);e.set(xlim=(-28,28),ylim=(3.6,-.6),yticks=[],xticks=[-20,0,20],xlabel='Object field (°)');e.text(-.35,-.42,'Nominal near: 400 mm, gaze 15° down,\nlag 1 D. Sobol gaze 0–20°; lag 0–1.5 D.',transform=e.transAxes,fontsize=9)
 w=fig.add_subplot(gs[3,:]);w.axis('off');w.text(.5,.4,'300 virtual eyes → individual finite-pupil carrier calibration\n→ shared within-eye SV carrier → paired SV / DIMS / HAL evaluation',ha='center',va='center',transform=w.transAxes,fontsize=10)
 record('Figure 1','D',params,'step3_cohort_params.csv',['eye_id','shape_ratio','bare_rpr25_D']);record('Figure 1','B',layout,'step2b_hal_ring_layout.csv',['N','r_effective_mm'])
 save(fig,'Figure_01_Optical_Model','Optical model geometry, spectacle lens configurations and virtual-cohort design. (A) Four refracting ocular surfaces, spectacle lens, entrance pupil and retinal sampling directions; ray paths and surface shapes are schematic, not computed focus locations. (B) Frozen DIMS and modelled regularised HAL arrays on identical millimetre axes, with 378 and 1018 lenslets, respectively. DIMS has 9.4-mm clear and 33-mm treatment diameters, 1.5-mm pitch and nominal +3.5-D addition; HAL has an effective 8.9-mm clear diameter. (C) Schematic ellipsoids distinguish axial/equatorial shape from tilt about an anchored posterior pole; aᵧ is perpendicular to the drawing. (D) All 300 literature-informed virtual eyes and their bare-eye unilateral +25° RPR. (E) Four sensitivity configurations; opposing fields are averaged within an eye. Field angle is relative to the instantaneous visual axis and is distinct from eye rotation, lens zone and retinal eccentricity. Nominal cohort reading uses 400 mm, 15° downward gaze and 1-D lag; Sobol independently varies gaze and lag over the displayed ranges. The workflow shares each eye’s calibrated carrier across SV, DIMS and HAL. Additional cohort geometry appears in Supplementary Figure S4.',True,{'cohort':params,'array_centres':array,'HAL_rings':layout})

def paired(ax,aggregate,metric,title,titlepad=12):
 p=eyes[(eyes['aggregate']==aggregate)&eyes.lens.isin(['DIMS','HAL'])].pivot(index='eye_id',columns='lens',values=metric).sort_index();assert p.shape==(300,2) and p.notna().all().all()
 jitter=((np.arange(300)*137)%300/299-.5)*.22
 for i,(idx,r) in enumerate(p.iterrows()):ax.plot([0+jitter[i],1+jitter[i]],[r.DIMS,r.HAL],c='#777777',alpha=.12,lw=.4,zorder=1)
 for x,l in enumerate(['DIMS','HAL']):
  ax.scatter(x+jitter,p[l],c=C[l],marker=M[l],s=8,alpha=.55,edgecolors='none',zorder=2,rasterized=True)
  row=desc[(desc['aggregate']==aggregate)&(desc.metric==metric)&(desc.lens==l)].iloc[0];ax.plot([x-.16,x+.16],[row['mean']]*2,color='#111111',lw=1.5,zorder=3)
 ax.set(xticks=[0,1],xticklabels=['DIMS','HAL'],xlim=(-.4,1.4));ax.set_title(title,loc='left',pad=titlepad);ax.set_ylabel('Defocus increment (D)' if metric=='delta_D_mean' else 'Net myopic fraction');return eyes[(eyes['aggregate']==aggregate)&eyes.lens.isin(['DIMS','HAL'])]
def figure2():
 fig=plt.figure(figsize=(180/25.4,220/25.4));gs=fig.add_gridspec(2,3,height_ratios=[2.0,1],left=.13,right=.96,bottom=.09,top=.94,hspace=.50,wspace=.63)
 a=fig.add_subplot(gs[0,:]);a.set_position([.37,.50,.59,.42]);panel(a,'A','HAL/DIMS SD ratio · all 16 original H1 comparisons');a.axvline(1,c='#999999',lw=.8);a.set_xscale('log')
 for j,agg in enumerate(['peripheral','reading']):
  data=h1[h1['aggregate']==agg].set_index('metric').loc[metrics];ys=np.arange(8)+(j-.5)*.23
  a.errorbar(data.sd_ratio_HAL_over_DIMS,ys,xerr=[data.sd_ratio_HAL_over_DIMS-data.sd_ratio_lo,data.sd_ratio_hi-data.sd_ratio_HAL_over_DIMS],fmt='o' if j==0 else 'D',color='#333333' if j==0 else '#888888',ms=4,capsize=2,lw=1.3,label='Distance peripheral' if j==0 else 'Near reading')
  record('Figure 2','A',data.reset_index(),'step3_h1_variance_tests.csv',['sd_ratio_HAL_over_DIMS','sd_ratio_lo','sd_ratio_hi'],agg,ci='Frozen 95% paired-bootstrap')
 a.set(yticks=range(8),yticklabels=labels,ylim=(7.7,-1.2),xlabel='HAL SD / DIMS SD (log scale)');a.legend(frameon=False,loc='upper center',bbox_to_anchor=(.58,1.0),ncol=2,fontsize=9);a.set_xticks([.25,.5,1,2,4]);a.set_xticklabels(['0.25','0.5','1','2','4']);a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter());a.text(-.40,-.19,'← Lower between-eye SD with HAL',transform=a.transAxes,fontsize=9);a.text(1,-.19,'Higher between-eye SD with HAL →',transform=a.transAxes,ha='right',fontsize=9)
 for i,(agg,metric,title) in enumerate([('peripheral','delta_F_myopic','Peripheral net fraction'),('peripheral','delta_D_mean','Peripheral defocus\nincrement'),('reading','delta_F_myopic','Near-reading net fraction')]):
  ax=fig.add_subplot(gs[1,i]);panel(ax,chr(66+i));fr=paired(ax,agg,metric,title,titlepad=28);r=h1[(h1['aggregate']==agg)&(h1.metric==metric)].iloc[0];ax.text(.5,1.03,f'SD ratio {r.sd_ratio_HAL_over_DIMS:.3f}',ha='center',transform=ax.transAxes,fontsize=9);record('Figure 2',chr(66+i),fr,'step3_eye_aggregates.csv',[metric],agg)
 save(fig,'Figure_02_Optical_Robustness','Outcome-dependent optical variability across distance and near viewing. (A) All 16 original H1 comparisons, eight outcomes in each viewing condition. Points are HAL/DIMS between-eye SD ratios; bars are frozen 95% paired-bootstrap intervals. A ratio below one indicates smaller between-eye SD with HAL, without implying clinical superiority. Distance peripheral values are within-eye equal averages of −25°, −15°, +15° and +25°; reading uses the nominal near foveal condition. Fractions and MTF are dimensionless; defocus is in dioptres. (B–D) All 300 matched virtual eyes for peripheral net myopic fraction, peripheral mean-defocus increment and reading net myopic fraction. Grey lines link the same eye; DIMS is blue/circles and HAL orange/squares; black bars are frozen means. Net quantities subtract the shared within-eye SV value. No distribution tails are removed. Table 2 reports Pitman–Morgan P values with the original 16-comparison Holm family; these tests are distinct from the bootstrap intervals. Complete paired distributions appear in Supplementary Figure S2.',True,{'H1_tests':h1,'H1_descriptives':desc,'eye_level':eyes[eyes['aggregate'].isin(['peripheral','reading'])]})

def figure3():
 fig=plt.figure(figsize=(180/25.4,225/25.4));gs=fig.add_gridspec(3,6,height_ratios=[.82,1.08,1],left=.16,right=.97,top=.94,bottom=.15,hspace=.75,wspace=1.3)
 a=fig.add_subplot(gs[0,:]);panel(a,'A','Baseline and outcome fields within the same eye');ang=np.array([-25,-15,15,25]);defs=[('1 · Unilateral / four-field',[25],ang),('2 · Same unilateral field',[25],[25]),('3 · Opposing / four-field',[-25,25],ang)]
 for i,(name,base,out) in enumerate(defs):
  y=2-i;a.text(-28,y+.36,name,ha='left',va='center',fontsize=9)
  for yy,used,marker in [(y+.12,base,'D'),(y-.12,out,'o')]:
   a.plot([-25,25],[yy,yy],c='#ddd',lw=.6)
   for x in ang:a.plot(x,yy,marker=marker,mfc='#444444' if x in used else 'white',mec='#444444',ms=4)
 a.set(xlim=(-30,31),ylim=(-.5,2.6),yticks=[],xticks=ang,xlabel='Horizontal object field (°)');a.spines[['left','right','top']].set_visible(False);a.text(.98,1.02,'Diamonds: baseline; circles: outcome\nFilled: included; hollow: excluded',ha='right',transform=a.transAxes,fontsize=9);a.text(.5,-.55,'Definition 3: opposing-field baseline, not complete four-field alignment.',ha='center',transform=a.transAxes,fontsize=9)
 definition=[('peripheral4','baseline_unilateral'),('plus25','baseline_unilateral'),('peripheral4','baseline_bilateral')]; rho=[]
 xvals=np.concatenate([h2[h2.scope==sc][bl].values for sc,bl in definition]);yvals=h2.delta_F_myopic.values
 for i,(sc,bl) in enumerate(definition):
  ax=fig.add_subplot(gs[1,i*2:i*2+2]);panel(ax,'B' if i==0 else '',f'Definition {i+1}')
  text=[]
  for l in ['DIMS','HAL']:
   fr=h2[(h2.scope==sc)&(h2.lens==l)];assert len(fr)==300;ax.scatter(fr[bl],fr.delta_F_myopic,s=7,c=C[l],marker=M[l],alpha=.55,rasterized=True,edgecolors='none');r=mech[(mech.record_type=='mechanism_aggregate')&(mech.scope==sc)&(mech.baseline==bl)&(mech.lens==l)].iloc[0];rho.append(dict(definition=i+1,lens=l,rho=r.delta_F_RPR_spearman));text.append(f'{l} ρ = {r.delta_F_RPR_spearman:.3f}');record('Figure 3',f'B{i+1}',fr,'step3b_h2_eye_aggregates.csv',[bl,'delta_F_myopic'],f'{sc};{bl}')
  ax.set(xlim=(xvals.min()-.15,xvals.max()+.15),ylim=(yvals.min()-.01,yvals.max()+.01),xlabel='Baseline RPR (D)');ax.text(.02,.04,'\n'.join(text),transform=ax.transAxes,fontsize=9)
  if i==0:ax.set_ylabel('Net myopic fraction')
  else:ax.tick_params(labelleft=False)
 record('Figure 3','C',mech[mech.record_type=='mechanism_aggregate'],'step3b_h2_mechanism_identifiable.csv',['delta_F_RPR_spearman'],'Three saved definitions');
 c=fig.add_subplot(gs[2,:3]);panel(c,'C','Spearman association');c.axvline(0,c='#999999',lw=.7)
 for i,r in pd.DataFrame(rho).iterrows():c.plot(r.rho,r.definition+(-.10 if r.lens=='DIMS' else .1),marker=M[r.lens],color=C[r.lens],ms=5)
 c.set(xlim=(-1,1),ylim=(3.5,.5),yticks=[1,2,3],yticklabels=['Definition 1','Definition 2','Definition 3'],xlabel='Spearman ρ');fig.legend(handles=[Line2D([],[],color=C[l],marker=M[l],ls='',label=l)for l in ['DIMS','HAL']],frameon=False,loc='lower center',ncol=2,bbox_to_anchor=(.3,.01))
 d=fig.add_subplot(gs[2,3:]);panel(d,'D','Adjusted RPR associations');d.axvline(0,c='#999999',lw=.7);fr=reg[(reg.model=='primary_SR')&(reg.scope=='peripheral4')&(reg.predictor=='Baseline_RPR')&reg.outcome.isin(['delta_F_myopic','MTF_band'])]
 for _,r in fr.iterrows():
  y=(0 if r.outcome=='delta_F_myopic' else 1)+(-.09 if r.lens=='DIMS' else .09);d.errorbar(r.beta_standardized,y,xerr=[[r.beta_standardized-r.beta_lo],[r.beta_hi-r.beta_standardized]],fmt=M[r.lens],color=C[r.lens],ms=4,capsize=2)
 d.set(yticks=[0,1],yticklabels=['Net fraction','Band MTF'],ylim=(1.5,-.5),xlim=(-1.05,.75),xlabel='Standardised β (HC3 95% CI)');d.text(.5,-.40,'Adjusted for spherical refraction\nand absolute retinal tilt',ha='center',transform=d.transAxes,fontsize=9);record('Figure 3','D',fr,'step3b_h2_regressions.csv',['beta_standardized','beta_lo','beta_hi'],'primary_SR;peripheral4;Baseline_RPR',ci='Frozen HC3 95% CI')
 save(fig,'Figure_03_RPR_Spatial_Dependency','Spatial definition of baseline peripheral refraction alters optical associations. (A) Baseline (diamonds) and outcome (circles) inclusion masks for three definitions; filled symbols are included fields, hollow symbols excluded. Definition 1 uses bare-eye +25° baseline with a four-field optical composite (−25°, −15°, +15°, +25°); definition 2 uses +25° for both; definition 3 averages the two outer baseline fields (−25°, +25°) against the four-field outcome. Definition 3 is opposing-field baseline, not complete four-field alignment. (B) Real frozen outputs for all 300 virtual eyes per lens and definition, using common axis ranges; blue circles are DIMS and orange squares HAL. Net myopic fraction is dimensionless and SV-subtracted. (C) Frozen Spearman coefficients, without invented uncertainty or correlation-difference significance. (D) Standardised baseline-RPR coefficients and HC3 95% confidence intervals from the primary four-field model, adjusted for spherical refraction and absolute retinal tilt. Partial correlations and the alternative adjustment model are reported separately in the supplementary tables. Subgroup comparisons appear in Supplementary Figure S3.',True,{'H2_eyes':h2,'H2_correlations':mech,'H2_regressions':reg})

def sobol_axis(ax,data,show_s1=False):
 ax.axvline(0,c='#999999',lw=.7)
 for j,l in enumerate(['DIMS','HAL']):
  fr=data[data.lens==l].set_index('variable').loc[variables];y=np.arange(7)+(j-.5)*.22
  ax.errorbar(fr.ST,y,xerr=[fr.ST-fr.ST_lo,fr.ST_hi-fr.ST],fmt=M[l],color=C[l],ms=4,lw=1.3,capsize=2)
  if show_s1:ax.plot(fr.S1,y,ls='',marker=M[l],mfc='white',mec=C[l],ms=4)
 ax.set(yticks=range(7),yticklabels=vlabels,ylim=(6.6,-.6));ax.axhline(1.5,color='#ddd',lw=.6);ax.axhline(4.5,color='#ddd',lw=.6)
 for t in ax.get_yticklabels()[:2]:t.set_fontweight('bold')
def figure4():
 fr=sob[(sob.regime.isin(regimes))&(sob.metric=='D_mean_total')];xmin=min(-.025,fr.ST_lo.min()-.025);xmax=max(1.025,fr.ST_hi.max()+.03)
 fig,axs=plt.subplots(2,2,figsize=(180/25.4,176/25.4));fig.subplots_adjust(left=.23,right=.97,top=.92,bottom=.11,wspace=.80,hspace=.53)
 for i,(ax,re,ttl) in enumerate(zip(axs.flat,regimes,rtitles)):
  data=fr[fr.regime==re];sobol_axis(ax,data);panel(ax,chr(65+i),ttl);ax.set_xlim(xmin,xmax);ax.set_xlabel('Total-order Sobol index S_T');record('Figure 4',chr(65+i),data,'step3b_sobol_indices.csv',['ST','ST_lo','ST_hi'],re+';D_mean_total',ci='Frozen block-bootstrap 95% CI')
 fig.legend(handles=[Line2D([],[],color=C[l],marker=M[l],label=l,ls='') for l in ['DIMS','HAL']],loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.6,1.005))
 save(fig,'Figure_04_Global_Sensitivity','Viewing configuration changes relative geometry sensitivity. Raw total-order Sobol indices S_T for mean ray-slope defocus (D) in distance +20° (A), distance opposing ±20° (B), near foveal 0° (C) and near opposing ±20° (D). Opposing fields are averaged within the same eye, not between eyes. DIMS is blue/circles and HAL orange/squares; horizontal bars are frozen 95% block-bootstrap intervals. All panels share the same axis range and seven-input order: anatomy (shape, tilt), viewing (pupil, lag, gaze) and wear (vertex distance, slip). Inputs were independently varied over declared ranges using 512 base samples and 4608 physical input points. No indices or intervals are clipped or renormalised; finite-sample departures from theoretical bounds remain in the source and full supplementary tables. Relative sensitivity is not an absolute variance or clinical effect. First-order indices, additional outcomes and the near unilateral configuration are preserved in the supplementary material. See Supplementary Figure S5 and Tables S7–S46 for additional sensitivity results.',True,{'Sobol_indices':sob,'Sobol_inputs':read('step3_sobol_evaluations.csv')})

def supplements():
 # S1 exact angular defocus and three saved complete spectra.
 fig,axs=plt.subplots(2,2,figsize=(180/25.4,155/25.4));fig.subplots_adjust(left=.13,right=.97,bottom=.11,top=.92,hspace=.59,wspace=.40)
 angular=read('step2_lens_validation.csv');spectra=pd.read_csv(D/'source_data/Reference_Eye_Saved_Spectra.csv')
 for l in C:
  fr=angular[(angular.lens==l)&(angular.scenario=='distance')].sort_values('field_deg');axs[0,0].plot(fr.field_deg,fr.D_mean_total,marker=M[l],color=C[l],ms=4,label=l)
 axs[0,0].set(xlabel='Object field (°)',ylabel='Mean defocus (D)');panel(axs[0,0],'A','Saved reference-eye angular sweep');axs[0,0].legend(frameon=False)
 for ax,i,(sc,ang) in zip([axs[0,1],axs[1,0],axs[1,1]],['B','C','D'],[('distance',15),('distance',25),('reading',0)]):
  for l in C:
   fr=spectra[(spectra.lens==l)&(spectra.scenario==sc)&(spectra.field_deg==ang)];ax.plot(fr.frequency_cpd,fr.mtf,c=C[l],ls={'SV':':','DIMS':'-','HAL':'--'}[l])
  ax.set(xlim=(0,60),ylim=(-.01,1.01),xlabel='Spatial frequency (cpd)',ylabel='MTF');panel(ax,i,f'{sc.title()} {ang}° · saved spectrum')
 record('Figure S1','A',angular,'step2_lens_validation.csv',['field_deg','D_mean_total'],'distance');record('Figure S1','B–D',spectra,'Reference_Eye_Saved_Spectra.csv',['frequency_cpd','mtf'])
 save(fig,'Figure_S1_Reference_Eye','Reference-eye optical performance and saved spectral diagnostics. (A) Actual saved distance-angle mean ray-slope defocus for one reference eye. (B–D) Complete saved MTF spectra at distance +15°, distance +25° and reading 0°. Curves connect saved frequency samples; no angle-dependent MTF sweep is invented. SV is black/dotted, DIMS blue/solid and HAL orange/dashed. These reference-eye diagnostics are distinct from the 300-eye cohort; numerical convergence and calibration results are retained in the supplementary tables and Figure S6.',sourceframes={'angular':angular,'spectra':spectra})
 for agg,sheet in [('peripheral','Distance'),('reading','Reading')]:
  fig,axs=plt.subplots(4,2,figsize=(180/25.4,247/25.4));fig.subplots_adjust(left=.14,right=.97,bottom=.055,top=.95,hspace=.8,wspace=.55)
  for i,(ax,met,lab) in enumerate(zip(axs.flat,metrics,labels)):
   fr=paired(ax,agg,met,lab);ax.set_ylabel('D' if met in ['D_mean_total','delta_D_mean'] else 'Dimensionless');panel(ax,chr(65+i));record('Figure S2',sheet+chr(65+i),fr,'step3_eye_aggregates.csv',[met],agg)
  save(fig,f'Figure_S2_{sheet}','Complete distributions of absolute and incremental optical outcomes ('+sheet.lower()+'). All eight original H1 outcomes in 300 matched virtual eyes; blue circles denote DIMS, orange squares HAL, grey lines connect the same eye and black bars show frozen means. Fractions and MTF are dimensionless; defocus is in dioptres. Distance values average −25°, −15°, +15° and +25° within each eye; reading is nominal near foveal viewing. Both sheets together preserve all 16 comparisons. No tails are excluded.',sourceframes={'eye_level':eyes[eyes['aggregate']==agg]})
 # S3 source group summaries with explicit zero-count gaps.
 old=read('step3_h2_group_summary.csv');new=read('step3b_h2_groups.csv');groupmetrics=['F_myopic','delta_F_myopic','F_moderate','F_excessive','flip_to_myopic']; glabs=['Myopic fraction','Net fraction','Moderate-window fraction','Excessive-window fraction','Positive-to-negative fraction']
 fig,axs=plt.subplots(5,2,figsize=(180/25.4,265/25.4));fig.subplots_adjust(left=.13,right=.97,top=.95,bottom=.07,hspace=.75,wspace=.42)
 for col in [0,1]:
  for i,(met,lab) in enumerate(zip(groupmetrics,glabs)):
   ax=axs[i,col];panel(ax,chr(65+i*2+col),('Unilateral' if col==0 else 'Opposing')+' baseline\n'+lab)
   for j,l in enumerate(['DIMS','HAL']):
    if col==0:fr=old[(old.grouping=='rpr_group')&(old['aggregate']=='peripheral')&(old.metric==met)&(old.lens==l)]
    else:fr=new[(new.definition=='bilateral_baseline')&(new.scope=='peripheral4')&(new.outcome==met)&(new.lens==l)]
    if fr.empty and col==1:fr=new[(new.definition.str.contains('bilateral'))&(new.scope=='peripheral4')&(new.outcome==met)&(new.lens==l)]
    for k,g in enumerate(['hyperopic','emmetropic','myopic']):
     rr=fr[fr.group==g]
     if rr.empty and g=='emmetropic':rr=fr[fr.group.isin(['near_emmetropic','near-emmetropic'])]
     if rr.empty:continue
     r=rr.iloc[0]
     if r.n==0 or not np.isfinite(r['mean']):continue
     ax.errorbar(k+(j-.5)*.16,r['mean'],yerr=[[r['mean']-r.mean_lo],[r.mean_hi-r['mean']]],fmt=M[l],color=C[l],ms=4,capsize=2)
   ax.set(xticks=range(3),xticklabels=(["Hyperopic\nn=152","Near-emm.\nn=109","Myopic\nn=39"] if col==0 else ["Hyperopic\nn=154","Near-emm.\nn=146","Myopic\nn=0"]),ylabel='Fraction',xlim=(-.5,2.5));ax.tick_params(axis='x',labelsize=9)
   if col==1:ax.text(2,.5,'Not estimable\n(n = 0)',ha='center',transform=ax.get_xaxis_transform(),fontsize=9)

 record('Figure S3','A,C,E,G,I',old[old.grouping=='rpr_group'],'step3_h2_group_summary.csv',['n','mean','mean_lo','mean_hi'],'peripheral');record('Figure S3','B,D,F,H,J',new[new.definition=='bilateral_baseline'],'step3b_h2_groups.csv',['n','mean','mean_lo','mean_hi'],'peripheral4');
 save(fig,'Figure_S3_RPR_Subgroups','Optical outcomes stratified by baseline peripheral refraction. All five original comparisons are retained for unilateral +25° and opposing outer-field baseline groups, using the four-field outcome. Symbols are frozen group means with saved 95% bootstrap intervals. Blue circles are DIMS and orange squares HAL; group counts are printed below each panel. Hyperopic RPR >0.5 D; near-emmetropic −0.5 to +0.5 D; myopic <−0.5 D. The opposing-field myopic group is empty and explicitly not estimable. Myopic fraction uses D<−0.5 D; moderate window −4≤D<−0.5 D; excessive window D<−4 D. These windows are descriptive optical thresholds, without a validated beneficial or harmful dose interpretation. Fractions use transmitted energy of valid rays; sign change uses jointly accepted finite lens/SV rays, lens-energy weights, SV defocus ≥0 and lens defocus <0. No empty group is represented as zero.',sourceframes={'unilateral':old,'opposing':new})
 fig,axs=plt.subplots(2,2,figsize=(180/25.4,150/25.4));fig.subplots_adjust(left=.14,right=.97,top=.94,bottom=.12,hspace=.6,wspace=.45)
 pairs=[('shape_ratio','bare_rpr25_D','Axial/equatorial ratio','Bare-eye +25° RPR (D)'),('theta_nt_deg','vertical_ratio','Retinal tilt (°)','Vertical/horizontal aᵧ/aₓ'),('sr_d','al_mm','Spherical refraction (D)','Axial length (mm)'),('sr_d','rear_radius_mm','Spherical refraction (D)','Calibrated rear radius (mm)')];pr=params.assign(vertical_ratio=params.ay_mm/params.ax_mm)
 for i,(ax,(x,y,xl,yl)) in enumerate(zip(axs.flat,pairs)):ax.scatter(pr[x],pr[y],c='#555555',s=8,alpha=.6,rasterized=True);ax.set(xlabel=xl,ylabel=yl);panel(ax,chr(65+i))
 record('Figure S4','A–D',params,'step3_cohort_params.csv',['shape_ratio','bare_rpr25_D','theta_nt_deg','ay_mm','ax_mm','sr_d','al_mm','rear_radius_mm']);
 save(fig,'Figure_S4_Cohort_Geometry','Virtual-cohort geometry and individual calibration. All 300 literature-informed simulated eyes, showing axial/equatorial shape and unilateral bare-eye RPR, vertical/horizontal ratio and retinal tilt, spherical refraction and axial length, and each eye’s calibrated spectacle rear radius. Vertical ratio is a direct geometric display transformation aᵧ/aₓ. Points are modelled eyes under declared anatomical priors, not clinical observations.',sourceframes={'cohort':pr})
 extra=sob[sob.regime=='near_plus20'];ms=list(extra.metric.unique());fig,axs=plt.subplots(2,2,figsize=(180/25.4,190/25.4));fig.subplots_adjust(left=.24,right=.97,top=.93,bottom=.10,hspace=.55,wspace=.8)
 for i,(ax,met) in enumerate(zip(axs.flat,ms)):
  fr=extra[extra.metric==met];sobol_axis(ax,fr,True);ax.set_xlim(min(-.08,extra[['S1','ST_lo']].min().min()-.03),max(1.08,extra.ST_hi.max()+.03));panel(ax,chr(65+i),dict(zip(metrics,labels)).get(met,met));ax.set_xlabel('Sobol index');record('Figure S5',chr(65+i),fr,'step3b_sobol_indices.csv',['S1','ST','ST_lo','ST_hi'],'near_plus20')
 fig.text(.55,.985,'Near unilateral +20° · filled S_T (95% CI), hollow S1',ha='center',va='top',fontsize=10)
 save(fig,'Figure_S5_Additional_Sensitivity','Additional near unilateral +20° sensitivity configuration. Four saved optical outcomes are displayed for all seven independent inputs. Filled blue circles/DIMS and orange squares/HAL show raw total-order indices with 95% block-bootstrap intervals; hollow symbols show first-order estimates. No clipping or renormalisation is applied. Complete first- and total-order estimates with both confidence intervals for all five configurations and all outcomes remain in the supplementary tables and machine-readable source.',sourceframes={'all_indices':sob})
 fig,axs=plt.subplots(2,2,figsize=(180/25.4,155/25.4));fig.subplots_adjust(left=.14,right=.97,top=.93,bottom=.11,hspace=.65,wspace=.46);grid=read('step3_grid_convergence.csv');ext=read('step3_extended_resolution_audit.csv');near=read('step3b_regime_resolution.csv')
 for ax,col,title,l in [(axs[0,0],'abs_error_D','Reference-grid defocus error (D)','A'),(axs[0,1],'abs_error_MTF_band','Reference-grid band-MTF error','B')]:
  for lens in C:
   fr=grid[grid.lens==lens];ax.scatter(fr.grid,fr[col],c=C[lens],marker=M[lens],s=15,alpha=.65)
  ax.set(xlabel='Pupil grid',ylabel='Absolute error');panel(ax,l,title)
 for ax,col,title,l in [(axs[1,0],'error_D','Extended-grid defocus error (D)','C'),(axs[1,1],'error_MTF_band','Extended-grid band-MTF error','D')]:
  for lens in C:
   fr=ext[ext.lens==lens];ax.scatter(fr.grid,fr[col],c=C[lens],marker=M[lens],s=15,alpha=.65)
  ax.set(xlabel='Pupil grid',ylabel='Absolute error');panel(ax,l,title)
 record('Figure S6','A–B',grid,'step3_grid_convergence.csv',['grid','abs_error_D','abs_error_MTF_band']);record('Figure S6','C–D',ext,'step3_extended_resolution_audit.csv',['grid','error_D','error_MTF_band']);
 save(fig,'Figure_S6_Grid_Audit','Frozen grid-resolution audits. Saved absolute errors relative to the stated high-resolution reference for the original grid audit (A–B) and extended tail-case audit (C–D). SV is black/triangles, DIMS blue/circles and HAL orange/squares. Each point is a saved condition/grid comparison, not an independent virtual eye or statistical confidence interval. The additional opposing near-field audit is retained in the source data and supplementary tables. Finite-pupil calibration diagnostics are likewise preserved in the supplementary information.',sourceframes={'original':grid,'extended':ext,'near':near,'calibration':read('step2b_focus_diagnostics.csv')})
 poly=read('step3_polychromatic_check.csv');fig,axs=plt.subplots(1,2,figsize=(180/25.4,88/25.4));fig.subplots_adjust(left=.13,right=.96,bottom=.21,top=.85,wspace=.5)
 for l in C:
  fr=poly[poly.lens==l];axs[0].scatter(fr.mono_MTF_band,fr.poly_MTF_band,color=C[l],marker=M[l],s=24);axs[1].scatter(fr.field_deg,fr.bias,color=C[l],marker=M[l],s=24)
 axs[0].plot([0,1],[0,1],c='#999999',ls='--',lw=.7);axs[0].set(xlabel='Monochromatic band MTF',ylabel='Polychromatic band MTF',xlim=(-.02,1),ylim=(-.02,1));axs[1].axhline(0,c='#999999',lw=.7);axs[1].set(xlabel='Object field (°)',ylabel='Polychromatic − mono MTF');panel(axs[0],'A','Saved spectral comparisons');panel(axs[1],'B','Signed spectral bias');axs[1].legend(handles=[Line2D([],[],color=C[l],marker=M[l],ls='',label=l)for l in C],frameon=False)
 record('Figure S7','A–B',poly,'step3_polychromatic_check.csv',['mono_MTF_band','poly_MTF_band','bias','field_deg']);
 save(fig,'Figure_S7_Spectral_Audit','Saved monochromatic and polychromatic band-MTF comparisons. All 36 saved checks are retained, spanning the declared reference shapes, viewing conditions, fields and lens designs. (A) Direct comparison with an identity reference. (B) Saved signed bias, polychromatic minus monochromatic. Symbols identify SV (black triangles), DIMS (blue circles) and HAL (orange squares). These are diagnostic model cases, not cohort confidence intervals or a frequency-resolved cohort reconstruction.',sourceframes={'spectral_checks':poly})
 layout=read('step3_layout_sensitivity.csv');rings=read('step2b_hal_ring_layout.csv');fig,axs=plt.subplots(1,2,figsize=(180/25.4,100/25.4));fig.subplots_adjust(left=.14,right=.96,bottom=.22,top=.84,wspace=.5)
 for agg,m in [('peripheral','o'),('reading','s')]:
  fr=layout[layout['aggregate']==agg];axs[0].scatter(fr.default_SD_ratio,fr.literal_SD_ratio,marker=m,c='#444444',s=25,label=agg)
 lo=min(layout.default_SD_ratio.min(),layout.literal_SD_ratio.min())*.9;hi=max(layout.default_SD_ratio.max(),layout.literal_SD_ratio.max())*1.1;axs[0].plot([lo,hi],[lo,hi],c='#999999',ls='--',lw=.7);axs[0].set(xlabel='Regularised HAL/DIMS SD ratio',ylabel='Literal HAL/DIMS SD ratio',xlim=(lo,hi),ylim=(lo,hi));axs[0].legend(frameon=False)
 axs[1].plot(rings.ring,rings.r_source_mm,'o-',c='#555555',label='Source rings');axs[1].plot(rings.ring,rings.r_effective_mm,'s--',c='#999999',label='Regularised rings');axs[1].set(xlabel='Ring number',ylabel='Ring radius (mm)');axs[1].legend(frameon=False);panel(axs[0],'A','Saved 30-eye layout check');panel(axs[1],'B','Actual HAL ring geometry')
 record('Figure S8','A',layout,'step3_layout_sensitivity.csv',['default_SD_ratio','literal_SD_ratio']);record('Figure S8','B',rings,'step2b_hal_ring_layout.csv',['ring','r_source_mm','r_effective_mm']);
 save(fig,'Figure_S8_Layout_Audit','Literal versus regularised HAL layout sensitivity. (A) All 16 frozen outcome/task SD-ratio comparisons from the saved 30-eye layout subset, with peripheral and reading conditions distinguished by marker; the identity line is descriptive. (B) Source and effective regularised HAL ring radii; ring count and lenslet diameter are unchanged. Complete H2 differences, sign checks and paired changes are retained in the source table. This diagnostic subset is distinct from the primary 300-eye H1 analysis.',sourceframes={'layout_statistics':layout,'HAL_rings':rings})

if __name__=='__main__':
 figure1();figure2();figure3();figure4();supplements()
 pd.DataFrame(records).to_csv(D/'reports/FIGURE_DATA_VERIFICATION.csv',index=False)
 prior=pd.read_csv(D/'reports/FIGURE_TABLE_SOURCE_REGISTRY.csv');pd.concat([prior,pd.DataFrame(registry)],ignore_index=True).drop_duplicates('asset_id',keep='last').to_csv(D/'reports/FIGURE_TABLE_SOURCE_REGISTRY.csv',index=False)
 (D/'source_data/figure_captions.json').write_text(json.dumps(captions,ensure_ascii=False,indent=2));(D/'qa/plot_environment.json').write_text(json.dumps({'font':FONT,'matplotlib':matplotlib.__version__,'numpy':np.__version__,'pandas':pd.__version__,'width_mm':180,'tick_pt':9,'line_pt':1.4,'backend':'Agg'},indent=2))
