function EEG_Preprocess_Step4_6_Core(participants,makeGrand)
cfg=EEG_Preprocessing_Config();
if nargin<1 || isempty(participants), participants=cfg.participants; end
if nargin<2, makeGrand=true; end
for d={cfg.step4_dir,cfg.step5_dir,cfg.erp_dir,cfg.grand_dir}, if ~isfolder(d{1}),mkdir(d{1});end,end
write_binlist(cfg.binlist_file); eeglab nogui;
% EEGLAB startup currently prioritizes an old ERPLAB v11 plug-in, which
% lacks pop_creabasiceventlist.  Use the locally installed v12.01 API for
% EventList/BinLister while retaining the same paper-specified operations.
erplab12 = getenv('ERPLAB_ROOT');
if ~isempty(erplab12)
 addpath(genpath(erplab12),'-begin');
end
assert(exist('pop_creabasiceventlist','file')==2, ...
 ['ERPLAB 12.01 API is not on the MATLAB path. Add it before running or ' ...
  'set the ERPLAB_ROOT environment variable.']);
for s=participants
 if isfile(fullfile(cfg.erp_dir,sprintf('S%d.erp',s)))
  fprintf('S%d already completed through ERP creation; skipping.\n',s);
  continue
 end
 EEG=pop_loadset('filename',sprintf('S%d_relabeled.set',s),'filepath',cfg.step3_dir);
 EEG=pop_creabasiceventlist(EEG,'AlphanumericCleaning','on','BoundaryNumeric',{-99},'BoundaryString',{'boundary'});
 EEG=pop_binlister(EEG,'BDF',cfg.binlist_file,'SendEL2','EEG','UpdateEEG','on','Warning','off','Report','off');
 EEG=pop_epochbin(EEG,cfg.epoch_ms,cfg.baseline_ms); pop_saveset(EEG,'filename',sprintf('S%d_binned_epoched.set',s),'filepath',cfg.step4_dir);
 EEG=pop_artmwppth(EEG,'Channel',cfg.scalp_channels,'Flag',1,'LowPass',-1,'Threshold',cfg.artifact_threshold_uV,'Twindow',[-100 596],'Windowsize',cfg.artifact_window_ms,'Windowstep',cfg.artifact_step_ms);
 pop_saveset(EEG,'filename',sprintf('S%d_artifact_marked.set',s),'filepath',cfg.step5_dir);
 ERP=pop_averager(EEG,'Criterion','good','ExcludeBoundary','on','SEM','on','Warning','off'); assert(ERP.nbin==1440 && isequal(ERP.times,-100:4:596));
 pop_savemyerp(ERP,'erpname',sprintf('S%d_real_world_1440bins',s),'filename',sprintf('S%d.erp',s),'filepath',cfg.erp_dir,'Warning','off');
end
if ~makeGrand, return; end
for i=1:numel(cfg.participants)
 S=load(fullfile(cfg.erp_dir,sprintf('S%d.erp',cfg.participants(i))),'-mat','ERP');
 if i==1,G=S.ERP; sumdata=zeros(size(G.bindata));nvalid=zeros(1,G.nbin);end
 v=S.ERP.ntrials.accepted>0;sumdata(:,:,v)=sumdata(:,:,v)+S.ERP.bindata(:,:,v);nvalid(v)=nvalid(v)+1;
end
G.bindata=sumdata./reshape(max(nvalid,1),1,1,[]);G.ntrials.accepted=nvalid;G.erpname='ERP_Grand_Averaged_paper_method';
pop_savemyerp(G,'erpname',G.erpname,'filename','ERP_Grand_Averaged.erp','filepath',cfg.grand_dir,'Warning','off');
end
function write_binlist(file)
f=fopen(file,'w');assert(f>0);c=onCleanup(@()fclose(f));
for b=1:1440,fprintf(f,'bin %d\nEvent %d\n.{%d}\n\n',b,b,b);end
end
