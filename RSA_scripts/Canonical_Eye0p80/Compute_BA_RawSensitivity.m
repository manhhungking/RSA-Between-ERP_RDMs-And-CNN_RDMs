function Compute_BA_RawSensitivity()
% Read-only sensitivity rebuild without across-stimulus electrode z-scoring.
% Output is isolated from canonical caches and must not replace them.
tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo)));
erpDir=fullfile(n300,'EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026','06_ERP_real_world');
canonical=load(fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026','cache', ...
    'canonical_eye0p80_all142_rsa.mat'),'rdmPaths','participants','time_points', ...
    'accepted_bins','valid_counts','modelIndices','allNames');
outDir=fullfile(repo,'RSA_Outputs','BA_Explanatory_Audit_Canonical_Eye0p80','Sensitivity');
if ~isfolder(outDir),mkdir(outDir);end
allRdm=cell(142,1);
for l=1:142
    q=load(canonical.rdmPaths(l)); f=fieldnames(q); allRdm{l}=double(q.(f{1}));
end
ranges=[1 360;721 1080;361 720;1081 1440]; offsets=[0 360 360 720];
raw_RSA=nan(34,142,4,175);
for p=1:34
    s=canonical.participants(p); q=load(fullfile(erpDir,sprintf('S%d.erp',s)),'-mat','ERP'); E=q.ERP;
    valid=find(double(E.ntrials.accepted(:))'>0); assert(isequal(valid,canonical.accepted_bins{p}));
    data=double(E.bindata(4:29,:,valid));
    for c=1:4
        pos=find(valid>=ranges(c,1)&valid<=ranges(c,2)); ids=valid(pos)-offsets(c);
        n=numel(ids); tri=tril(true(n),-1); np=nnz(tri); cnnZ=zeros(np,142);
        for l=1:142, r=allRdm{l}(ids,ids); cnnZ(:,l)=rank_z(r(tri)); end
        for ti=1:175
            patterns=double(squeeze(data(:,ti,pos))); eeg=1-corr(patterns,'Type','Spearman');
            eegZ=rank_z(eeg(tri)); raw_RSA(p,:,c,ti)=(cnnZ'*eegZ)/(np-1);
        end
    end
    fprintf('Raw sensitivity S%d complete (%d/34), %.1f min\n',s,p,toc/60);
end
participants=canonical.participants; time_points=canonical.time_points; %#ok<NASGU>
modelIndices=canonical.modelIndices; allNames=canonical.allNames; %#ok<NASGU>
normalization='none; canonical mapping/accepted bins/CNN RDMs otherwise unchanged'; %#ok<NASGU>
save(fullfile(outDir,'raw_all142_RSA.mat'),'raw_RSA','participants','time_points', ...
    'modelIndices','allNames','normalization','-v7.3');
fprintf('Canonical Eye=.80 raw sensitivity complete in %.2f min.\n',toc/60);
end
function z=rank_z(x)
x=double(x(:)); r=tiedrank(x); z=(r-mean(r))/std(r,0);
end
