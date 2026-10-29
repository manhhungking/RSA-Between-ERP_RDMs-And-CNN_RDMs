function Build_Canonical_Eye0p80_AllSix()
% Independently rebuild all six EEG-CNN RSA caches from canonical Eye=.80 ERPs.
% No legacy EEG-RSA cache is read by this builder.

tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo))); summer=fileparts(n300);
erpDir=fullfile(n300,'EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026','06_ERP_real_world');
cnnRoot=fullfile(summer,'Stimulus','scenes','placenet365-fine-tuned-RSA','RDM_files');
outDir=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026','cache');
if ~isfolder(outDir),mkdir(outDir);end
auditDir=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');

models=["AlexNet-Places365","AlexNet-ImageNet","ResNet18-Places365", ...
    "ResNet18-ImageNet","ResNet50-Places365","ResNet50-ImageNet"];
layerCounts=[5 5 17 17 49 49];
participants=6:39; conditions=["good_attended","bad_attended", ...
    "good_distracted","bad_distracted"];
time_points=-100:4:596; ranges=[1 360;721 1080;361 720;1081 1440];
offsets=[0 360 360 720];

allRdm=cell(sum(layerCounts),1); allNames=strings(sum(layerCounts),1);
rdmPaths=strings(sum(layerCounts),1); modelIndices=cell(6,1); cursor=0;
for m=1:6
    names=layer_names(models(m));
    assert(numel(names)==layerCounts(m),'Layer inventory mismatch for %s.',models(m));
    ix=cursor+(1:numel(names));modelIndices{m}=ix;
    for l=1:numel(names)
        path=fullfile(cnnRoot,models(m),names(l)+".mat");
        % Resolve the documented AlexNet-ImageNet provenance discrepancy by
        % using the independent 720-image checkpoint rebuild for deep layers.
        if models(m)=="AlexNet-ImageNet" && ismember(names(l),["features_3","features_6","features_8","features_10"])
            path=fullfile(auditDir,"alexnet_imagenet_"+names(l)+"_rebuilt.mat");
        end
        q=load(path);f=fieldnames(q);assert(numel(f)==1,'Expected one RDM variable in %s.',path);
        r=double(q.(f{1}));assert(isequal(size(r),[720 720]) && all(isfinite(r),'all'));
        assert(max(abs(r-r'),[],'all')<1e-10 && max(abs(diag(r)))<1e-10);
        allRdm{ix(l)}=r;allNames(ix(l))=names(l);rdmPaths(ix(l))=path;
    end
    cursor=cursor+numel(names);
end
assert(cursor==142);

all_RSA=nan(34,142,4,175);accepted_bins=cell(34,1);valid_counts=zeros(34,4);
expectedChannels={'MiPf','LLPf','RLPf','LMPf','RMPf','LDFr','RDFr','LMFr', ...
    'RMFr','LLFr','RLFr','LMCe','RMCe','LDCe','RDCe','MiCe','MiPa', ...
    'LLTe','RLTe','LDPa','RDPa','LLOc','RLOc','LMOc','RMOc','MiOc'};
for p=1:34
    s=participants(p);q=load(fullfile(erpDir,sprintf('S%d.erp',s)),'-mat','ERP');ERP=q.ERP;
    assert(isequal(size(ERP.bindata),[30 175 1440]));
    assert(isequal({ERP.chanlocs(4:29).labels},expectedChannels));
    assert(max(abs(double(ERP.times(:)')-time_points))<1e-6);
    valid=find(double(ERP.ntrials.accepted(:))'>0);accepted_bins{p}=valid;
    assert(all(any(any(ERP.bindata(:,:,valid)~=0,1),2)),'Accepted bin with no ERP data in S%d.',s);
    data=double(ERP.bindata(4:29,:,valid));
    for c=1:4
        pos=find(valid>=ranges(c,1)&valid<=ranges(c,2));bins=valid(pos);
        ids=bins-offsets(c);n=numel(ids);assert(n>=100 && numel(unique(ids))==n);
        valid_counts(p,c)=n;tri=tril(true(n),-1);np=nnz(tri);
        cnnZ=zeros(np,142);
        for l=1:142,r=allRdm{l}(ids,ids);cnnZ(:,l)=rank_z(r(tri));end
        for ti=1:175
            allPatterns=double(squeeze(data(:,ti,:)));
            normalized=zscore(allPatterns,0,2);assert(all(isfinite(normalized),'all'));
            eegRdm=1-corr(normalized(:,pos),'Type','Spearman');eegZ=rank_z(eegRdm(tri));
            all_RSA(p,:,c,ti)=(cnnZ'*eegZ)/(np-1);
        end
    end
    fprintf('Canonical Eye=.80 RSA S%d complete (%d/34), valid GA/BA/GD/BD=%d/%d/%d/%d; %.1f min\n', ...
        s,p,valid_counts(p,:),toc/60);
end

save(fullfile(outDir,'canonical_eye0p80_all142_rsa.mat'),'all_RSA','participants', ...
    'conditions','time_points','accepted_bins','valid_counts','allNames','rdmPaths','modelIndices','-v7.3');
for m=1:6
    timecourse_RSA=all_RSA(:,modelIndices{m},:,:); %#ok<NASGU>
    layer_names_used=cellstr(allNames(modelIndices{m})); %#ok<NASGU>
    cnn_rdm_paths=cellstr(rdmPaths(modelIndices{m})); %#ok<NASGU>
    eeg_dataset='EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026'; %#ok<NASGU>
    eeg_normalization='zscore across all accepted stimulus bins per participant/time/electrode'; %#ok<NASGU>
    slug=lower(strrep(models(m),'-','_'));
    save(fullfile(outDir,"RSA_timecourse_data_cache_"+slug+"_rdm.mat"), ...
        'timecourse_RSA','time_points','participants','conditions','accepted_bins', ...
        'valid_counts','layer_names_used','cnn_rdm_paths','eeg_dataset','eeg_normalization','-v7.3');
end
fprintf('All six canonical Eye=.80 caches built independently in %.2f minutes.\n',toc/60);
end

function names=layer_names(model)
if startsWith(model,"AlexNet")
    names=["features_0","features_3","features_6","features_8","features_10"];
elseif startsWith(model,"ResNet18")
    names="conv1";
    for stage=1:4,for block=0:1,for conv=1:2
        names(end+1)=sprintf('layer%d_%d_conv%d',stage,block,conv); %#ok<AGROW>
    end,end,end
else
    names="conv1";blocks=[3 4 6 3];
    for stage=1:4,for block=0:blocks(stage)-1,for conv=1:3
        names(end+1)=sprintf('layer%d_%d_conv%d',stage,block,conv); %#ok<AGROW>
    end,end,end
end
names=names(:);
end

function z=rank_z(x)
x=double(x(:));assert(all(isfinite(x)) && numel(unique(x))>1);
r=tiedrank(x);z=(r-mean(r))/std(r,0);
end
