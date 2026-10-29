function Analyze_BA_Canonical()
% Read-only descriptive analysis of the canonical bad-attended pattern.
% Outputs are isolated; canonical caches/statistics/manuscript are unchanged.
tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo))); summer=fileparts(n300);
canon=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026');
out=fullfile(repo,'RSA_Outputs','BA_Explanatory_Audit_Canonical_Eye0p80');
tabdir=fullfile(out,'Tables'); if ~isfolder(tabdir),mkdir(tabdir);end
models={'AlexNet','AlexNet','ResNet18','ResNet18','ResNet50','ResNet50'};
pre={'Places365','ImageNet','Places365','ImageNet','Places365','ImageNet'};
slugs={'alexnet_places365','alexnet_imagenet','resnet18_places365','resnet18_imagenet','resnet50_places365','resnet50_imagenet'};
conds={'GA','BA','GD','BD'}; fullconds={'Good-attended','Bad-attended','Good-distracted','Bad-distracted'};
times=-100:4:596; windows=[0 596;80 200;250 350]; windowNames={'Poststimulus','Early','N300-range'};
all=load(fullfile(canon,'cache','canonical_eye0p80_all142_rsa.mat'));
raw=load(fullfile(out,'Sensitivity','raw_all142_RSA.mat'),'raw_RSA');
assert(isequal(size(all.all_RSA),size(raw.raw_RSA)));

profileRows={}; participantRows={}; pairRows={}; mechanismRows={}; layerRows={};
for m=1:6
    idx=all.modelIndices{m}; X=all.all_RSA(:,idx,:,:); L=numel(idx);
    stat=load(fullfile(canon,'Statistics',[slugs{m} '_canonical_inference.mat']),'result');
    for c=1:4
        groupMap=squeeze(mean(X(:,:,c,:),1)); meanTime=mean(groupMap,1); [peak,peakIdx]=max(meanTime);
        tmap=squeeze(stat.result.tmap(:,c,:)); forming=tmap>tinv(.95,33);
        sig=stat.result.cluster_results{c}.significant_mask;
        for w=1:3
            tm=times>=windows(w,1)&times<=windows(w,2);
            vals=squeeze(mean(X(:,:,c,tm),[2 4])); [mu,sd,lo,hi,dz]=describe(vals);
            for p=1:34
                participantRows(end+1,:)={models{m},pre{m},p+5,fullconds{c},windowNames{w},vals(p)}; %#ok<AGROW>
            end
            profileRows(end+1,:)={models{m},pre{m},fullconds{c},windowNames{w},windows(w,1),windows(w,2), ...
                mu,sd,lo,hi,dz,median(vals),iqr(vals)}; %#ok<AGROW>
        end
        early=times>=80&times<=200; post=times>=0; participantSD=squeeze(std(X(:,:,c,early),0,1));
        mechanismRows(end+1,:)={models{m},pre{m},fullconds{c},L,mean(X(:,:,c,early),'all'), ...
            mean(participantSD,'all'),nnz(forming(:,post))/(L*nnz(post)),nnz(forming(:,early))/(L*nnz(early)), ...
            nnz(sig(:,post))/(L*nnz(post)),stat.result.cluster_results{c}.n_significant,peak,times(peakIdx), ...
            mean(all.valid_counts(:,c)),min(all.valid_counts(:,c)),median(all.valid_counts(:,c)), ...
            nnz(sig(:,times>=0&times<=200)),nnz(sig(:,times>=204&times<=400)),nnz(sig(:,times>=404))}; %#ok<AGROW>
    end
    early=times>=80&times<=200;
    for l=1:L
        for c=1:4
            vals=squeeze(mean(X(:,l,c,early),4)); [mu,sd,lo,hi,dz]=describe(vals);
            layerRows(end+1,:)={models{m},pre{m},l,fullconds{c},mu,sd,lo,hi,dz}; %#ok<AGROW>
        end
    end
    for w=1:3
        tm=times>=windows(w,1)&times<=windows(w,2); V=squeeze(mean(X(:,:,:,tm),[2 4]));
        for other=[1 3 4]
            d=V(:,2)-V(:,other); [mu,sd,lo,hi,dz]=describe(d);
            pairRows(end+1,:)={models{m},pre{m},windowNames{w},['BA-' conds{other}],mu,sd,lo,hi,dz, ...
                'Descriptive only; no new significance test'}; %#ok<AGROW>
        end
    end
end
profiles=cell2table(profileRows,'VariableNames',{'Model','Pretraining','Condition','Window','StartMs','EndMs', ...
    'MeanRho','ParticipantSD','CI95Low','CI95High','CohenDz','Median','IQR'});
participants=cell2table(participantRows,'VariableNames',{'Model','Pretraining','Participant','Condition','Window','MeanRho'});
pairs=cell2table(pairRows,'VariableNames',{'Model','Pretraining','Window','Contrast','MeanDifference','DifferenceSD', ...
    'CI95Low','CI95High','CohenDz','InferenceStatus'});
mechanisms=cell2table(mechanismRows,'VariableNames',{'Model','Pretraining','Condition','Layers','EarlyMeanRho', ...
    'MeanParticipantSD','PoststimClusterFormingProportion','EarlyClusterFormingProportion','SignificantClusterCoverage', ...
    'SignificantClusters','ConditionPeakRho','PeakTimeMs','MeanValidStimuli','MinValidStimuli','MedianValidStimuli', ...
    'SigCells0_200','SigCells204_400','SigCells404_596'});
layers=cell2table(layerRows,'VariableNames',{'Model','Pretraining','Layer','Condition','EarlyMeanRho','ParticipantSD','CI95Low','CI95High','CohenDz'});
writetable(profiles,fullfile(tabdir,'condition_profile_summary.csv')); writetable(participants,fullfile(tabdir,'participant_condition_RSA_summaries.csv'));
writetable(pairs,fullfile(tabdir,'BA_pairwise_descriptive_effects.csv')); writetable(mechanisms,fullfile(tabdir,'cluster_mechanism_summary.csv'));
writetable(layers,fullfile(tabdir,'layerwise_early_profile.csv'));

%% Stimulus composition and participant-specific CNN category geometry.
categoryNames={'beach','city','forest','highway','mountain','office'};
categoryDir=fullfile(summer,'Stimulus','scenes','scenes_all_1'); categories=zeros(720,1);
for k=1:6
    for typ=1:2
        suffix=pick(typ==1,'_good','_bad'); fs=dir(fullfile(categoryDir,[categoryNames{k} suffix],'*.jpg'));
        for j=1:numel(fs)
            tok=regexp(fs(j).name,'^(\d+)([ab])\.jpg$','tokens','once'); if isempty(tok),continue;end
            id=str2double(tok{1})+360*strcmp(tok{2},'b'); categories(id)=k;
        end
    end
end
assert(~any(categories==0),'Category manifest incomplete.');
ranges=[1 360;721 1080;361 720;1081 1440]; offsets=[0 360 360 720];
rdms=cell(142,1); for l=1:142,q=load(all.rdmPaths(l));f=fieldnames(q);rdms{l}=double(q.(f{1}));end
geometryRows={}; categoryRows={};
for p=1:34
    valid=all.accepted_bins{p}; idsByCondition=cell(1,4);
    for c=1:4
        bins=valid(valid>=ranges(c,1)&valid<=ranges(c,2)); ids=bins-offsets(c); idsByCondition{c}=ids;
        cc=histcounts(categories(ids),.5:1:6.5);
        categoryRows(end+1,:)=[num2cell([p+5,c,numel(ids),cc,max(cc)-min(cc)]),{NaN,NaN}]; %#ok<AGROW>
    end
    categoryRows{end-3,11}=numel(intersect(idsByCondition{1},idsByCondition{3}));
    categoryRows{end-2,12}=numel(intersect(idsByCondition{2},idsByCondition{4}));
    for m=1:6
        idx=all.modelIndices{m};
        for c=1:4
            ids=idsByCondition{c}; n=numel(ids); tri=tril(true(n),-1); cat=categories(ids); cd=double(cat~=cat'); cv=cd(tri);
            cr=zeros(numel(idx),1); bw=cr;
            for li=1:numel(idx)
                r=rdms{idx(li)}(ids,ids); rv=r(tri); cr(li)=corr(tiedrank(rv),tiedrank(cv));
                bw(li)=mean(rv(cv==1))-mean(rv(cv==0));
            end
            geometryRows(end+1,:)={models{m},pre{m},p+5,fullconds{c},mean(cr),mean(bw)}; %#ok<AGROW>
        end
    end
end
categoriesT=cell2table(categoryRows,'VariableNames',{'Participant','ConditionIndex','ValidStimuli','Beach','City','Forest', ...
    'Highway','Mountain','Office','CategoryCountRange','GoodGA_GDOverlap','BadBA_BDOverlap'});
geometry=cell2table(geometryRows,'VariableNames',{'Model','Pretraining','Participant','Condition','CNNCategoryRSA','CNNBetweenMinusWithin'});
writetable(categoriesT,fullfile(tabdir,'stimulus_category_counts.csv')); writetable(geometry,fullfile(tabdir,'participant_specific_CNN_geometry.csv'));

%% EEG category geometry in the early ROI under canonical and raw transforms.
erpDir=fullfile(n300,'EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026','06_ERP_real_world');
eegRows={}; earlyIdx=find(times>=80&times<=200);
for p=1:34
    q=load(fullfile(erpDir,sprintf('S%d.erp',p+5)),'-mat','ERP'); E=q.ERP; valid=all.accepted_bins{p}; data=double(E.bindata(4:29,:,valid));
    for c=1:4
        pos=find(valid>=ranges(c,1)&valid<=ranges(c,2)); ids=valid(pos)-offsets(c); cat=categories(ids); n=numel(ids);
        tri=tril(true(n),-1); cd=double(cat~=cat'); cv=cd(tri); zvals=zeros(numel(earlyIdx),1); rvals=zvals;
        for j=1:numel(earlyIdx)
            pat=double(squeeze(data(:,earlyIdx(j),:))); z=zscore(pat,0,2);
            ez=1-corr(z(:,pos),'Type','Spearman'); er=1-corr(pat(:,pos),'Type','Spearman');
            zvals(j)=corr(tiedrank(ez(tri)),tiedrank(cv)); rvals(j)=corr(tiedrank(er(tri)),tiedrank(cv));
        end
        eegRows(end+1,:)={p+5,fullconds{c},mean(zvals),mean(rvals)}; %#ok<AGROW>
    end
end
eegcat=cell2table(eegRows,'VariableNames',{'Participant','Condition','EEGCategoryRSA_Zscore','EEGCategoryRSA_Raw'});
writetable(eegcat,fullfile(tabdir,'early_EEG_category_structure.csv'));

%% Canonical z-score versus raw: same BY family and predefined ROI contrasts.
sensRows={}; rawRoiRows={}; rng(42,'twister'); flips=2*(rand(10000,34)>.5)-1;
for m=1:6
    idx=all.modelIndices{m}; Z=all.all_RSA(:,idx,:,:); R=raw.raw_RSA(:,idx,:,:);
    [~,pz]=one_t(Z); [~,pr]=one_t(R); bz=by(pz(:))<.05; br=by(pr(:))<.05;
    for c=1:4
        zt=squeeze(mean(Z(:,:,c,:),[1 2])); rt=squeeze(mean(R(:,:,c,:),[1 2]));
        for w=2:3
            tm=times>=windows(w,1)&times<=windows(w,2); zv=squeeze(mean(Z(:,:,c,tm),[2 4])); rv=squeeze(mean(R(:,:,c,tm),[2 4]));
            sensRows(end+1,:)={models{m},pre{m},fullconds{c},windowNames{w},mean(zv),mean(rv),mean(rv-zv), ...
                corr(zt(times>=0),rt(times>=0),'Type','Spearman'),nnz(bz),nnz(br)}; %#ok<AGROW>
        end
    end
    contrastNames={'Attention','Representativeness','Interaction','BA-BD'};
    W={[.5 .5 -.5 -.5],[.5 -.5 .5 -.5],[1 -1 -1 1],[0 1 0 -1]}; first=size(rawRoiRows,1)+1;
    for w=2:3
        tm=times>=windows(w,1)&times<=windows(w,2); V=squeeze(mean(R(:,:,:,tm),[2 4]));
        for k=1:4
            v=V*W{k}'; rawRoiRows(end+1,:)={models{m},pre{m},windowNames{w},contrastNames{k},mean(v),perm_p(v,flips),NaN,false}; %#ok<AGROW>
        end
    end
    ii=first:size(rawRoiRows,1); qv=by(cell2mat(rawRoiRows(ii,6)));
    for j=1:numel(ii),rawRoiRows{ii(j),7}=qv(j);rawRoiRows{ii(j),8}=qv(j)<.05;end
end
sensitivity=cell2table(sensRows,'VariableNames',{'Model','Pretraining','Condition','Window','CanonicalZMean','RawMean', ...
    'RawMinusZ','PoststimTemporalSpearman','CanonicalBYCells','RawBYCells'});
rawroi=cell2table(rawRoiRows,'VariableNames',{'Model','Pretraining','Window','Contrast','RawMeanContrast','RawPPermutation','RawQ_BY','RawSignificant_BY'});
writetable(sensitivity,fullfile(tabdir,'zscore_sensitivity_summary.csv')); writetable(rawroi,fullfile(tabdir,'raw_sensitivity_predefined_ROI_contrasts.csv'));
fprintf('BA tables complete in %.1f min.\n',toc/60);
end

function [mu,sd,lo,hi,dz]=describe(v)
v=v(:);mu=mean(v);sd=std(v);half=tinv(.975,numel(v)-1)*sd/sqrt(numel(v));lo=mu-half;hi=mu+half;dz=mu/sd;
end
function [t,p]=one_t(X)
n=size(X,1);mu=squeeze(mean(X,1));se=squeeze(std(X,0,1))/sqrt(n);t=mu./se;t(~isfinite(t))=0;p=1-tcdf(t,n-1);
end
function q=by(p)
shape=size(p);p=p(:);m=numel(p);[s,o]=sort(p);a=s.*m.*sum(1./(1:m))./(1:m)';a=flipud(cummin(flipud(a)));q=zeros(m,1);q(o)=min(a,1);q=reshape(q,shape);
end
function p=perm_p(v,f),mu=mean(v);p=(nnz(abs(f*v/numel(v))>=abs(mu))+1)/(size(f,1)+1);end
function x=pick(test,a,b),if test,x=a;else,x=b;end,end
