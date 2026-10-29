% Matched participant-wise Places365-ImageNet delta ROI sensitivity table.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath')))); nr=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026','cache');
lr=fullfile(repo,'RSA_Outputs','Archive_Legacy_PreEye0p80_20261029','cache'); out=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026','Tables');
arch={'alexnet','resnet18','resnet50'}; names={'AlexNet','ResNet18','ResNet50'}; cond={'Good-attended','Bad-attended','Good-distracted','Bad-distracted'};
times=-100:4:596; rois=[80 200;250 350]; rng(42,'twister'); flips=2*(rand(10000,34)>.5)-1; rows={};
for a=1:3
    np=load(fullfile(nr,['RSA_timecourse_data_cache_' arch{a} '_places365_rdm.mat']),'timecourse_RSA');
    ni=load(fullfile(nr,['RSA_timecourse_data_cache_' arch{a} '_imagenet_rdm.mat']),'timecourse_RSA');
    op=load(fullfile(lr,['RSA_timecourse_data_cache_' arch{a} '_places365_rdm.mat']),'timecourse_RSA');
    oi=load(fullfile(lr,['RSA_timecourse_data_cache_' arch{a} '_imagenet_rdm.mat']),'timecourse_RSA');
    D=np.timecourse_RSA-ni.timecourse_RSA; O=op.timecourse_RSA-oi.timecourse_RSA; first=size(rows,1)+1;
    for r=1:2
        tm=times>=rois(r,1)&times<=rois(r,2);
        for c=1:4
            v=squeeze(mean(D(:,:,c,tm),[2 4])); o=squeeze(mean(O(:,:,c,tm),[2 4]));
            rows(end+1,:)={names{a},cond{c},rois(r,1),rois(r,2),mean(v),perm(v,flips),NaN,false,mean(o),perm(o,flips),NaN,false,mean(v-o)}; %#ok<AGROW>
        end
    end
    idx=first:size(rows,1); qn=by(cell2mat(rows(idx,6))); qo=by(cell2mat(rows(idx,10)));
    for j=1:numel(idx),rows{idx(j),7}=qn(j);rows{idx(j),8}=qn(j)<.05;rows{idx(j),11}=qo(j);rows{idx(j),12}=qo(j)<.05;end
end
T=cell2table(rows,'VariableNames',{'Model','Condition','ROIStartMs','ROIEndMs','CanonicalMean','CanonicalP','CanonicalQ_BY','CanonicalSignificant_BY','LegacyMean','LegacyP','LegacyQ_BY','LegacySignificant_BY','MeanChange'});
writetable(T,fullfile(out,'canonical_vs_legacy_delta_ROI.csv')); disp(T(T.CanonicalSignificant_BY|T.LegacySignificant_BY,:));
function p=perm(v,f),mu=mean(v);p=(nnz(abs(f*v/numel(v))>=abs(mu))+1)/(size(f,1)+1);end
function q=by(p),p=p(:);m=numel(p);[s,o]=sort(p);a=s.*m.*sum(1./(1:m))./(1:m)';a=flipud(cummin(flipud(a)));q=zeros(m,1);q(o)=min(a,1);end
