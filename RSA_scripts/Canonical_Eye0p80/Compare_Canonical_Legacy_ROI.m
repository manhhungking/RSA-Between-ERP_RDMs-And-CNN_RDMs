% Matched-definition legacy versus Eye=.80 model-level ROI comparison.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
newroot=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026','cache');
oldroot=fullfile(repo,'RSA_Outputs','Archive_Legacy_PreEye0p80_20261029','cache');
out=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026','Tables');
models={'AlexNet','AlexNet','ResNet18','ResNet18','ResNet50','ResNet50'};
pre={'Places365','ImageNet','Places365','ImageNet','Places365','ImageNet'};
slugs={'alexnet_places365','alexnet_imagenet','resnet18_places365','resnet18_imagenet','resnet50_places365','resnet50_imagenet'};
times=-100:4:596; rois=[80 200;250 350];
names={'Attention','Representativeness','Interaction','BA-BD'};
weights={[.5 .5 -.5 -.5],[.5 -.5 .5 -.5],[1 -1 -1 1],[0 1 0 -1]};
rng(42,'twister'); flips=2*(rand(10000,34)>.5)-1; rows={};
for m=1:6
    a=load(fullfile(newroot,['RSA_timecourse_data_cache_' slugs{m} '_rdm.mat']),'timecourse_RSA');
    b=load(fullfile(oldroot,['RSA_timecourse_data_cache_' slugs{m} '_rdm.mat']),'timecourse_RSA');
    start=size(rows,1)+1;
    for r=1:2
        tm=times>=rois(r,1)&times<=rois(r,2);
        A=squeeze(mean(a.timecourse_RSA(:,:,:,tm),[2 4])); B=squeeze(mean(b.timecourse_RSA(:,:,:,tm),[2 4]));
        for k=1:4
            va=A*weights{k}'; vb=B*weights{k}';
            pa=perm_p(va,flips); pb=perm_p(vb,flips);
            rows(end+1,:)={models{m},pre{m},rois(r,1),rois(r,2),names{k}, ...
                mean(va),pa,NaN,false,mean(vb),pb,NaN,false,mean(va-vb)}; %#ok<AGROW>
        end
    end
    idx=start:size(rows,1); qa=by(cell2mat(rows(idx,7))); qb=by(cell2mat(rows(idx,11)));
    for j=1:numel(idx)
        rows{idx(j),8}=qa(j); rows{idx(j),9}=qa(j)<.05;
        rows{idx(j),12}=qb(j); rows{idx(j),13}=qb(j)<.05;
    end
end
T=cell2table(rows,'VariableNames',{'Model','Pretraining','ROIStartMs','ROIEndMs','Contrast', ...
    'CanonicalMean','CanonicalP','CanonicalQ_BY','CanonicalSignificant_BY', ...
    'LegacyMean','LegacyP','LegacyQ_BY','LegacySignificant_BY','MeanChange'});
writetable(T,fullfile(out,'canonical_vs_legacy_condition_ROI.csv')); disp(T(T.CanonicalSignificant_BY|T.LegacySignificant_BY,:));
function p=perm_p(v,flips), mu=mean(v); null=flips*v/numel(v); p=(nnz(abs(null)>=abs(mu))+1)/(size(flips,1)+1); end
function q=by(p), p=p(:);m=numel(p);[s,o]=sort(p);a=s.*m.*sum(1./(1:m))./(1:m)';a=flipud(cummin(flipud(a)));q=zeros(m,1);q(o)=min(a,1);end
