% Independent numerical controls for the canonical Eye=.80 RSA analysis.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
root=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026');
cache=fullfile(root,'cache'); stats=fullfile(root,'Statistics');
slugs={'alexnet_places365','alexnet_imagenet','resnet18_places365', ...
    'resnet18_imagenet','resnet50_places365','resnet50_imagenet'};
expected_layers=[5 5 17 17 49 49]; participants=6:39; times=-100:4:596;
combined=load(fullfile(cache,'canonical_eye0p80_all142_rsa.mat'));
assert(isequal(combined.participants,participants));
assert(isequal(combined.time_points,times)); assert(size(combined.all_RSA,2)==142);
rows={}; max_segment_error=0; max_t_error=0; by_match=true;
for m=1:6
    c=load(fullfile(cache,['RSA_timecourse_data_cache_' slugs{m} '_rdm.mat']));
    assert(isequal(size(c.timecourse_RSA),[34 expected_layers(m) 4 175]));
    assert(isequal(c.participants,participants) && isequal(c.time_points,times));
    assert(all(isfinite(c.timecourse_RSA),'all'));
    segment=combined.all_RSA(:,combined.modelIndices{m},:,:);
    segment_error=max(abs(segment-c.timecourse_RSA),[],'all');
    max_segment_error=max(max_segment_error,segment_error);

    inf=load(fullfile(stats,[slugs{m} '_canonical_inference.mat']),'result');
    X=c.timecourse_RSA; rng(8000+m,'twister'); ix=randperm(numel(inf.result.tmap),min(250,numel(inf.result.tmap)));
    [l,cond,t]=ind2sub(size(inf.result.tmap),ix);
    for j=1:numel(ix)
        [~,p,~,st]=ttest(X(:,l(j),cond(j),t(j)),0,'Tail','right');
        max_t_error=max(max_t_error,abs(st.tstat-inf.result.tmap(ix(j))));
        assert(abs(p-inf.result.pmap(ix(j)))<1e-12);
    end
    pvec=inf.result.pmap(:); M=numel(pvec); cm=sum(1./(1:M)); [sp,~]=sort(pvec);
    k=find(sp<=(1:M)'*.05/(M*cm),1,'last');
    if isempty(k), threshold=-inf; else, threshold=sp(k); end
    alt=pvec<=threshold; by_match=by_match && isequal(alt,inf.result.significant_BY(:));
    rows(end+1,:)={slugs{m},expected_layers(m),segment_error,nnz(alt)}; %#ok<AGROW>
end
assert(max_segment_error==0,'Combined and per-model cache mismatch.');
assert(max_t_error<1e-10,'Independent ttest mismatch.');
assert(by_match,'Independent BY decision mismatch.');

% Direct versus optimized sign-flip t-statistic control on the largest cache.
c=load(fullfile(cache,'RSA_timecourse_data_cache_resnet50_places365_rdm.mat'));
X=squeeze(c.timecourse_RSA(:,:,1,:)); flat=reshape(X,34,[]); sumsq=sum(flat.^2,1);
rng(20260907,'twister'); flips=2*(rand(20,34)>.5)-1; max_perm_t_error=0;
for k=1:20
    direct=squeeze(mean(X.*reshape(flips(k,:)',[34 1 1]),1))./(squeeze(std(X.*reshape(flips(k,:)',[34 1 1]),0,1))/sqrt(34));
    ss=flips(k,:)*flat; mu=ss/34; v=(sumsq-ss.^2/34)/33; fast=reshape(mu./sqrt(v/34),49,175);
    direct(~isfinite(direct))=0; fast(~isfinite(fast))=0;
    max_perm_t_error=max(max_perm_t_error,max(abs(direct-fast),[],'all'));
end
assert(max_perm_t_error<1e-9,'Optimized permutation t-map mismatch.');

validation=cell2table(rows,'VariableNames',{'Cache','Layers','CombinedCacheMaxError','BYSignificantCells'});
writetable(validation,fullfile(root,'Tables','canonical_validation.csv'));
fid=fopen(fullfile(root,'CANONICAL_VALIDATION.md'),'w');
fprintf(fid,'# Canonical Eye=.80 validation\n\n');
fprintf(fid,'Status: **PASS**\n\n');
fprintf(fid,'- Six caches: N=34 (S6-S39, including S19), four conditions, 175 samples (-100:4:596 ms).\n');
fprintf(fid,'- Layer inventories: 5/5/17/17/49/49; combined tensor has 142 layers.\n');
fprintf(fid,'- Combined-vs-individual cache maximum error: %.3g.\n',max_segment_error);
fprintf(fid,'- Independent MATLAB `ttest` maximum t error (1,500 sampled tests): %.3g.\n',max_t_error);
fprintf(fid,'- Independent BY step-up decisions: exact match.\n');
fprintf(fid,'- Direct-vs-optimized permutation t-map maximum error: %.3g.\n',max_perm_t_error);
fprintf(fid,'- All cache values finite; participant, condition, layer and time metadata assertions passed.\n');
fclose(fid);
disp(validation); fprintf('Canonical validation PASS.\n');
