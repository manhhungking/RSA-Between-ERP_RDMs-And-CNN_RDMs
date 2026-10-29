% Rebuild the complete AlexNet-ImageNet RSA cache using independently
% extracted Conv2d RDMs for features_3/6/8/10. Features_0 uses the stored
% RDM, whose all-layer pair probes match exactly. This is an unresolved
% provenance alternative, saved apart from canonical results.
clear; clc; tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo)));
work=fullfile(fileparts(n300),'Stimulus','scenes','placenet365-fine-tuned-RSA');
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
participants=6:39; conditions={'good_attended','bad_attended', ...
    'good_distracted','bad_distracted'};
time_points=-100:4:596;
ranges=[1 360;721 1080;361 720;1081 1440];
offsets=[0 360 360 720];
layer_names={'features_0','features_3','features_6','features_8','features_10'};
rdms=cell(1,5);
for l=1:5
    if l==1
        path=fullfile(work,'RDM_files','AlexNet-ImageNet', ...
            [layer_names{l} '.mat']);
        S=load(path);rdms{l}=double(S.(layer_names{l}));
    else
        path=fullfile(out,['alexnet_imagenet_' layer_names{l} '_rebuilt.mat']);
        S=load(path);rdms{l}=double(S.([layer_names{l} '_rebuilt']));
    end
    assert(isequal(size(rdms{l}),[720 720]) && ...
        max(abs(rdms{l}-rdms{l}'),[],'all')<1e-12);
end
z=nan(34,5,4,175);raw=nan(34,5,4,175);
valid_counts=zeros(34,4);
for p=1:34
    S=load(fullfile(n300,'ERP_real_world(8)', ...
        sprintf('S%d.erp',participants(p))),'-mat','ERP');ERP=S.ERP;
    assert(isequal(size(ERP.bindata),[30 175 1440]));
    assert(max(abs(double(ERP.times(:)')-time_points))<1e-6);
    valid=find(squeeze(any(any(ERP.bindata~=0,1),2)))';
    for c=1:4
        which=find(valid>=ranges(c,1) & valid<=ranges(c,2));
        ids=valid(which)-offsets(c);n=numel(ids);
        assert(n>100 && all(ids>=1 & ids<=720));
        valid_counts(p,c)=n;
        tri=tril(true(n),-1); N=nnz(tri);
        C=zeros(N,5);
        for l=1:5
            sub=rdms{l}(ids,ids); C(:,l)=standardize_ranks(sub(tri));
        end
        E_z=zeros(N,175);E_raw=zeros(N,175);
        for ti=1:175
            a=double(squeeze(ERP.bindata(4:29,ti,valid)));
            b=zscore(a,0,2);
            d=1-corr(b(:,which),'Type','Spearman');
            E_z(:,ti)=standardize_ranks(d(tri));
            d=1-corr(a(:,which),'Type','Spearman');
            E_raw(:,ti)=standardize_ranks(d(tri));
        end
        z(p,:,c,:)=reshape((C'*E_z)/(N-1),[1 5 1 175]);
        raw(p,:,c,:)=reshape((C'*E_raw)/(N-1),[1 5 1 175]);
    end
    fprintf('Alternate CNN cache S%d (%d/34), %.1f min\n', ...
        participants(p),p,toc/60);
end
reference=load(fullfile(out,'cache_rebuilt_zscore_alexnet_imagenet.mat'), ...
    'timecourse_RSA');
reference_raw=load(fullfile(out,'cache_rebuilt_raw_alexnet_imagenet.mat'), ...
    'timecourse_RSA');
max_change=max(abs(z-reference.timecourse_RSA),[],'all');
mean_change=mean(abs(z-reference.timecourse_RSA),'all');
fprintf('AlexNet-ImageNet alternate all-conv RDM RSA: max change %.9g, mean %.9g\n', ...
    max_change,mean_change);
representation_type='CNN RDM = 1 - Spearman RSM';
normalization='zscore across all nonempty ERP bins per electrode/time';
timecourse_RSA=z;
save(fullfile(out,'cache_alternate_cnn_zscore_alexnet_imagenet.mat'), ...
    'timecourse_RSA','time_points','participants','conditions', ...
    'layer_names','representation_type','normalization','valid_counts','-v7.3');
normalization='none';timecourse_RSA=raw;
save(fullfile(out,'cache_alternate_cnn_raw_alexnet_imagenet.mat'), ...
    'timecourse_RSA','time_points','participants','conditions', ...
    'layer_names','representation_type','normalization','valid_counts','-v7.3');
save(fullfile(out,'alexnet_imagenet_alternate_all_conv_cache_comparison.mat'), ...
    'z','raw','max_change','mean_change','reference','reference_raw', ...
    'time_points','participants','conditions','layer_names','-v7.3');

function x=standardize_ranks(values)
    ranks=tiedrank(double(values(:)));
    x=(ranks-mean(ranks))/std(ranks,0);
end
