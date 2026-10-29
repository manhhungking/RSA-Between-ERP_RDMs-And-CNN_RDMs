% Independent RSA spot grid spanning all six models, all four conditions,
% first/last convolutional layer, early/late time, and S6/S19/S39.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo)));
summer=fileparts(n300);
rdm_root=fullfile(summer,'Stimulus','scenes','placenet365-fine-tuned-RSA','RDM_files');
models={'AlexNet-Places365','AlexNet-ImageNet', ...
    'ResNet18-Places365','ResNet18-ImageNet', ...
    'ResNet50-Places365','ResNet50-ImageNet'};
first_last={{'features_0','features_10'}, {'features_0','features_10'}, ...
    {'conv1','layer4_1_conv2'}, {'conv1','layer4_1_conv2'}, ...
    {'conv1','layer4_2_conv3'}, {'conv1','layer4_2_conv3'}};
participants=[6 19 39]; test_times=[0 100 300 596];
max_error=zeros(1,6); cases=zeros(1,6); nonfinite=zeros(1,6);
for m=1:6
    cnn=cell(1,2);
    for l=1:2
        source=fullfile(rdm_root,models{m},[first_last{m}{l} '.mat']);
        assert(isfile(source),'Missing %s',source);
        s=load(source); v=fieldnames(s); cnn{l}=double(s.(v{1}));
        assert(isequal(size(cnn{l}),[720 720]));
    end
    cache_name=strrep(models{m},'-','_');
    cache_file=fullfile(repo,'RSA_Outputs','cache', ...
        ['RSA_timecourse_data_cache_' cache_name '_rdm.mat']);
    ca=matfile(cache_file); t_axis=double(ca.time_points);
    n_layer=size(ca,'timecourse_RSA'); n_layer=n_layer(2);
    for participant=participants
        e=load(fullfile(n300,'ERP_real_world(8)',sprintf('S%d.erp',participant)),'-mat','ERP');
        ERP=e.ERP;
        valid=find(squeeze(any(any(ERP.bindata~=0,1),2)))';
        for t=test_times
            [t_err,ei]=min(abs(double(ERP.times)-t)); assert(t_err<0.001);
            [t_err,ci]=min(abs(t_axis-t)); assert(t_err<0.001);
            pat=double(squeeze(ERP.bindata(4:29,ei,valid)));
            pat=zscore(pat,0,2);
            ranges=[1 360;721 1080;361 720;1081 1440];
            offsets=[0 360 360 720];
            for condition=1:4
                keep=find(valid>=ranges(condition,1) & valid<=ranges(condition,2));
                ids=valid(keep)-offsets(condition);
                eeg=1-corr(pat(:,keep),'Type','Spearman');
                tri=tril(true(numel(ids)),-1); x=eeg(tri);
                for l=1:2
                    y_mat=cnn{l}(ids,ids); y=y_mat(tri);
                    good=isfinite(x)&isfinite(y);
                    if nnz(good)~=numel(x), nonfinite(m)=nonfinite(m)+1; end
                    independent=corr(tiedrank(x(good)),tiedrank(y(good)));
                    layer_idx=1; if l==2, layer_idx=n_layer; end
                    cached=ca.timecourse_RSA(participant-5,layer_idx,condition,ci);
                    if abs(independent-cached)>1e-10
                        fprintf('MISMATCH %s S%d %dms condition=%d layer=%d independent=%.9f cached=%.9f delta=%.9g\n', ...
                            models{m},participant,t,condition,layer_idx,independent,cached,independent-cached);
                    end
                    max_error(m)=max(max_error(m),abs(independent-cached));
                    cases(m)=cases(m)+1;
                end
            end
        end
    end
    fprintf('%s: %d spot comparisons; maximum abs cache error %.9g; nonfinite vectors %d\n', ...
        models{m},cases(m),max_error(m),nonfinite(m));
end
