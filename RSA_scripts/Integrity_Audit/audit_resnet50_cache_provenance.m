% Locate any layer-specific disagreement between current RDMs and legacy cache.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo))); summer=fileparts(n300);
e=load(fullfile(n300,'ERP_real_world(8)','S6.erp'),'-mat','ERP'); ERP=e.ERP;
valid=find(squeeze(any(any(ERP.bindata~=0,1),2)))';
[~,ti]=min(abs(double(ERP.times)-100));
pat=double(squeeze(ERP.bindata(4:29,ti,valid)));
pat=zscore(pat,0,2);
keep=find(valid>=1 & valid<=360); ids=valid(keep);
eeg=1-corr(pat(:,keep),'Type','Spearman');
tri=tril(true(numel(ids)),-1); ev=eeg(tri);
cache=matfile(fullfile(repo,'RSA_Outputs','cache', ...
    'RSA_timecourse_data_cache_ResNet50_Places365_rdm.mat'));
times=double(cache.time_points); [~,ci]=min(abs(times-100));
rdm_dir=fullfile(summer,'Stimulus','scenes','placenet365-fine-tuned-RSA', ...
    'RDM_files','ResNet50-Places365');
files=dir(fullfile(rdm_dir,'*.mat'));
names=erase({files.name},'.mat'); names=names(~strcmp(names,'fc'));
assert(numel(names)==49 && strcmp(names{1},'conv1') && strcmp(names{49},'layer4_2_conv3'));
errors=zeros(49,1);
errors_neg_rsm=zeros(49,1);
for layer=1:49
    s=load(fullfile(rdm_dir,[names{layer} '.mat'])); f=fieldnames(s);
    rdm=double(s.(f{1})); sub=rdm(ids,ids); cv=sub(tri);
    rho=corr(tiedrank(ev),tiedrank(cv));
    cached=cache.timecourse_RSA(1,layer,1,ci);
    errors(layer)=rho-cached;
    rsm_path=fullfile(summer,'Stimulus','scenes','placenet365-fine-tuned-RSA', ...
        'RSM_files','ResNet50-Places365',[names{layer} '.mat']);
    rs=load(rsm_path); rf=fieldnames(rs); rsm=double(rs.(rf{1}));
    rsm_sub=rsm(ids,ids); rsm_vec=rsm_sub(tri);
    rho_neg_rsm=-corr(tiedrank(ev),tiedrank(rsm_vec));
    errors_neg_rsm(layer)=rho_neg_rsm-cached;
    if abs(errors(layer))>1e-10
        fprintf('Layer %d %s independent %.9f cached %.9f delta %.9g\n', ...
            layer,names{layer},rho,cached,errors(layer));
    end
end
fprintf('ResNet50-Places365 S6 GA 100 ms: %d/49 mismatched layers (>1e-10), max absolute difference %.9g\n', ...
    nnz(abs(errors)>1e-10),max(abs(errors)));
fprintf('Using -Spearman(EEG RDM, CNN RSM): %d/49 mismatched layers (>1e-10), max absolute difference %.9g\n', ...
    nnz(abs(errors_neg_rsm)>1e-10),max(abs(errors_neg_rsm)));
