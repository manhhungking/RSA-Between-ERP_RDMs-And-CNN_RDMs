% Recompute the one identified legacy-cache discrepancy in a separate audit
% artifact. Canonical cache/statistics are never modified.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo))); summer=fileparts(n300);
cache_file=fullfile(repo,'RSA_Outputs','cache', ...
    'RSA_timecourse_data_cache_ResNet50_Places365_rdm.mat');
s=load(cache_file,'timecourse_RSA','time_points');
times=double(s.time_points); original=squeeze(s.timecourse_RSA(:,49,:,:));
selected=find((times>=80 & times<=200) | (times>=250 & times<=350));
corrected=nan(34,4,175);
rs=load(fullfile(summer,'Stimulus','scenes','placenet365-fine-tuned-RSA', ...
    'RDM_files','ResNet50-Places365','layer4_2_conv3.mat'));
cnn=double(rs.layer4_2_conv3);
ranges=[1 360;721 1080;361 720;1081 1440]; offsets=[0 360 360 720];
for participant=6:39
    p=participant-5;
    e=load(fullfile(n300,'ERP_real_world(8)',sprintf('S%d.erp',participant)), ...
        '-mat','ERP'); ERP=e.ERP;
    assert(max(abs(double(ERP.times(:)')-times))<0.001);
    valid=find(squeeze(any(any(ERP.bindata~=0,1),2)))';
    keep=cell(1,4); cv=cell(1,4); tri=cell(1,4);
    for c=1:4
        keep{c}=find(valid>=ranges(c,1) & valid<=ranges(c,2));
        ids=valid(keep{c})-offsets(c);
        sub=cnn(ids,ids); tri{c}=tril(true(numel(ids)),-1);
        cv{c}=sub(tri{c});
    end
    for ti=selected
        pat=double(squeeze(ERP.bindata(4:29,ti,valid)));
        pat=zscore(pat,0,2);
        for c=1:4
            eeg=1-corr(pat(:,keep{c}),'Type','Spearman');
            ev=eeg(tri{c}); good=isfinite(ev)&isfinite(cv{c});
            assert(nnz(good)==numel(ev));
            corrected(p,c,ti)=corr(tiedrank(ev(good)),tiedrank(cv{c}(good)));
        end
    end
    fprintf('Recomputed S%d (%d/%d)\n',participant,p,34);
end
output_dir=fullfile(repo,'RSA_Outputs','Integrity_Audit');
if ~isfolder(output_dir), mkdir(output_dir); end
save(fullfile(output_dir,'resnet50_places365_layer49_roi_recomputed.mat'), ...
    'original','corrected','times','selected','-v7.3');
rois={find(times>=80 & times<=200),find(times>=250 & times<=350)};
for r=1:2
    ti=rois{r};
    delta=corrected(:,:,ti)-original(:,:,ti);
    fprintf('ROI %d (%g..%g ms, %d samples): max abs delta %.9g\n', ...
        r,times(ti(1)),times(ti(end)),numel(ti),max(abs(delta),[],'all'));
    for c=1:4
        a=original(:,c,ti); b=corrected(:,c,ti);
        fprintf('  condition %d old mean %.9f corrected mean %.9f mean delta %.9g\n', ...
            c,mean(a,'all'),mean(b,'all'),mean(b-a,'all'));
    end
end
