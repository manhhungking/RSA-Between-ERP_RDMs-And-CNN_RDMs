% Compare raw and z-scored EEG RDM geometry for every participant, condition,
% and time point. The matched stimulus-pair mask is identical in both arms.
% The output is an audit artifact and does not replace canonical analyses.
clear; clc; tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo)));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
participants=6:39; time_points=-100:4:596;
condition_names={'good_attended','bad_attended', ...
    'good_distracted','bad_distracted'};
ranges=[1 360;721 1080;361 720;1081 1440];
rdm_spearman_r=nan(34,4,175);
mean_abs_dissimilarity_delta=nan(34,4,175);
for p=1:34
    s=load(fullfile(n300,'ERP_real_world(8)', ...
        sprintf('S%d.erp',participants(p))),'-mat','ERP');
    ERP=s.ERP;
    assert(isequal(size(ERP.bindata),[30 175 1440]));
    valid=find(squeeze(any(any(ERP.bindata~=0,1),2)))';
    local_cols=cell(1,4); triangle=cell(1,4);
    for c=1:4
        local_cols{c}=find(valid>=ranges(c,1) & valid<=ranges(c,2));
        triangle{c}=tril(true(numel(local_cols{c})),-1);
    end
    for ti=1:175
        raw=double(squeeze(ERP.bindata(4:29,ti,valid)));
        standardized=zscore(raw,0,2);
        for c=1:4
            which=local_cols{c}; tri=triangle{c};
            d_raw=1-corr(raw(:,which),'Type','Spearman');
            d_z=1-corr(standardized(:,which),'Type','Spearman');
            a=d_raw(tri); b=d_z(tri);
            assert(all(isfinite(a)) && all(isfinite(b)));
            rdm_spearman_r(p,c,ti)=corr(a,b,'Type','Spearman');
            mean_abs_dissimilarity_delta(p,c,ti)=mean(abs(a-b));
        end
    end
    fprintf('RDM structure S%d (%d/34), elapsed %.1f min\n', ...
        participants(p),p,toc/60);
end
assert(all(isfinite(rdm_spearman_r),'all'));
save(fullfile(out,'eeg_rdm_normalization_structure.mat'), ...
    'rdm_spearman_r','mean_abs_dissimilarity_delta', ...
    'participants','condition_names','time_points','-v7.3');
for c=1:4
    x=squeeze(rdm_spearman_r(:,c,:));
    fprintf('%s: median RDM rank correlation raw-vs-z %.6f, range %.6f..%.6f\n', ...
        condition_names{c},median(x,'all'),min(x,[],'all'),max(x,[],'all'));
end
