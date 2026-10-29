% Participant-half reliability of group-average EEG RDMs at every 4-ms time.
% Distinct participant halves; compare only image pairs observed >=2 times
% in EACH half. This estimates GROUP RDM reliability, not an individual
% participant noise ceiling. Canonical data are never modified.
clear; clc; tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo)));
output_dir=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
if ~isfolder(output_dir), mkdir(output_dir); end
participants=6:39; conditions={'GA','BA','GD','BD'};
time_points=-100:4:596;
ranges=[1 360;721 1080;361 720;1081 1440];
image_offsets=[0 720 360 1080];
lookup=zeros(360,360);
lower_mask=tril(true(360),-1);
n_pairs=nnz(lower_mask); lookup(lower_mask)=1:n_pairs;
eeg_data=cell(34,1); local_columns=cell(34,4); local_pairs=cell(34,4);
coverage=cell(4,1);
for c=1:4, coverage{c}=false(n_pairs,34); end
for p=1:34
    s=load(fullfile(n300,'ERP_real_world(8)',sprintf('S%d.erp',participants(p))), ...
        '-mat','ERP'); ERP=s.ERP;
    assert(isequal(size(ERP.bindata),[30 175 1440]));
    assert(max(abs(double(ERP.times(:)')-time_points))<1e-6);
    valid=find(squeeze(any(any(ERP.bindata~=0,1),2)))';
    eeg_data{p}=ERP.bindata(4:29,:,valid);
    for c=1:4
        which=find(valid>=ranges(c,1) & valid<=ranges(c,2));
        image_ids=valid(which)-image_offsets(c);
        assert(all(image_ids>=1 & image_ids<=360) && numel(unique(image_ids))==numel(image_ids));
        local_columns{p,c}=which;
        positions=lookup(image_ids,image_ids);
        local_tri=tril(true(numel(image_ids)),-1);
        pair_idx=positions(local_tri);
        assert(all(pair_idx>0));
        local_pairs{p,c}=pair_idx;
        coverage{c}(pair_idx,p)=true;
    end
end
clear ERP s;
rng(20261026,'twister');
n_splits=20;
split_A=false(34,n_splits);
for k=1:n_splits
    permutation=randperm(34);
    split_A(permutation(1:17),k)=true;
end
assert(all(sum(split_A,1)==17));
reliability=nan(n_splits,4,175);
overlap_at_least_one=zeros(n_splits,4);
overlap_at_least_two=zeros(n_splits,4);
for c=1:4
    mask=coverage{c};
    count_A=double(mask)*double(split_A);
    count_total=sum(double(mask),2);
    count_B=count_total-count_A;
    valid_pair=count_A>=2 & count_B>=2;
    overlap_at_least_one(:,c)=sum(count_A>=1 & count_B>=1,1)';
    overlap_at_least_two(:,c)=sum(valid_pair,1)';
    assert(min(overlap_at_least_two(:,c))>10000);
    for ti=1:175
        Y=zeros(n_pairs,34);
        for p=1:34
            all_patterns=double(squeeze(eeg_data{p}(:,ti,:)));
            normalized=zscore(all_patterns,0,2);
            which=local_columns{p,c};
            d=1-corr(normalized(:,which),'Type','Spearman');
            local_tri=tril(true(numel(which)),-1);
            values=d(local_tri);
            assert(all(isfinite(values)));
            Y(local_pairs{p,c},p)=values;
        end
        sums_A=Y*double(split_A);
        sums_total=sum(Y,2);
        for k=1:n_splits
            good=valid_pair(:,k);
            half_A=sums_A(good,k)./count_A(good,k);
            half_B=(sums_total(good)-sums_A(good,k))./count_B(good,k);
            reliability(k,c,ti)=corr(half_A,half_B,'Type','Spearman');
        end
        if ti==51
            fprintf('%s at 100 ms: median split-half rho %.6f, matched pairs >=2/half %d..%d\n', ...
                conditions{c},median(reliability(:,c,ti)), ...
                min(overlap_at_least_two(:,c)),max(overlap_at_least_two(:,c)));
        end
    end
    fprintf('Reliability complete %s (%d/4), elapsed %.1f min\n',conditions{c},c,toc/60);
end
median_rho=squeeze(median(reliability,1));
q05=squeeze(prctile(reliability,5,1));
q95=squeeze(prctile(reliability,95,1));
save(fullfile(output_dir,'group_eeg_rdm_participant_half_reliability.mat'), ...
    'reliability','median_rho','q05','q95', ...
    'overlap_at_least_one','overlap_at_least_two','split_A', ...
    'participants','conditions','time_points','-v7.3');
for c=1:4
    early=time_points>=80 & time_points<=200;
    late=time_points>=250 & time_points<=350;
    fprintf('%s: median reliability 80-200 %.6f, 250-350 %.6f; min matched pairs %d\n', ...
        conditions{c},median(median_rho(c,early)),median(median_rho(c,late)), ...
        min(overlap_at_least_two(:,c)));
end
fprintf('Group EEG RDM reliability complete in %.2f minutes.\n',toc/60);
