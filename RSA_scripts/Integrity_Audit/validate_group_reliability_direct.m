% Independent matrix-based check of the optimized split-half computation at
% 100 ms. Each 360x360 participant RDM has NaNs at unobserved stimuli;
% average each half with explicit observed-pair counts, then Spearman.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
n300=fileparts(fileparts(fileparts(repo)));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
S=load(fullfile(out,'group_eeg_rdm_participant_half_reliability.mat'), ...
    'reliability','split_A','time_points','overlap_at_least_two');
assert(S.time_points(51)==100);
split=S.split_A(:,1);
ranges=[1 360;721 1080;361 720;1081 1440];
offsets=[0 720 360 1080];
results=zeros(4,3);
for c=1:4
    sum_A=zeros(360);count_A=zeros(360);
    sum_B=zeros(360);count_B=zeros(360);
    for p=1:34
        E=load(fullfile(n300,'ERP_real_world(8)',sprintf('S%d.erp',p+5)), ...
            '-mat','ERP');ERP=E.ERP;
        valid=find(squeeze(any(any(ERP.bindata~=0,1),2)))';
        patterns=double(squeeze(ERP.bindata(4:29,51,valid)));
        patterns=zscore(patterns,0,2);
        bins=valid(valid>=ranges(c,1) & valid<=ranges(c,2));
        ids=bins-offsets(c);
        which=find(ismember(valid,bins));
        d=1-corr(patterns(:,which),'Type','Spearman');
        if split(p)
            sum_A(ids,ids)=sum_A(ids,ids)+d;
            count_A(ids,ids)=count_A(ids,ids)+1;
        else
            sum_B(ids,ids)=sum_B(ids,ids)+d;
            count_B(ids,ids)=count_B(ids,ids)+1;
        end
    end
    tri=tril(true(360),-1);
    matched=tri & count_A>=2 & count_B>=2;
    a=sum_A(matched)./count_A(matched);
    b=sum_B(matched)./count_B(matched);
    direct=corr(a,b,'Type','Spearman');
    saved=S.reliability(1,c,51);
    fprintf('Preflight c%d direct %.12f, saved %.12f, difference %.9g, pairs %d/%d\n', ...
        c,direct,saved,direct-saved,nnz(matched),S.overlap_at_least_two(1,c));
    % The two accumulation orders differ at floating-point precision.
    % Spearman re-ranking of tens of thousands of nearly tied group distances
    % can amplify those differences to ~1e-6 in the final correlation.
    assert(abs(direct-saved)<2e-6);
    results(c,:)=[direct,saved,nnz(matched)];
    fprintf('Condition %d at 100 ms: direct %.12f, saved %.12f, %d matched pairs\n', ...
        c,direct,saved,nnz(matched));
end
save(fullfile(out,'group_reliability_direct_validation.mat'), ...
    'results','-v7.3');
