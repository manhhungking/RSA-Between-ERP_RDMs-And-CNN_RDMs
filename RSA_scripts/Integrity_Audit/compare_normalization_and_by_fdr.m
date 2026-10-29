% Original vs rebuilt vs no-zscore RSA; one-sided t tests and project BY FDR.
% BY family = all layer x condition x time tests within each model, matching
% the six primary FDR scripts. Outputs go only to Integrity_Audit/Full_Rebuild.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
models={'AlexNet-Places365','AlexNet-ImageNet', ...
    'ResNet18-Places365','ResNet18-ImageNet', ...
    'ResNet50-Places365','ResNet50-ImageNet'};
rows=cell(6,12);
for m=1:6
    slug=lower(strrep(models{m},'-','_'));
    old=load(fullfile(repo,'RSA_Outputs','cache', ...
        ['RSA_timecourse_data_cache_' slug '_rdm.mat']),'timecourse_RSA','time_points');
    z=load(fullfile(out,['cache_rebuilt_zscore_' slug '.mat']),'timecourse_RSA','time_points');
    raw=load(fullfile(out,['cache_rebuilt_raw_' slug '.mat']),'timecourse_RSA','time_points');
    assert(isequal(old.time_points,z.time_points,raw.time_points));
    assert(isequal(size(old.timecourse_RSA),size(z.timecourse_RSA),size(raw.timecourse_RSA)));
    Xold=double(old.timecourse_RSA); Xz=double(z.timecourse_RSA);
    Xraw=double(raw.timecourse_RSA); assert(size(Xz,1)==34);
    [t_old,p_old,q_old]=stats_by(Xold);
    [t_z,p_z,q_z]=stats_by(Xz);
    [t_raw,p_raw,q_raw]=stats_by(Xraw);
    sig_old=q_old<0.05; sig_z=q_z<0.05; sig_raw=q_raw<0.05;
    time_points=double(z.time_points(:)');
    post=time_points>=0;
    mu_old=squeeze(mean(Xold,1)); mu_z=squeeze(mean(Xz,1));
    mu_raw=squeeze(mean(Xraw,1));
    old_post=mu_old(:,:,post); z_post=mu_z(:,:,post); raw_post=mu_raw(:,:,post);
    profile_z=squeeze(mean(mu_z,[1 2])); profile_raw=squeeze(mean(mu_raw,[1 2]));
    time_profile_r=corr(profile_z(:),profile_raw(:),'Type','Spearman');
    rows(m,:)={models{m},max(abs(Xz-Xold),[],'all'), ...
        mean(abs(Xz-Xold),'all'),mean(Xz,'all'),mean(Xraw,'all'), ...
        mean(abs(Xraw-Xz),'all'),nnz(sig_old),nnz(sig_z),nnz(sig_raw), ...
        nnz(xor(sig_old,sig_z)),nnz(xor(sig_z,sig_raw)),time_profile_r};
    condition_mean_old=squeeze(mean(Xold,[1 2 4]));
    condition_mean_z=squeeze(mean(Xz,[1 2 4]));
    condition_mean_raw=squeeze(mean(Xraw,[1 2 4]));
    roi_times={[80 200],[250 350]};
    roi_condition_means=zeros(2,4,3);
    for r=1:2
        this_roi=roi_times{r};
        mask=time_points>=this_roi(1) & time_points<=this_roi(2);
        for c=1:4
            v=Xold(:,:,c,mask); roi_condition_means(r,c,1)=mean(v,'all');
            v=Xz(:,:,c,mask); roi_condition_means(r,c,2)=mean(v,'all');
            v=Xraw(:,:,c,mask); roi_condition_means(r,c,3)=mean(v,'all');
        end
    end
    peak=[max(old_post,[],'all'),max(z_post,[],'all'),max(raw_post,[],'all')];
    save(fullfile(out,['normalization_and_by_fdr_' slug '.mat']), ...
        't_old','p_old','q_old','t_z','p_z','q_z','t_raw','p_raw','q_raw', ...
        'sig_old','sig_z','sig_raw','mu_old','mu_z','mu_raw', ...
        'condition_mean_old','condition_mean_z','condition_mean_raw', ...
        'roi_condition_means','peak','time_profile_r','time_points','-v7.3');
    fprintf('%s: z-vs-old max %.9g; raw-vs-z mean abs %.9g; BY old/z/raw %d/%d/%d; changed old-z %d, z-raw %d; peak old/z/raw %.7f/%.7f/%.7f\n', ...
        models{m},rows{m,2},rows{m,6},rows{m,7},rows{m,8},rows{m,9}, ...
        rows{m,10},rows{m,11},peak);
end
summary=cell2table(rows,'VariableNames', ...
    {'model','max_abs_rebuilt_minus_original','mean_abs_rebuilt_minus_original', ...
    'mean_rho_zscore','mean_rho_raw','mean_abs_raw_minus_zscore', ...
    'by_significant_original','by_significant_rebuilt_zscore', ...
    'by_significant_raw','changed_by_original_vs_rebuilt', ...
    'changed_by_zscore_vs_raw','time_profile_spearman_r'});
writetable(summary,fullfile(out,'normalization_and_by_fdr_summary.csv'));

function [t,p,q]=stats_by(X)
    n=size(X,1);
    assert(n==34 && all(isfinite(X),'all'));
    mu=squeeze(mean(X,1)); sd=squeeze(std(X,0,1));
    t=mu./(sd./sqrt(n)); t(~isfinite(t))=0;
    p=1-tcdf(t,n-1); p=max(min(p,1),0);
    flattened=p(:); M=numel(flattened);
    [sorted,ord]=sort(flattened);
    c_M=sum(1./(1:M));
    sorted_adjusted=min(1,sorted.*(M./(1:M)')*c_M);
    sorted_adjusted=flipud(cummin(flipud(sorted_adjusted)));
    adjusted=zeros(M,1); adjusted(ord)=sorted_adjusted;
    q=reshape(adjusted,size(p));
end
