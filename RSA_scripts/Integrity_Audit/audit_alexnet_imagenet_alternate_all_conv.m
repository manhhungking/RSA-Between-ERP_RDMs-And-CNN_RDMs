% Inferential sensitivity check for an AlexNet-ImageNet cache built from
% independently extracted CNN RDMs at four deep convolutional layers.
% This does not resolve which extraction generated the archived RDMs.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
variants={'zscore','raw'};rows={};delta_rows={};
time_points=-100:4:596;post=time_points>=0;
for v=1:2
    variant=variants{v};
    B=load(fullfile(out,['cache_rebuilt_' variant '_alexnet_imagenet.mat']), ...
        'timecourse_RSA');
    A=load(fullfile(out,['cache_alternate_cnn_' variant '_alexnet_imagenet.mat']), ...
        'timecourse_RSA');
    P=load(fullfile(out,['cache_rebuilt_' variant '_alexnet_places365.mat']), ...
        'timecourse_RSA');
    base=double(B.timecourse_RSA);alt=double(A.timecourse_RSA);
    places=double(P.timecourse_RSA);
    assert(isequal(size(base),[34 5 4 175]) && ...
        isequal(size(alt),size(base),size(places)));
    difference=alt-base;
    [p_base,q_base]=by_fdr(base);
    [p_alt,q_alt]=by_fdr(alt);
    peak_base=canonical_peak(base,post);
    peak_alt=canonical_peak(alt,post);
    rows(end+1,:)={variant,max(abs(difference),[],'all'), ...
        mean(abs(difference),'all'),nnz(abs(difference)>1e-10), ...
        nnz(q_base<0.05),nnz(q_alt<0.05), ...
        nnz(xor(q_base<0.05,q_alt<0.05)),peak_base,peak_alt}; %#ok<AGROW>
    for r=1:2
        roi=[80 200;250 350];
        mask=time_points>=roi(r,1) & time_points<=roi(r,2);
        d_base=places(:,:,:,mask)-base(:,:,:,mask);
        d_alt=places(:,:,:,mask)-alt(:,:,:,mask);
        delta_rows(end+1,:)={variant,roi(r,1),roi(r,2), ...
            mean(d_base,'all'),mean(d_alt,'all'), ...
            mean(abs(d_alt-d_base),'all')}; %#ok<AGROW>
    end
    save(fullfile(out,['alexnet_imagenet_all_conv_alternate_' variant '_stats.mat']), ...
        'difference','p_base','q_base','p_alt','q_alt','-v7.3');
end
summary=cell2table(rows,'VariableNames', ...
    {'variant','max_abs_rsa_change','mean_abs_rsa_change', ...
    'changed_rsa_cells_gt_1e_10','by_significant_stored_rdms', ...
    'by_significant_reextracted_rdms','changed_by_calls', ...
    'peak_rsa_stored_rdms','peak_rsa_reextracted_rdms'});
delta_summary=cell2table(delta_rows,'VariableNames', ...
    {'variant','roi_start_ms','roi_end_ms','mean_delta_stored_rdms', ...
    'mean_delta_reextracted_rdms','mean_abs_delta_change'});
writetable(summary,fullfile(out,'alexnet_imagenet_all_conv_alternate_summary.csv'));
writetable(delta_summary,fullfile(out,'alexnet_all_conv_alternate_delta_summary.csv'));
disp(summary);disp(delta_summary);

function [p,q]=by_fdr(X)
    n=size(X,1);mu=squeeze(mean(X,1));sd=squeeze(std(X,0,1));
    t=mu./(sd./sqrt(n));t(~isfinite(t))=0;
    p=1-tcdf(t,n-1);flat=p(:);M=numel(flat);
    [sorted,order]=sort(flat);harmonic=sum(1./(1:M));
    sorted_q=min(1,sorted.*(M./(1:M)')*harmonic);
    sorted_q=flipud(cummin(flipud(sorted_q)));
    qflat=zeros(M,1);qflat(order)=sorted_q;
    q=reshape(qflat,size(p));
end

function peak=canonical_peak(X,post)
    map=reshape(mean(X,1),[size(X,2) 4 175]);
    per_condition=zeros(1,4);
    for c=1:4
        y=map(:,c,post);per_condition(c)=max(y,[],'all');
    end
    peak=mean(per_condition);
end
