% Sensitivity check for the independently re-extracted AlexNet-ImageNet
% features_10 RDM. It is an unresolved provenance alternative, not a
% replacement for canonical or rebuilt caches.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
S=load(fullfile(out,'cache_rebuilt_zscore_alexnet_imagenet.mat'), ...
    'timecourse_RSA','time_points');
A=load(fullfile(out,'alexnet_imagenet_final_layer_alternate_rsa.mat'), ...
    'rho_alt_z','rho_alt_raw');
X=double(S.timecourse_RSA); alternate=double(A.rho_alt_z);
assert(isequal(size(X),[34 5 4 175]) && isequal(size(alternate),[34 4 175]));
difference=alternate-reshape(X(:,5,:,:),[34 4 175]);
X_alt=X; X_alt(:,5,:,:)=reshape(alternate,[34 1 4 175]);
[p_base,q_base]=one_sided_by(X);
[p_alt,q_alt]=one_sided_by(X_alt);
summary=table(max(abs(difference),[],'all'),mean(abs(difference),'all'), ...
    nnz(q_base<0.05),nnz(q_alt<0.05), ...
    nnz(xor(q_base<0.05,q_alt<0.05)), ...
    'VariableNames',{'max_abs_rsa_change','mean_abs_rsa_change', ...
    'by_significant_base','by_significant_alternate','changed_by_significance'});
writetable(summary,fullfile(out,'alexnet_imagenet_alternate_final_summary.csv'));
save(fullfile(out,'alexnet_imagenet_alternate_final_statistics.mat'), ...
    'difference','p_base','q_base','p_alt','q_alt','-v7.3');
disp(summary);

function [p,q]=one_sided_by(X)
    n=size(X,1);
    mu=squeeze(mean(X,1)); sd=squeeze(std(X,0,1));
    t=mu./(sd./sqrt(n)); t(~isfinite(t))=0;
    p=1-tcdf(t,n-1);
    flat=p(:); M=numel(flat);
    [sorted,ord]=sort(flat);
    harmonic=sum(1./(1:M));
    sorted_q=min(1,sorted.*(M./(1:M)')*harmonic);
    sorted_q=flipud(cummin(flipud(sorted_q)));
    qflat=zeros(M,1); qflat(ord)=sorted_q;
    q=reshape(qflat,size(p));
end
