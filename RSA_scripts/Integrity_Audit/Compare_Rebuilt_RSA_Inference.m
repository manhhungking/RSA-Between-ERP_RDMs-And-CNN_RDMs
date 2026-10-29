function Compare_Rebuilt_RSA_Inference()
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Sensitivity_Rebuilt_ERP', ...
    'ResNet50-Places365_ICLabelEye0p80');
x=load(fullfile(out,'resnet50_places365_rebuilt_erp_rsa.mat'),'legacy_RSA','rebuilt_RSA');
old=x.legacy_RSA;new=x.rebuilt_RSA;P=size(old,1);df=P-1;alpha=.05;
% One-sided t tests and project-standard BY across all layer-condition-time tests.
[po,to]=one_sided_p(old);[pn,tn]=one_sided_p(new);qo=by(po(:));qn=by(pn(:));
fdr=table(["legacy";"rebuilt"],[nnz(qo<alpha);nnz(qn<alpha)],[numel(qo);numel(qn)], ...
 [nnz(qo<alpha)/numel(qo);nnz(qn<alpha)/numel(qn)],'VariableNames',{'pipeline','significant_BY','total_tests','proportion'});
writetable(fdr,fullfile(out,'BY_FDR_comparison.csv'));
save(fullfile(out,'BY_FDR_masks.mat'),'po','pn','qo','qn','to','tn','-v7.3');

% Time-only positive max-cluster-mass correction, matched sign schedules.
rng(42,'twister'); signs=2*(rand(10000,P)>.5)-1;tcrit=tinv(.95,df);minsize=2;
rows=[];masksOld=false(size(to));masksNew=false(size(tn));
for c=1:4
 A=squeeze(old(:,:,c,:));B=squeeze(new(:,:,c,:));nullO=zeros(10000,1);nullN=zeros(10000,1);
 % Serial execution is intentional. On this Windows/ERPLAB workstation the
 % process pool intermittently exits with heap corruption; the permutation
 % schedule and numerical result are identical in serial execution.
 for k=1:10000
  nullO(k)=permuted_max_mass(A,signs(k,:),tcrit,minsize);
  nullN(k)=permuted_max_mass(B,signs(k,:),tcrit,minsize);
 end
 [mo,co]=observed_mask(squeeze(to(:,c,:)),nullO,tcrit,minsize);
 [mn,cn]=observed_mask(squeeze(tn(:,c,:)),nullN,tcrit,minsize);
 masksOld(:,c,:)=mo;masksNew(:,c,:)=mn;
 inter=nnz(mo&mn);uni=nnz(mo|mn);if uni==0,j=1;else,j=inter/uni;end
 rows=[rows;c nnz(mo) nnz(mn) nnz(mo)/(49*175) nnz(mn)/(49*175) nnz(xor(mo,mn)) j co cn]; %#ok<AGROW>
end
R=array2table(rows,'VariableNames',{'condition','legacy_sig_entries','rebuilt_sig_entries','legacy_coverage','rebuilt_coverage','changed_entries','mask_jaccard','legacy_sig_clusters','rebuilt_sig_clusters'});
writetable(R,fullfile(out,'cluster_mask_coverage_comparison.csv'));
overall=table(mean(R.legacy_coverage),mean(R.rebuilt_coverage),nnz(xor(masksOld,masksNew)), ...
 'VariableNames',{'legacy_coverage','rebuilt_coverage','changed_layer_condition_time_entries'});
writetable(overall,fullfile(out,'cluster_coverage_overall.csv'));
save(fullfile(out,'cluster_masks_matched_permutations.mat'),'masksOld','masksNew','signs','-v7.3');
end
function [p,t]=one_sided_p(X)
n=sum(isfinite(X),1);mu=mean(X,1,'omitnan');sd=std(X,0,1,'omitnan');t=squeeze(mu./(sd./sqrt(n)));p=1-tcdf(t,squeeze(n)-1);
end
function q=by(p)
p=p(:);m=numel(p);[ps,ix]=sort(p);cm=sum(1./(1:m));a=ps.*m.*cm./(1:m)';a=flipud(cummin(flipud(a)));q=zeros(m,1);q(ix)=min(a,1);
end
function mass=permuted_max_mass(X,s,tcrit,minsize)
Y=X.*reshape(s,[],1,1);mu=squeeze(mean(Y,1));sd=squeeze(std(Y,0,1));tt=mu./(sd/sqrt(size(X,1)));tt(~isfinite(tt))=0;mass=max_mass(tt,tcrit,minsize);
end
function m=max_mass(t,tcrit,minsize)
m=0;
for l=1:size(t,1)
 z=t(l,:)>tcrit;d=diff([false z false]);a=find(d==1);b=find(d==-1)-1;
 for k=1:numel(a),if b(k)-a(k)+1>=minsize,m=max(m,sum(t(l,a(k):b(k))));end,end
end
end
function [mask,nSig]=observed_mask(t,null,tcrit,minsize)
mask=false(size(t));nSig=0;
for l=1:size(t,1)
 z=t(l,:)>tcrit;d=diff([false z false]);a=find(d==1);b=find(d==-1)-1;
 for k=1:numel(a)
  if b(k)-a(k)+1<minsize,continue;end;mass=sum(t(l,a(k):b(k)));p=(1+nnz(null>=mass))/(numel(null)+1);
  if p<.05,mask(l,a(k):b(k))=true;nSig=nSig+1;end
 end
end
end
