function Run_Rebuilt_ERP_RSA_Sensitivity()
% Full ResNet50-Places365 RSA sensitivity using rebuilt ERPsets.
% Canonical caches/outputs are read-only; all results go to Sensitivity_Rebuilt_ERP.
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
root=fileparts(fileparts(fileparts(repo)));
erpDir=fullfile(root,'EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026','06_ERP_real_world');
summerDir=fileparts(root);
rdmDir=fullfile(summerDir,'Stimulus','scenes','placenet365-fine-tuned-RSA', ...
    'RDM_files','ResNet50-Places365');
outDir=fullfile(repo,'RSA_Outputs','Sensitivity_Rebuilt_ERP', ...
    'ResNet50-Places365_ICLabelEye0p80');
if ~isfolder(outDir),mkdir(outDir);end
names=resnet50_layers(); L=numel(names); cnn=cell(L,1);
for l=1:L, x=load(fullfile(rdmDir,names(l)+".mat"));f=fieldnames(x);cnn{l}=double(x.(f{1}));end
P=34;C=4;T=175; rebuilt_RSA=nan(P,L,C,T); accepted_bins=cell(P,1);
pool=gcp('nocreate');
if isempty(pool)
    jobDir=fullfile(outDir,'matlab_parallel_jobs');
    if ~isfolder(jobDir),mkdir(jobDir);end
    cluster=parcluster('local');cluster.JobStorageLocation=jobDir;
    parpool(cluster,4);
end
parfor pi=1:P
    s=pi+5; q=load(fullfile(erpDir,sprintf('S%d.erp',s)),'-mat','ERP'); E=q.ERP;
    bins=find(E.ntrials.accepted>0); accepted_bins{pi}=bins; data=double(E.bindata(4:29,:,bins));
    ranges={[1 360],[721 1080],[361 720],[1081 1440]}; % canonical condition order
    condPos=cell(C,1); cnnZ=cell(C,1);
    for c=1:C
        condPos{c}=find(bins>=ranges{c}(1)&bins<=ranges{c}(2)); bp=bins(condPos{c});
        switch c,case 1,map=bp;case {2,3},map=bp-360;case 4,map=bp-720;end
        n=numel(map);tri=tril(true(n),-1); M=zeros(nnz(tri),L);
        for l=1:L,r=cnn{l}(map,map);M(:,l)=r(tri);end
        M=tiedrank(M);M=M-mean(M,1);M=M./sqrt(sum(M.^2,1));cnnZ{c}=M;
    end
    local=nan(L,C,T);
    for ti=1:T
        x=zscore(squeeze(data(:,ti,:)),0,2);
        for c=1:C
            xc=x(:,condPos{c}); rdm=1-corr(xc,'Type','Spearman');tri=tril(true(size(rdm)),-1);
            v=tiedrank(rdm(tri));v=v-mean(v);v=v./norm(v);local(:,c,ti)=cnnZ{c}'*v;
        end
    end
    rebuilt_RSA(pi,:,:,:)=local;
    fprintf('rebuilt RSA S%d complete\n',s);
end
legacyFile=fullfile(repo,'RSA_Outputs','cache','RSA_timecourse_data_cache_resnet50_places365_rdm.mat');
x=load(legacyFile,'timecourse_RSA');legacy_RSA=x.timecourse_RSA;
save(fullfile(outDir,'resnet50_places365_rebuilt_erp_rsa.mat'),'rebuilt_RSA','legacy_RSA','accepted_bins','names','-v7.3');
summarize(legacy_RSA,rebuilt_RSA,outDir);
end
function names=resnet50_layers()
names="conv1";
for st=1:4
 nb=[3 4 6 3];for b=0:nb(st)-1,for c=1:3,names(end+1)=sprintf('layer%d_%d_conv%d',st,b,c);end,end
end
names=names(:);
end
function summarize(old,new,out)
d=new-old; P=size(old,1); flags=ismember((6:39)',[13 16 19 21 22 31 35 36]);
T=table((6:39)',squeeze(mean(abs(d),[2 3 4],'omitnan')),squeeze(max(abs(d),[],[2 3 4])),flags, ...
 'VariableNames',{'participant','mean_abs_delta_rho','max_abs_delta_rho','preprocessing_discrepant'});
writetable(T,fullfile(out,'participant_rsa_differences.csv'));
times=-100:4:596;rois={[80 200],[250 350]}; signs=permutation_signs(P,10000,42); rows=[];
for ri=1:2
 ti=times>=rois{ri}(1)&times<=rois{ri}(2); a=squeeze(mean(old(:,:,:,ti),[2 4],'omitnan'));b=squeeze(mean(new(:,:,:,ti),[2 4],'omitnan'));
 % condition order GA BA GD BD
 co=[(a(:,1)+a(:,2)-a(:,3)-a(:,4))/2,(a(:,1)+a(:,3)-a(:,2)-a(:,4))/2,(a(:,1)-a(:,2))-(a(:,3)-a(:,4)),a(:,2)-a(:,4)];
 cn=[(b(:,1)+b(:,2)-b(:,3)-b(:,4))/2,(b(:,1)+b(:,3)-b(:,2)-b(:,4))/2,(b(:,1)-b(:,2))-(b(:,3)-b(:,4)),b(:,2)-b(:,4)];
 for k=1:4
  po=perm_p(co(:,k),signs);pn=perm_p(cn(:,k),signs);pd=perm_p(cn(:,k)-co(:,k),signs);
  rows=[rows;ri k mean(co(:,k)) mean(cn(:,k)) mean(cn(:,k)-co(:,k)) po pn pd]; %#ok<AGROW>
 end
end
R=array2table(rows,'VariableNames',{'roi','contrast','legacy_mean','rebuilt_mean','delta_mean','legacy_p','rebuilt_p','delta_p'});
R.legacy_q_BY=by(R.legacy_p);R.rebuilt_q_BY=by(R.rebuilt_p);R.delta_q_BY=by(R.delta_p);
writetable(R,fullfile(out,'roi_contrasts_matched_permutations_BY.csv'));
G=table(max(mean(old,1,'omitnan'),[],'all'),max(mean(new,1,'omitnan'),[],'all'),mean(abs(d),'all','omitnan'),max(abs(d),[],'all'), ...
 'VariableNames',{'legacy_peak_group_rho','rebuilt_peak_group_rho','mean_abs_delta_rho','max_abs_delta_rho'});
writetable(G,fullfile(out,'global_rsa_summary.csv'));
end
function S=permutation_signs(n,np,seed),rng(seed,'twister');S=2*(rand(np,n)>.5)-1;end
function p=perm_p(x,S),x=x(:);obs=abs(mean(x));nul=abs(S*x/numel(x));p=(1+nnz(nul>=obs))/(size(S,1)+1);end
function q=by(p)
p=p(:);m=numel(p);[ps,ix]=sort(p);adj=ps*m*sum(1./(1:m))'./(1:m)';adj=flipud(cummin(flipud(adj)));q=zeros(m,1);q(ix)=min(adj,1);
end
