% Cluster-permutation sensitivity for the independently re-extracted
% AlexNet-ImageNet deep CNN RDMs and paired Places365-minus-ImageNet Delta.
% Uses the same 10k sign flips as rerun_timeonly_clusters_audit.m.
clear; clc; tic;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
time_points=-100:4:596;post=time_points>=0;
N_PERM=10000;RNG_SEED=20260907;
rng(RNG_SEED,'twister');
flips=2*(rand(N_PERM,34)>0.5)-1;
critical_t=tinv(.95,33);
rows={};
for variant={'zscore','raw'}
    name=variant{1};
    I=load(fullfile(out,['cache_alternate_cnn_' name '_alexnet_imagenet.mat']), ...
        'timecourse_RSA');
    P=load(fullfile(out,['cache_rebuilt_' name '_alexnet_places365.mat']), ...
        'timecourse_RSA');
    model=double(I.timecourse_RSA);
    delta=double(P.timecourse_RSA)-model;
    for analysis={'model','delta'}
        analysis_name=analysis{1};
        if strcmp(analysis_name,'model')
            Xall=model;
            base_file=fullfile(out, ...
                ['clusters_rebuilt_' name '_alexnet_imagenet.mat']);
        else
            Xall=delta;
            base_file=fullfile(out,['delta_clusters_rebuilt_' name '_alexnet.mat']);
        end
        B=load(base_file,'cluster_results');
        cluster_results=cell(1,4);
        coverage=zeros(1,4);changed_mask_cells=zeros(1,4);
        n_significant=zeros(1,4);
        for c=1:4
            X=squeeze(Xall(:,:,c,:));
            [observed_t,clusters,null_max]=cluster_one_condition(X,flips,critical_t);
            for j=1:numel(clusters)
                clusters(j).p=(sum(null_max>=clusters(j).mass)+1)/(N_PERM+1);
            end
            mask=false(5,175);
            for j=find([clusters.p]<.05)
                mask(clusters(j).layer,clusters(j).start:clusters(j).stop)=true;
            end
            coverage(c)=sum(mask(:,post),'all')/(5*nnz(post));
            n_significant(c)=nnz([clusters.p]<.05);
            changed_mask_cells(c)=nnz(xor(mask, ...
                B.cluster_results{c}.significant_mask));
            cluster_results{c}=struct('observed_t',observed_t, ...
                'clusters',clusters,'null_max_mass',null_max, ...
                'significant_mask',mask);
        end
        path=fullfile(out,['clusters_alternate_cnn_' name '_' analysis_name '_alexnet.mat']);
        save(path,'cluster_results','coverage','changed_mask_cells', ...
            'n_significant','time_points','N_PERM','RNG_SEED','critical_t','-v7.3');
        rows(end+1,:)={name,analysis_name,mean(coverage), ...
            sum(n_significant),sum(changed_mask_cells)}; %#ok<AGROW>
        fprintf('%s %s: coverage %.7f, significant clusters %d, changed mask cells %d\n', ...
            name,analysis_name,mean(coverage),sum(n_significant), ...
            sum(changed_mask_cells));
    end
end
summary=cell2table(rows,'VariableNames', ...
    {'normalization','analysis','poststim_coverage', ...
    'significant_clusters','changed_sig_mask_cells_vs_stored_rdms'});
writetable(summary,fullfile(out,'alexnet_alternate_cnn_cluster_summary.csv'));
fprintf('Alternate CNN RDM cluster sensitivity complete in %.1f min\n',toc/60);

function [observed_t,clusters,null_max]=cluster_one_condition(X,flips,critical_t)
    [n,L,T]=size(X);assert(n==34 && L==5 && T==175);
    flat=reshape(X,n,L*T);sumsq=sum(flat.^2,1);
    observed_t=reshape(t_from_sum(sum(flat,1),sumsq,n),L,T);
    clusters=struct('layer',{},'start',{},'stop',{},'mass',{},'p',{});
    for layer=1:L
        row=observed_t(layer,:);edge=diff([false,row>critical_t,false]);
        start=find(edge==1);stop=find(edge==-1)-1;
        for j=1:numel(start)
            if stop(j)-start(j)+1<2,continue;end
            clusters(end+1)=struct('layer',layer,'start',start(j), ...
                'stop',stop(j),'mass',sum(row(start(j):stop(j))),'p',NaN); %#ok<AGROW>
        end
    end
    null_max=zeros(size(flips,1),1);
    for begin=1:200:size(flips,1)
        finish=min(begin+199,size(flips,1));
        all_t=t_from_sum(flips(begin:finish,:)*flat,sumsq,n);
        for r=1:size(all_t,1)
            row=reshape(all_t(r,:),L,T);
            separated=reshape([row';zeros(1,L)],[],1);
            edge=diff([false;separated>critical_t;false]);
            first=find(edge==1);last=find(edge==-1)-1;
            eligible=(last-first+1)>=2;
            if any(eligible)
                cs=[0;cumsum(separated)];
                mass=cs(last(eligible)+1)-cs(first(eligible));
                null_max(begin+r-1)=max(mass);
            end
        end
    end
end

function t=t_from_sum(sum_signed,sumsq,n)
    mu=sum_signed/n;
    variance=(sumsq-sum_signed.^2/n)/(n-1);
    t=mu./sqrt(variance/n);
    t(~isfinite(t))=0;
end
