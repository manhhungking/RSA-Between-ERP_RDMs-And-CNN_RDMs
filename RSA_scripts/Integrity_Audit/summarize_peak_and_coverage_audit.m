% Recalculate the manuscript definitions of peak RSA and cluster coverage
% from separate audit caches and deterministic cluster outputs.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
models={'AlexNet-Places365','AlexNet-ImageNet', ...
    'ResNet18-Places365','ResNet18-ImageNet', ...
    'ResNet50-Places365','ResNet50-ImageNet'};
rows={};
for m=1:6
    slug=lower(strrep(models{m},'-','_'));
    variants={'rebuilt_zscore','rebuilt_raw'};
    if m==3 || m==5,variants=[{'original'},variants];end
    for v=1:numel(variants)
        variant=variants{v};
        if strcmp(variant,'original')
            cache=fullfile(repo,'RSA_Outputs','cache', ...
                ['RSA_timecourse_data_cache_' slug '_rdm.mat']);
        else
            cache=fullfile(out,['cache_' variant '_' slug '.mat']);
        end
        S=load(cache,'timecourse_RSA','time_points');
        C=load(fullfile(out,['clusters_' variant '_' slug '.mat']), ...
            'cluster_results','coverage');
        X=double(S.timecourse_RSA);
        times=double(S.time_points(:)'); post=times>=0;
        assert(isequal(times,-100:4:596));
        L=size(X,2); assert(size(X,1)==34 && size(X,3)==4);
        mean_map=reshape(mean(X,1),[L 4 175]);
        peaks=zeros(1,4);
        for c=1:4
            condition_map=reshape(mean_map(:,c,post),L,nnz(post));
            peaks(c)=max(condition_map,[],'all');
            mask=C.cluster_results{c}.significant_mask;
            assert(abs(C.coverage(c)-sum(mask(:,post),'all')/(L*nnz(post)))<1e-12);
        end
        rows(end+1,:)={models{m},variant,L,mean(peaks),mean(C.coverage), ...
            peaks(1),peaks(2),peaks(3),peaks(4), ...
            C.coverage(1),C.coverage(2),C.coverage(3),C.coverage(4)}; %#ok<AGROW>
    end
end
summary=cell2table(rows,'VariableNames', ...
    {'model','variant','layers','peak_rsa_mean_of_condition_maxima', ...
    'poststim_cluster_coverage','peak_GA','peak_BA','peak_GD','peak_BD', ...
    'coverage_GA','coverage_BA','coverage_GD','coverage_BD'});
writetable(summary,fullfile(out,'peak_and_coverage_sensitivity_summary.csv'));
disp(summary(:,1:5));
