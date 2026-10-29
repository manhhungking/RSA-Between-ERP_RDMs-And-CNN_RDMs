% Exact observed-significance-mask comparison for the two repaired caches
% and their participant-wise Places365-minus-ImageNet Delta contrasts.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
rows={};
for name={'resnet18_places365','resnet50_places365', ...
        'delta_resnet18','delta_resnet50'}
    key=name{1};
    if startsWith(key,'delta_')
        arch=erase(key,'delta_');
        before=fullfile(out,['delta_clusters_original_' arch '.mat']);
        after=fullfile(out,['delta_clusters_rebuilt_zscore_' arch '.mat']);
    else
        before=fullfile(out,['clusters_original_' key '.mat']);
        after=fullfile(out,['clusters_rebuilt_zscore_' key '.mat']);
    end
    A=load(before,'cluster_results');B=load(after,'cluster_results');
    for c=1:4
        a=A.cluster_results{c};b=B.cluster_results{c};
        changed=nnz(xor(a.significant_mask,b.significant_mask));
        aa=a.clusters;bb=b.clusters;
        same_clusters=numel(aa)==numel(bb);
        if same_clusters
            for j=1:numel(aa)
                same_clusters=same_clusters && aa(j).layer==bb(j).layer && ...
                    aa(j).start==bb(j).start && aa(j).stop==bb(j).stop;
            end
        end
        max_p_change=NaN;
        if same_clusters && ~isempty(aa)
            max_p_change=max(abs([aa.p]-[bb.p]));
        end
        rows(end+1,:)={key,c,nnz(a.significant_mask), ...
            nnz(b.significant_mask),changed,same_clusters,max_p_change}; %#ok<AGROW>
    end
end
summary=cell2table(rows,'VariableNames', ...
    {'analysis','condition','original_sig_cells_all_time', ...
    'rebuilt_sig_cells_all_time','changed_sig_mask_cells', ...
    'same_observed_cluster_intervals','max_abs_cluster_p_change'});
writetable(summary,fullfile(out,'original_vs_rebuilt_cluster_mask_comparison.csv'));
disp(summary);
