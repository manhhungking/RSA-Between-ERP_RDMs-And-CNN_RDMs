% Compare the original condition-ROI workbook with the audited rerun.
% No canonical workbook is modified.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
name='Condition_ROI_Attention_Representativeness_Results.xlsx';
old_path=fullfile(repo,'RSA_Outputs','Condition_ROI',name);
new_path=fullfile(out,'condition_roi_rebuilt_zscore',name);
sheets={'ModelLevel','LayerWise','ConditionMeans','ParticipantScores'};
rows={};
for i=1:numel(sheets)
    A=readtable(old_path,'Sheet',sheets{i});
    B=readtable(new_path,'Sheet',sheets{i});
    assert(isequal(size(A),size(B)) && ...
        isequal(A.Properties.VariableNames,B.Properties.VariableNames));
    numeric=varfun(@isnumeric,A,'OutputFormat','uniform');
    max_diff=0; changed=0; n_numeric=0;
    for j=find(numeric)
        a=A{:,j};b=B{:,j};
        valid=isfinite(a) & isfinite(b);
        assert(isequal(isfinite(a),isfinite(b)));
        differences=abs(a(valid)-b(valid));
        if isempty(differences),continue;end
        max_diff=max(max_diff,max(differences));
        changed=changed+nnz(differences>1e-10);
        n_numeric=n_numeric+numel(differences);
    end
    rows(end+1,:)={sheets{i},height(A),n_numeric,max_diff,changed}; %#ok<AGROW>
end
summary=cell2table(rows,'VariableNames', ...
    {'sheet','rows','numeric_cells','max_abs_difference','n_different_gt_1e_10'});
writetable(summary,fullfile(out,'condition_roi_original_vs_rebuilt_summary.csv'));
disp(summary);
old_model=readtable(old_path,'Sheet','ModelLevel');
new_model=readtable(new_path,'Sheet','ModelLevel');
for model={'AlexNet','ResNet18','ResNet50'}
    for pretraining={'Places365','ImageNet'}
        selected=strcmp(old_model.Model,model{1}) & ...
            strcmp(old_model.Pretraining,pretraining{1});
        max_mean=max(abs(old_model.MeanContrast(selected)- ...
            new_model.MeanContrast(selected)));
        max_p=max(abs(old_model.PPermutation(selected)- ...
            new_model.PPermutation(selected)));
        changed_sig=nnz(old_model.Significant_BY(selected) ~= ...
            new_model.Significant_BY(selected));
        fprintf('%s-%s model ROI: max mean delta %.9g, max p_perm delta %.9g, changed BY calls %d\n', ...
            model{1},pretraining{1},max_mean,max_p,changed_sig);
    end
end
