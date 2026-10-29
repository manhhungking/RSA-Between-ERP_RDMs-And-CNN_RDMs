% Descriptive summaries for repeated participant-half group EEG RDM
% reliability and raw-vs-zscore EEG RDM geometry. Split quantiles describe
% variation across overlapping repeated splits, not independent CIs.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
R=load(fullfile(out,'group_eeg_rdm_participant_half_reliability.mat'));
Z=load(fullfile(out,'eeg_rdm_normalization_structure.mat'));
assert(isequal(R.time_points,Z.time_points));
times=double(R.time_points(:)');
conditions={'good_attended','bad_attended', ...
    'good_distracted','bad_distracted'};
roi=[80 200;250 350];
rows={};
for c=1:4
    for r=1:2
        mask=times>=roi(r,1) & times<=roi(r,2);
        halves=R.reliability(:,c,mask);halves=halves(:);
        structure=Z.rdm_spearman_r(:,c,mask);structure=structure(:);
        delta=Z.mean_abs_dissimilarity_delta(:,c,mask);delta=delta(:);
        assert(all(isfinite(halves)) && all(isfinite(structure)));
        rows(end+1,:)={conditions{c},roi(r,1),roi(r,2),nnz(mask), ...
            median(halves),prctile(halves,5),prctile(halves,95), ...
            mean(halves>0),min(R.overlap_at_least_two(:,c)), ...
            max(R.overlap_at_least_two(:,c)),median(structure), ...
            prctile(structure,5),prctile(structure,95),median(delta)}; %#ok<AGROW>
    end
end
summary=cell2table(rows,'VariableNames', ...
    {'condition','roi_start_ms','roi_end_ms','time_points', ...
    'group_half_rho_median','group_half_rho_q05','group_half_rho_q95', ...
    'group_half_rho_positive_fraction','matched_pairs_min','matched_pairs_max', ...
    'raw_vs_z_rdm_rho_median','raw_vs_z_rdm_rho_q05', ...
    'raw_vs_z_rdm_rho_q95','mean_abs_rdm_delta_median'});
writetable(summary,fullfile(out,'reliability_and_normalization_roi_summary.csv'));
disp(summary);
