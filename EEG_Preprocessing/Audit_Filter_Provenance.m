function Audit_Filter_Provenance()
% Compare both locally preserved filtered-data generations with the rebuilt
% output for the two participants whose component-removed data match exactly.
cfg = EEG_Preprocessing_Config();
repoDir = fileparts(fileparts(mfilename('fullpath')));
outDir = fullfile(repoDir, 'RSA_Outputs', 'Sensitivity_Rebuilt_ERP', ...
    'ResNet50-Places365_ICLabelEye0p80');
if ~isfolder(outDir), mkdir(outDir); end
subjects = [19 31];
candidateDirs = {
    fullfile(cfg.root_dir, 'EEG_lowpassfilter_highpassfilter_raw'), ...
    fullfile(cfg.root_dir, 'EEG_lowpassfilter_highpassfilter(3)_raw')};
candidateNames = ["legacy_generation_A" "legacy_generation_B"];
rows = [];

for s = subjects
    rebuilt = pop_loadset(fullfile(cfg.step2_dir, sprintf('S%d_bandpass_filtered.set', s)));
    for k = 1:numel(candidateDirs)
        legacy = pop_loadset(fullfile(candidateDirs{k}, sprintf('S%d_bandpass_filtered.set', s)));
        a = double(legacy.data); b = double(rebuilt.data);
        assert(isequal(size(a), size(b)), 'Dimension mismatch for S%d.', s);
        d = b-a;
        rows = [rows; s k corr(a(:),b(:),'rows','complete') ... %#ok<AGROW>
            sqrt(mean(d(:).^2,'omitnan')) mean(d(:),'omitnan') ...
            max(abs(d(:)),[],'omitnan')];
    end
end

T = array2table(rows, 'VariableNames', {'participant','generation_index', ...
    'corr','rmse_uV','mean_offset_uV','max_abs_uV'});
T.generation = candidateNames(T.generation_index)';
T = movevars(T, 'generation', 'After', 'participant');
writetable(T, fullfile(outDir, 'filter_generation_provenance.csv'));
disp(T);
end
