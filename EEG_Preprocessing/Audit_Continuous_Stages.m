function Audit_Continuous_Stages()
% Locate the earliest numerical divergence between legacy and rebuilt EEG.
cfg=EEG_Preprocessing_Config(); out=fullfile(cfg.pipeline_root,'Validation_vs_legacy_raw');
if ~isfolder(out),mkdir(out);end
rows=[];
for s=cfg.participants
    paths={fullfile(cfg.root_dir,'EEG_filt_artifact_from_filtOp1(2)_raw',sprintf('S%d_filtered_artifact.set',s)), ...
        fullfile(cfg.step1_dir,sprintf('S%d_ica_component_removed.set',s)), ...
        fullfile(cfg.root_dir,'EEG_lowpassfilter_highpassfilter(3)_raw',sprintf('S%d_bandpass_filtered.set',s)), ...
        fullfile(cfg.step2_dir,sprintf('S%d_bandpass_filtered.set',s))};
    E=cellfun(@(f) pop_loadset(f),paths,'UniformOutput',false);
    m1=metrics(E{1}.data,E{2}.data); m2=metrics(E{3}.data,E{4}.data);
    rows=[rows; s m1 m2]; %#ok<AGROW>
    clear E
end
names={'participant','step1_corr','step1_rmse_uV','step1_mean_offset_uV','step1_max_abs_uV', ...
    'step2_corr','step2_rmse_uV','step2_mean_offset_uV','step2_max_abs_uV'};
T=array2table(rows,'VariableNames',names);
T.earliest_divergence=repmat("MATCH",height(T),1);
T.earliest_divergence(T.step1_corr<0.999999 | T.step1_rmse_uV>1e-3)="ICA/component removal";
ix=T.earliest_divergence=="MATCH" & (T.step2_corr<0.999999 | T.step2_rmse_uV>1e-3);
T.earliest_divergence(ix)="band-pass filtering";
writetable(T,fullfile(out,'continuous_stage_legacy_vs_rebuilt.csv'));
end
function m=metrics(a,b)
a=double(a);b=double(b);assert(isequal(size(a),size(b)),'Continuous data dimensions differ.');
d=b-a;m=[corr(a(:),b(:),'rows','complete'),sqrt(mean(d(:).^2,'omitnan')),mean(d(:),'omitnan'),max(abs(d(:)),[],'omitnan')];
end
