function Audit_Event_Identity()
cfg=EEG_Preprocessing_Config(); out=fullfile(cfg.pipeline_root,'Validation_vs_legacy_raw'); rows=[];
for s=cfg.participants
 a=load(fullfile(cfg.step3_dir,sprintf('S%d_relabeled.set',s)),'-mat','event');
 b=load(fullfile(cfg.root_dir,'EEG_event_relabel(4)_raw',sprintf('S%d_relabeled.set',s)),'-mat','event');
 ac=str2double(string({a.event.type}));bc=str2double(string({b.event.type}));
 al=double([a.event.latency]);bl=double([b.event.latency]); n=min(numel(ac),numel(bc));
 rows=[rows;s numel(ac) numel(bc) nnz(ac(1:n)~=bc(1:n)) max(abs(al(1:n)-bl(1:n))) isequal(ac,bc)]; %#ok<AGROW>
end
T=array2table(rows,'VariableNames',{'participant','rebuilt_events','legacy_events','code_mismatches','max_latency_difference_samples','code_sequence_exact'});
writetable(T,fullfile(out,'event_identity_legacy_vs_rebuilt.csv'));
end
